use super::{Layout, Result, Route, gather, narrow, widen};
use crate::forward::driver::{
    Arg::{F32, I32, Ptr},
    Buffer, Device,
};
use crate::forward::tp::Nccl;
use std::mem::size_of_val;

fn bytes(data: &[u16]) -> &[u8] {
    // SAFETY: u16 slices have no padding. CUDA and the probe use little-endian BF16.
    unsafe { std::slice::from_raw_parts(data.as_ptr().cast(), size_of_val(data)) }
}

fn upload(d: &Device, data: &[u16]) -> Result<Buffer> {
    let b = d.alloc(size_of_val(data).max(2))?;
    if !data.is_empty() {
        d.upload(&b, bytes(data))?;
    }
    Ok(b)
}

fn read(d: &Device, data: &Buffer, len: usize) -> Result<Vec<u16>> {
    let mut out = vec![0u8; len * 2];
    if len > 0 {
        d.download(data, &mut out)?;
    }
    Ok(out
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(u16::from_le_bytes)
        .collect())
}

// Run the checkpoint router itself with a rectangular identity gate. Its slots
// are sorted by expert index for accumulation. Restore score order for EP.
pub(super) fn nemo_routes(
    d: &Device,
    input: &[u16],
    bias: &[f32],
    routes: &mut [Route],
) -> Result<()> {
    let n = routes.len();
    if !(1..=256).contains(&n) || input.len() != n * 2688 || bias.len() != 128 {
        return Err("wrong Nemotron router shape".into());
    }
    let x = upload(d, input)?;
    let mut router = vec![0u8; 128 * 2688 * 4];
    for i in 0..128 {
        let offset = (i * 2688 + i) * 4;
        router[offset..offset + 4].copy_from_slice(&1f32.to_le_bytes());
    }
    let gate = d.alloc(router.len())?;
    d.upload(&gate, &router)?;
    let correction = d.alloc(size_of_val(bias))?;
    d.upload(
        &correction,
        &bias
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    let logits = d.alloc(n * 128 * 4)?;
    let ids = d.alloc(n * 6 * 4)?;
    let mix = d.alloc(n * 6 * 4)?;
    // SAFETY: fixed gate width, six FP32 outputs per row, allocations live
    // through both downloads on the same stream.
    unsafe {
        d.launch(
            "nemo_gate",
            [128, n as u32, 1],
            [128, 1, 1],
            &[Ptr(x.addr()), Ptr(gate.addr()), Ptr(logits.addr())],
        )?;
        d.launch(
            "nemo_route",
            [n as u32, 1, 1],
            [32, 1, 1],
            &[
                Ptr(logits.addr()),
                Ptr(correction.addr()),
                Ptr(ids.addr()),
                Ptr(mix.addr()),
            ],
        )?;
    }
    let mut id_bytes = vec![0; n * 6 * 4];
    let mut weight_bytes = vec![0; n * 6 * 4];
    d.download(&ids, &mut id_bytes)?;
    d.download(&mix, &mut weight_bytes)?;
    for (i, route) in routes.iter_mut().enumerate() {
        let ids = &id_bytes.as_chunks::<4>().0[i * 6..(i + 1) * 6];
        for (k, &expert) in route.ids.iter().enumerate() {
            let j = ids
                .iter()
                .position(|&id| u32::from_le_bytes(id) as usize == expert)
                .ok_or("Nemotron checkpoint router disagrees on selection")?;
            let weight = f32::from_le_bytes(weight_bytes.as_chunks::<4>().0[i * 6 + j]);
            if !weight.is_finite() || (route.weights[k] - weight).abs() > 1e-5 {
                return Err("Nemotron checkpoint router disagrees on mixture".into());
            }
            route.weights[k] = weight;
        }
    }
    Ok(())
}

pub(super) struct Shard<'a> {
    pub device: &'a Device,
    pub cfg: Layout,
    pub tp: bool,
}

struct Weights {
    up: Buffer,
    down: Buffer,
    local: usize,
}

impl Shard<'_> {
    fn fixture(&self, expert: usize, inner: usize) -> Result<Weights> {
        let d = self.device;
        let cfg = self.cfg;
        let local = if self.tp { inner / 2 } else { inner };
        let first = if self.tp { local * d.ordinal() } else { 0 };
        let matrix = |down: bool| {
            let fields = if down || cfg.relu2 { 1 } else { 2 };
            let n = local * cfg.width * fields;
            let buffer = d.alloc(n * 2)?;
            let seed = 20261226 + (2 * expert + usize::from(down)) * 1000003;
            let input = if down { inner } else { cfg.width };
            let scale = ((3. / input as f64).sqrt() / 128.) as f32;
            // SAFETY: closed layouts bound all products to i32, and one
            // thread fills each element of the freshly allocated matrix.
            unsafe {
                d.launch(
                    "expert_fixture",
                    [n.div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    &[
                        Ptr(buffer.addr()),
                        I32(n as i32),
                        I32(cfg.width as i32),
                        I32(inner as i32),
                        I32(local as i32),
                        I32(first as i32),
                        I32(i32::from(down)),
                        I32(seed as i32),
                        F32(scale),
                    ],
                )?;
            }
            Ok::<_, String>(buffer)
        };
        Ok(Weights {
            up: matrix(false)?,
            down: matrix(true)?,
            local,
        })
    }

    fn project(&self, input: &[u16], weights: &Weights) -> Result<Vec<u16>> {
        let d = self.device;
        let rows = input.len() / self.cfg.width;
        let local = weights.local;
        let fields = if self.cfg.relu2 { 1 } else { 2 };
        let x = upload(d, input)?;
        let up = d.alloc(rows * local * fields * 2)?;
        let activated = d.alloc(rows * local * 2)?;
        let y = d.alloc(size_of_val(input))?;
        d.linear(&x, &weights.up, &up, rows, self.cfg.width, fields * local)?;
        // SAFETY: one block per row of the projection. The second field
        // exists exactly when expert_activation reads a SwiGLU value.
        unsafe {
            d.launch(
                "expert_activation",
                [rows as u32, 1, 1],
                [256, 1, 1],
                &[
                    Ptr(up.addr()),
                    Ptr(activated.addr()),
                    I32(local as i32),
                    I32(i32::from(self.cfg.relu2)),
                ],
            )?;
        }
        d.linear(&activated, &weights.down, &y, rows, local, self.cfg.width)?;
        read(d, &y, input.len())
    }

    pub fn experts(&self, x: &[u16], ids: &[usize]) -> Result<Vec<u16>> {
        let cfg = self.cfg;
        if x.len() != ids.len() * cfg.width {
            return Err("wrong dispatch shape".into());
        }
        let mut groups = vec![Vec::new(); cfg.experts.max(1)];
        for (i, &id) in ids.iter().enumerate() {
            if !self.tp && id / (cfg.experts / 2) != self.device.ordinal() {
                return Err("assignment sent to wrong owner".into());
            }
            groups.get_mut(id).ok_or("unknown expert")?.push(i);
        }
        let mut out = vec![0; x.len()];
        for (expert, rows) in groups.into_iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let input = gather(x, cfg.width, rows.iter().copied());
            let values = self.project(&input, &self.fixture(expert, cfg.inner)?)?;
            for (row, value) in rows.into_iter().zip(values.chunks_exact(cfg.width)) {
                out[row * cfg.width..(row + 1) * cfg.width].copy_from_slice(value);
            }
        }
        Ok(out)
    }

    pub fn shared(&self, x: &[u16], gate: &[u16]) -> Result<Vec<u16>> {
        let cfg = self.cfg;
        if x.is_empty() || cfg.shared == 0 {
            return Ok(vec![]);
        }
        let mut y = self.project(x, &self.fixture(cfg.experts, cfg.shared)?)?;
        if cfg.shared_gate {
            if gate.len() != cfg.width {
                return Err("missing shared gate".into());
            }
            for (src, dst) in x.chunks_exact(cfg.width).zip(y.chunks_exact_mut(cfg.width)) {
                let dot = src
                    .iter()
                    .zip(gate)
                    .map(|(&a, &b)| widen(a) * widen(b))
                    .sum::<f32>();
                let scale = 1. / (1. + (-dot).exp());
                for v in dst {
                    *v = narrow(widen(*v) * scale);
                }
            }
        }
        Ok(y)
    }
}

pub(super) fn reduce(
    nccl: &Nccl,
    devices: [&Device; 2],
    partials: [Vec<u16>; 2],
    posted: impl FnOnce(),
) -> Result<[Vec<u16>; 2]> {
    let n = partials[0].len();
    if n == 0 || partials[1].len() != n {
        return Err("unequal TP partials".into());
    }
    let buffers = [
        upload(devices[0], &partials[0])?,
        upload(devices[1], &partials[1])?,
    ];
    // SAFETY: fresh equal-size allocations outlive the group and its fences.
    unsafe {
        nccl.reduce_then(devices, buffers.each_ref().map(Buffer::addr), n, posted)?;
    }
    let result = [
        read(devices[0], &buffers[0], n)?,
        read(devices[1], &buffers[1], n)?,
    ];
    if result[0] != result[1] {
        return Err("TP sum differs between ranks".into());
    }
    Ok(result)
}

pub(super) fn exchange(
    nccl: &Nccl,
    devices: [&Device; 2],
    wires: &mut [Vec<u16>; 4],
    reverse: bool,
    posted: impl FnOnce(),
) -> Result<[usize; 2]> {
    // The diagonal segments are local. Off-diagonal segments reverse
    // direction at combine, retaining their within-wire slot order.
    let [a, b] = if reverse { [2, 1] } else { [1, 2] };
    let bytes = [wires[a].len() * 2, wires[b].len() * 2];
    if bytes == [0, 0] {
        posted();
        return Ok(bytes);
    }
    let send = [
        upload(devices[0], &wires[a])?,
        upload(devices[1], &wires[b])?,
    ];
    let recv = [
        devices[0].alloc(bytes[1].max(2))?,
        devices[1].alloc(bytes[0].max(2))?,
    ];
    // SAFETY: distinct send and receive allocations sized for each direction
    // stay exclusively owned through both NCCL completion fences.
    unsafe {
        nccl.exchange_then(
            devices,
            send.each_ref().map(Buffer::addr),
            recv.each_ref().map(Buffer::addr),
            bytes,
            posted,
        )?;
    }
    for (src, wire) in [a, b].into_iter().enumerate() {
        let received = read(devices[1 - src], &recv[1 - src], bytes[src] / 2)?;
        if received != wires[wire] {
            return Err("EP transport corrupted rows".into());
        }
        wires[wire] = received;
    }
    Ok(bytes)
}
