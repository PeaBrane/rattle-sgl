//! The harness streams a bounded JSON header and BF16 activation rows. A
//! grant precedes each collective. The post notification precedes its fences,
//! so Rattle can accept cancellation while the allocations are still held.
use super::device::{self, Shard};
use super::{Layout, Placement, Result, Route, combine, gather, route, widen};
use crate::forward::{driver::Device, tp::Nccl};
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};

struct Wire<I, O> {
    input: I,
    output: O,
}

impl<I: BufRead, O: Write> Wire<I, O> {
    fn header(&mut self) -> Result<Option<Value>> {
        let mut line = String::new();
        let n = self
            .input
            .by_ref()
            .take(1024)
            .read_line(&mut line)
            .map_err(|e| e.to_string())?;
        if n == 0 {
            return Ok(None);
        }
        if !line.ends_with('\n') {
            return Err("truncated expert command".into());
        }
        serde_json::from_str(&line)
            .map(Some)
            .map_err(|e| e.to_string())
    }

    fn read(&mut self, n: usize) -> Result<Vec<u16>> {
        let mut raw = vec![0; n * 2];
        self.input.read_exact(&mut raw).map_err(|e| e.to_string())?;
        let data: Vec<_> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .copied()
            .map(u16::from_le_bytes)
            .collect();
        if data.iter().any(|&v| !widen(v).is_finite()) {
            return Err("nonfinite BF16 input".into());
        }
        Ok(data)
    }

    fn send(&mut self, header: Value, tensors: &[&[u16]]) -> Result<()> {
        writeln!(self.output, "{header}").map_err(|e| e.to_string())?;
        for tensor in tensors {
            let raw: Vec<_> = tensor.iter().flat_map(|v| v.to_le_bytes()).collect();
            self.output.write_all(&raw).map_err(|e| e.to_string())?;
        }
        self.output.flush().map_err(|e| e.to_string())
    }

    fn posted(&mut self, index: usize) -> Result<()> {
        self.send(json!({"posted":index}), &[])?;
        if self.header()? != Some(json!({"drain":index})) {
            return Err("missing expert drain".into());
        }
        Ok(())
    }

    fn grant(&mut self, index: usize) -> Result<bool> {
        let command = self.header()?;
        if index == 1 && command == Some(json!({"cancel":1})) {
            return Ok(false);
        }
        if command != Some(json!({"launch":index})) {
            return Err("missing expert grant".into());
        }
        Ok(true)
    }
}

struct Batch {
    cfg: Layout,
    sizes: [usize; 2],
    ep: bool,
    x: Vec<u16>,
    gate: Vec<u16>,
    routes: Vec<Route>,
}

fn parse(header: &Value) -> Result<(Layout, [usize; 2], bool)> {
    let name = header["case"].as_str().ok_or("missing expert case")?;
    let cfg = Layout::named(name)?;
    let ep = match header["mode"].as_str() {
        Some("ep") if name == "nemotron" => true,
        Some("tp") => false,
        _ => return Err("unsupported expert placement".into()),
    };
    let rows = header["sizes"].as_array().ok_or("missing expert rows")?;
    let mut sizes = [0; 2];
    if !(1..=2).contains(&rows.len()) {
        return Err("expected one or two sources".into());
    }
    for (dst, row) in sizes.iter_mut().zip(rows) {
        *dst = row
            .as_u64()
            .filter(|n| (1..=128).contains(n))
            .ok_or("bad expert row count")? as usize;
    }
    Ok((cfg, sizes, ep))
}

impl Batch {
    fn load<I: BufRead, O: Write>(
        wire: &mut Wire<I, O>,
        header: &Value,
        d: &Device,
    ) -> Result<Self> {
        let (cfg, sizes, ep) = parse(header)?;
        let x = wire.read(sizes.iter().sum::<usize>() * cfg.width)?;
        let gate = wire.read(usize::from(cfg.shared_gate) * cfg.width)?;
        let mut bias = vec![0.; usize::from(cfg.correction) * cfg.experts];
        if cfg.correction {
            bias[2] = 0.48;
        }
        // The fixture router is a rectangular identity, so these coordinates
        // are the exact projection, independently checked against nemo_gate.
        let mut routes = x
            .chunks_exact(cfg.width)
            .map(|row| {
                let logits: Vec<_> = row[..cfg.experts].iter().copied().map(widen).collect();
                route(cfg, &logits, &bias)
            })
            .collect::<Result<Vec<_>>>()?;
        if cfg.relu2 {
            device::nemo_routes(d, &x, &bias, &mut routes)?;
        }
        Ok(Self {
            cfg,
            sizes,
            ep,
            x,
            gate,
            routes,
        })
    }

    fn predictions(&self, y: &[u16]) -> Result<Vec<usize>> {
        if y.len() != self.x.len() || y.iter().any(|&v| !widen(v).is_finite()) {
            return Err("invalid expert results".into());
        }
        let mut tokens = vec![];
        let mut end = 0;
        for n in self.sizes {
            if n == 0 {
                continue;
            }
            end += n * self.cfg.width;
            let row = &y[end - self.cfg.width..][..256];
            let mut best = 0;
            for j in 1..row.len() {
                if widen(row[j]) > widen(row[best]) {
                    best = j;
                }
            }
            tokens.push(best);
        }
        Ok(tokens)
    }

    fn partial(&self, device: &Device) -> Result<Vec<u16>> {
        let cfg = self.cfg;
        let shard = Shard {
            device,
            cfg,
            tp: true,
        };
        if cfg.experts == 0 {
            return shard.experts(&self.x, &vec![0; self.routes.len()]);
        }
        let ids: Vec<_> = self
            .routes
            .iter()
            .flat_map(|route| route.ids.iter().copied())
            .collect();
        let input = gather(&self.x, cfg.width, (0..ids.len()).map(|i| i / cfg.topk));
        let slots = shard.experts(&input, &ids)?;
        let shared = shard.shared(&self.x, &self.gate)?;
        combine(cfg, &self.routes, &slots, &shared)
    }

    fn run<I: BufRead, O: Write>(
        &self,
        wire: &mut Wire<I, O>,
        nccl: &Nccl,
        devices: [&Device; 2],
    ) -> Result<()> {
        let sources: Vec<_> = (0..self.routes.len())
            .map(|i| usize::from(i >= self.sizes[0]))
            .collect();
        let placement = if self.ep {
            Some(Placement::new(self.cfg, &self.routes, &sources)?)
        } else {
            None
        };
        let ids: Vec<_> = self.routes.iter().map(|r| &r.ids).collect();
        let weights: Vec<_> = self.routes.iter().map(|r| &r.weights).collect();
        wire.send(json!({"ids":ids, "weights":weights, "matrix":placement.as_ref().map(Placement::matrix)}), &[])?;
        wire.grant(0)?;
        if let Some(plan) = placement {
            return self.ep_stages(wire, nccl, devices, plan);
        }
        let partials = [self.partial(devices[0])?, self.partial(devices[1])?];
        let mut drain = Err("no reduce notification".into());
        let outputs = device::reduce(nccl, devices, partials, || drain = wire.posted(0))?;
        drain?;
        let tokens = self.predictions(&outputs[0])?;
        wire.send(
            json!({"stage":0,"tokens":tokens,"bytes":self.x.len()*2}),
            &[&outputs[0], &outputs[1]],
        )
    }

    fn ep_stages<I: BufRead, O: Write>(
        &self,
        wire: &mut Wire<I, O>,
        nccl: &Nccl,
        devices: [&Device; 2],
        plan: Placement,
    ) -> Result<()> {
        let cfg = self.cfg;
        let mut wires = plan
            .wires
            .each_ref()
            .map(|jobs| gather(&self.x, cfg.width, jobs.iter().map(|j| j.row)));
        let mut drain = Err("no dispatch notification".into());
        let peer = device::exchange(nccl, devices, &mut wires, false, || drain = wire.posted(0))?;
        drain?;
        let mut assignments = [0; 2];
        for (rank, &device) in devices.iter().enumerate() {
            let jobs = plan.inbound(rank);
            let ids: Vec<_> = jobs.iter().map(|j| j.expert).collect();
            let input = [wires[rank].as_slice(), &wires[2 + rank]].concat();
            let shard = Shard {
                device,
                cfg,
                tp: false,
            };
            let values = shard.experts(&input, &ids)?;
            let split = wires[rank].len();
            wires[rank].copy_from_slice(&values[..split]);
            wires[2 + rank].copy_from_slice(&values[split..]);
            assignments[rank] = ids.len();
        }
        wire.send(
            json!({"stage":0, "peer":peer, "assignments":assignments}),
            &[],
        )?;
        if !wire.grant(1)? {
            return Ok(());
        }
        let mut drain = Err("no combine notification".into());
        let peer = device::exchange(nccl, devices, &mut wires, true, || drain = wire.posted(1))?;
        drain?;
        let slots = plan.restore(cfg, &wires)?;
        let mut shared = vec![];
        for (rank, &device) in devices.iter().enumerate() {
            let start = rank * self.sizes[0] * cfg.width;
            let x = &self.x[start..start + self.sizes[rank] * cfg.width];
            shared.extend(
                Shard {
                    device,
                    cfg,
                    tp: false,
                }
                .shared(x, &[])?,
            );
        }
        let output = combine(cfg, &self.routes, &slots, &shared)?;
        let tokens = self.predictions(&output)?;
        wire.send(
            json!({"stage":1,"peer":peer,"tokens":tokens}),
            &[&output, &slots],
        )
    }
}

pub fn probe() -> Result<()> {
    let mut wire = Wire {
        input: io::stdin().lock(),
        output: io::stdout().lock(),
    };
    let source = super::source();
    let devices = [Device::new(0, &source)?, Device::new(1, &source)?];
    let nccl = Nccl::new()?;
    while let Some(header) = wire.header()? {
        let batch = Batch::load(&mut wire, &header, &devices[0])?;
        batch.run(&mut wire, &nccl, devices.each_ref())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predictions_use_one_tail_per_source_and_reject_nonfinite_partials() {
        let cfg = Layout::named("nemotron").unwrap();
        let batch = Batch {
            cfg,
            sizes: [2, 1],
            ep: true,
            x: vec![0; 3 * cfg.width],
            gate: vec![],
            routes: vec![],
        };
        let mut values = batch.x.clone();
        for i in [12, cfg.width + 7, cfg.width + 8, 2 * cfg.width + 44] {
            values[i] = super::super::narrow(3.);
        }
        values[cfg.width + 256] = super::super::narrow(7.);
        assert_eq!(batch.predictions(&values).unwrap(), [7, 44]);
        values[0] = 0x7fc0;
        assert!(batch.predictions(&values).is_err());
    }

    #[test]
    fn refuse_bad_bounds_before_reading_payload() {
        for header in [
            json!({"case":"qwen3","mode":"ep","sizes":[1]}),
            json!({"case":"nemotron","mode":"ep","sizes":[0]}),
            json!({"case":"qwen3","mode":"tp","sizes":[1,1,1]}),
            json!({"case":"nemotron","mode":"ep","sizes":[1,129]}),
        ] {
            assert!(parse(&header).is_err());
        }
    }

    #[test]
    fn stage_permissions_cannot_skip_or_reorder_fences() {
        let mut wire = Wire {
            input: &b"{\"launch\":0}\n{\"drain\":1}\n{\"cancel\":1}\n"[..],
            output: Vec::new(),
        };
        assert!(wire.grant(0).unwrap());
        assert!(wire.posted(0).is_err());
        assert!(!wire.grant(1).unwrap());
        assert_eq!(wire.output, b"{\"posted\":0}\n");
        assert!(wire.grant(1).is_err());
    }
}
