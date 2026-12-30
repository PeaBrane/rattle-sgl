//! TP1 DeepSeek-V3 dense SwiGLU. E4M3 weights have an FP32 multiplier per
//! 128x128 block. BF16 inputs are dynamically quantized per row and group.
use super::driver::{
    Arg::{I32, Ptr},
    Buffer, Device,
};
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use std::io::{Read, Write};

type Result<T> = std::result::Result<T, String>;
pub(crate) const SOURCE: &str = concat!(include_str!("kernels.cu"), "\n", include_str!("fp8.cu"));
const HIDDEN: usize = 7168;
const MLP: usize = 18432;
const BLOCK: usize = 128;
const MAX_ROWS: usize = 128;
const WEIGHT_BYTES: usize = 3 * HIDDEN * MLP;
const SCALE_BYTES: usize = 4 * WEIGHT_BYTES / (BLOCK * BLOCK);

struct Projection {
    weight: Buffer,
    scales: Buffer,
    n: usize,
    k: usize,
}

fn validate(weight: &TensorView, scales: &TensorView, n: usize, k: usize) -> Result<()> {
    if n == 0
        || k == 0
        || !n.is_multiple_of(BLOCK)
        || !k.is_multiple_of(BLOCK)
        || weight.dtype() != Dtype::F8_E4M3
        || weight.shape() != [n, k]
        || scales.dtype() != Dtype::F32
        || scales.shape() != [n / BLOCK, k / BLOCK]
    {
        return Err(format!(
            "expected E4M3FN [{n}, {k}] and one FP32 scale per 128x128 block"
        ));
    }
    if weight.data().iter().any(|b| b & 0x7f == 0x7f) {
        return Err("nonfinite E4M3FN weight".into());
    }
    for &bytes in scales.data().as_chunks::<4>().0 {
        let scale = f32::from_le_bytes(bytes);
        if !scale.is_finite() || scale <= 0.0 {
            return Err("FP8 scales must be finite and positive".into());
        }
    }
    Ok(())
}

impl Projection {
    fn load(
        device: &Device,
        archive: &SafeTensors,
        name: &str,
        n: usize,
        k: usize,
    ) -> Result<Self> {
        let get = |suffix| {
            archive
                .tensor(&format!("{name}.{suffix}"))
                .map_err(|e| e.to_string())
        };
        let weight = get("weight")?;
        let scales = get("weight_scale_inv")?;
        validate(&weight, &scales, n, k).map_err(|e| format!("{name}: {e}"))?;
        let put = |bytes: &[u8]| -> Result<Buffer> {
            let buffer = device.alloc(bytes.len())?;
            device.upload(&buffer, bytes)?;
            Ok(buffer)
        };
        Ok(Self {
            weight: put(weight.data())?,
            scales: put(scales.data())?,
            n,
            k,
        })
    }
}

pub(super) struct Dense {
    device: Device,
    gate_up: Projection,
    down: Projection,
    input: Buffer,
    packed: Buffer,
    activated: Buffer,
    output: Buffer,
    codes: Buffer,
    steps: Buffer,
}

impl Dense {
    pub(super) fn load(ordinal: usize, archive: &SafeTensors) -> Result<Self> {
        if archive.len() != 4 {
            return Err("expected a packed FP8 gate/up and down block with two scale grids".into());
        }
        let device = Device::new(ordinal, SOURCE)?;
        let bf16 = |width| device.alloc(2 * MAX_ROWS * width);
        Ok(Self {
            gate_up: Projection::load(&device, archive, "gate_up", 2 * MLP, HIDDEN)?,
            down: Projection::load(&device, archive, "down", HIDDEN, MLP)?,
            input: bf16(HIDDEN)?,
            packed: bf16(2 * MLP)?,
            activated: bf16(MLP)?,
            output: bf16(HIDDEN)?,
            // Both projections use the same scratch space on the same stream.
            codes: device.alloc(MAX_ROWS * MLP)?,
            steps: device.alloc(MAX_ROWS * MLP / BLOCK * 4)?,
            device,
        })
    }

    pub(super) fn forward(&mut self, input: &[u8]) -> Result<&Buffer> {
        let rows = input.len() / (HIDDEN * 2);
        if !(1..=MAX_ROWS).contains(&rows) || input.len() != rows * HIDDEN * 2 {
            return Err("expected 1..=128 BF16 rows of width 7168".into());
        }
        self.device.upload(&self.input, input)?;
        // SAFETY: the only two calls use the immutable dimensions checked on
        // load. Every allocation belongs to this instance and covers MAX_ROWS.
        let project = |w: &Projection, x: &Buffer, y: &Buffer| unsafe {
            self.device.launch(
                "quantize_128",
                [(rows * w.k / BLOCK) as u32, 1, 1],
                [32, 1, 1],
                &[
                    Ptr(x.addr()),
                    Ptr(self.codes.addr()),
                    Ptr(self.steps.addr()),
                ],
            )?;
            self.device.launch(
                "block_fp8",
                [(w.n / 8) as u32, rows.div_ceil(16) as u32, 1],
                [32, 1, 1],
                &[
                    Ptr(self.codes.addr()),
                    Ptr(w.weight.addr()),
                    Ptr(self.steps.addr()),
                    Ptr(w.scales.addr()),
                    Ptr(y.addr()),
                    I32(rows as i32),
                    I32(w.n as i32),
                    I32(w.k as i32),
                ],
            )
        };
        project(&self.gate_up, &self.input, &self.packed)?;
        // SAFETY: packed is [rows, 2 * MLP] BF16, activated is [rows, MLP].
        unsafe {
            self.device.launch(
                "silu_mul",
                [rows as u32, 1, 1],
                [256, 1, 1],
                &[
                    Ptr(self.packed.addr()),
                    Ptr(self.activated.addr()),
                    I32(MLP as i32),
                ],
            )?;
        }
        project(&self.down, &self.activated, &self.output)?;
        Ok(&self.output)
    }
}

fn read_plan(reader: &mut impl Read) -> Result<Option<Vec<u8>>> {
    let mut header = [0; 4];
    reader
        .read_exact(&mut header)
        .map_err(|e| format!("FP8 plan: {e}"))?;
    let rows = u32::from_le_bytes(header) as usize;
    if rows == 0 {
        return Ok(None);
    }
    if rows > MAX_ROWS {
        return Err(format!("FP8 plan exceeds {MAX_ROWS} rows"));
    }
    let mut input = vec![0; rows * HIDDEN * 2];
    reader
        .read_exact(&mut input)
        .map_err(|e| format!("FP8 activations: {e}"))?;
    Ok(Some(input))
}

/// Keep one block resident across Rattle plans. The wire carries a little-endian
/// u32 row count (zero ends the probe), then BF16 rows. Return a proxy token
/// and the three BF16 stages for the independent parity harness.
pub fn probe() -> Result<()> {
    let path = std::env::var_os("SGL_FP8_WEIGHTS").ok_or("missing SGL_FP8_WEIGHTS")?;
    let mut dense = {
        let mut file = std::fs::File::open(path).map_err(|e| format!("FP8 archive: {e}"))?;
        let info = file.metadata().map_err(|e| e.to_string())?;
        // Allow up to 1 MiB for the four-tensor safetensors header.
        let payload = (WEIGHT_BYTES + SCALE_BYTES) as u64;
        if !info.is_file() || !(payload + 8..=payload + (1 << 20)).contains(&info.len()) {
            return Err("expected one packed V3 FP8 dense block".into());
        }
        let mut bytes = vec![0; info.len() as usize];
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let archive = SafeTensors::deserialize(&bytes).map_err(|e| e.to_string())?;
        Dense::load(0, &archive)?
    };
    let prediction = dense.device.alloc(4)?;
    let mut reader = std::io::stdin().lock();
    let mut writer = std::io::stdout().lock();
    while let Some(input) = read_plan(&mut reader)? {
        let rows = input.len() / (HIDDEN * 2);
        let tail = dense.forward(&input)?.at((rows - 1) * HIDDEN * 2)?;
        // SAFETY: exactly one complete BF16 row at tail and one output ID.
        unsafe {
            dense.device.launch(
                "greedy",
                [1, 1, 1],
                [256, 1, 1],
                &[Ptr(tail), Ptr(prediction.addr()), I32(HIDDEN as i32)],
            )?;
        }
        let mut id = [0; 4];
        dense.device.download(&prediction, &mut id)?;
        let id = u32::from_le_bytes(id);
        if id >= HIDDEN as u32 {
            return Err("nonfinite FP8 output".into());
        }
        let proxy = 256 + id % 256;
        writer
            .write_all(&proxy.to_le_bytes())
            .map_err(|e| e.to_string())?;
        for (stage, width) in [
            (&dense.packed, 2 * MLP),
            (&dense.activated, MLP),
            (&dense.output, HIDDEN),
        ] {
            let mut bytes = vec![0; rows * width * 2];
            dense.device.download(stage, &mut bytes)?;
            writer.write_all(&bytes).map_err(|e| e.to_string())?;
        }
        writer.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn block_grid_and_e4m3fn_are_checked_before_upload() {
        let n = 2 * BLOCK;
        let k = 3 * BLOCK;
        let mut data = vec![0x7e; n * k];
        data[0] = 0xfe; // Both finite extremes are valid E4M3FN.
        let view = |dtype, shape| TensorView::new(dtype, shape, &data).unwrap();
        let values = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let grid = values.map(f32::to_le_bytes).concat();
        let scales = TensorView::new(Dtype::F32, vec![2, 3], &grid).unwrap();
        let transposed = TensorView::new(Dtype::F32, vec![3, 2], &grid).unwrap();
        let weight = view(Dtype::F8_E4M3, vec![n, k]);
        validate(&weight, &scales, n, k).unwrap();
        assert!(validate(&weight, &transposed, n, k).is_err());
        assert!(validate(&view(Dtype::F8_E5M2, vec![n, k]), &scales, n, k).is_err());
        assert!(validate(&view(Dtype::F8_E4M3, vec![k, n]), &scales, n, k).is_err());
        for invalid in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            let mut bad = values;
            bad[5] = invalid;
            let grid = bad.map(f32::to_le_bytes).concat();
            let scales = TensorView::new(Dtype::F32, vec![2, 3], &grid).unwrap();
            assert!(validate(&weight, &scales, n, k).is_err());
        }
        data[n * k - 1] = 0xff;
        let weight = TensorView::new(Dtype::F8_E4M3, vec![n, k], &data).unwrap();
        assert!(validate(&weight, &scales, n, k).is_err());
    }

    #[test]
    fn plan_boundaries_keep_prefill_and_decode_separate() {
        let mut stream = Vec::new();
        for count in [128u32, 15, 1] {
            stream.extend(count.to_le_bytes());
            stream.extend(vec![count as u8; count as usize * HIDDEN * 2]);
        }
        stream.extend(0u32.to_le_bytes());
        let mut reader = Cursor::new(stream);
        for count in [128, 15, 1] {
            assert_eq!(
                read_plan(&mut reader).unwrap().unwrap(),
                vec![count as u8; count * HIDDEN * 2]
            );
        }
        assert!(read_plan(&mut reader).unwrap().is_none());
        assert!(read_plan(&mut reader).is_err());
        assert!(read_plan(&mut &1u32.to_le_bytes()[..]).is_err());
        assert!(
            read_plan(&mut &129u32.to_le_bytes()[..])
                .unwrap_err()
                .contains("exceeds")
        );
    }
}
