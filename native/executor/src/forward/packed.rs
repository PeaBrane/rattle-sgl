//! TP1 attention slices. The probes feed synthetic tensors and checked
//! scheduler plans to the same native device, packer and transfer lanes.
mod copy;
mod dsa;
mod mla;

use super::driver::{
    Arg::{F32, I32, Ptr},
    Buffer, Device,
};
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use sgl_device::{Layout, Mode, Row};
use std::{
    env, fs,
    io::{self, BufRead},
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, String>;
const SOURCE: &str = include_str!("packed.cu");
pub(super) const SLOT_BYTES: usize = (512 + 64) * 2;

#[derive(Clone, Copy)]
struct Config {
    hidden: usize,
    rank: usize,
    heads: usize,
    eps: f32,
    theta: f64,
    factor: f64,
    beta_fast: f64,
    context: usize,
    dim: usize,
    value: usize,
    indexer: u8,
}

impl Config {
    fn profile(name: &str) -> Result<Self> {
        let v3 = Self {
            hidden: 7168,
            rank: 1536,
            heads: 128,
            eps: 1e-6,
            theta: 10000.,
            factor: 40.,
            beta_fast: 32.,
            context: 163840,
            dim: 128,
            value: 128,
            indexer: 0,
        };
        Ok(match name {
            "post-rope" | "v3-r1" | "tier" | "split" => v3,
            "kimi-k2" => Self {
                heads: 64,
                theta: 50000.,
                factor: 32.,
                beta_fast: 1.,
                context: 131072,
                ..v3
            },
            "glm-4.7-flash" => Self {
                hidden: 2048,
                rank: 768,
                heads: 20,
                dim: 192,
                value: 256,
                eps: 1e-5,
                theta: 1e6,
                factor: 1.,
                context: 202752,
                ..v3
            },
            "deepseek-v3.2" => Self {
                indexer: 1,
                heads: 64,
                context: 4096,
                ..v3
            },
            "glm-5" | "glm-5.1" | "glm-5.2" | "glm-5.3" => {
                let indexer = match name {
                    "glm-5" => 2,
                    "glm-5.1" => 3,
                    "glm-5.2" => 4,
                    _ => 5,
                };
                Self {
                    indexer,
                    hidden: 6144,
                    rank: 2048,
                    heads: 32,
                    eps: 1e-5,
                    theta: if indexer < 4 { 1e6 } else { 8e6 },
                    factor: 1.,
                    context: 4096,
                    ..v3
                }
            }
            _ => return Err(format!("unknown packed slice {name}")),
        })
    }

    fn scale(self) -> f32 {
        ((1. + self.factor.ln() / 10.).powi(2) / ((self.dim + 64) as f64).sqrt()) as f32
    }

    fn frequencies(self) -> [f64; 32] {
        let boundary =
            |turns: f64| 32. * (4096. / (std::f64::consts::TAU * turns)).ln() / self.theta.ln();
        let lo = boundary(self.beta_fast).floor();
        let hi = boundary(1.).ceil();
        std::array::from_fn(|i| {
            let blend = ((i as f64 - lo) / (hi - lo).max(0.001)).clamp(0., 1.);
            self.theta.powf(-(i as f64) / 32.) * (1. - blend + blend / self.factor)
        })
    }

    fn phases(self, positions: &[usize]) -> Result<Vec<u8>> {
        if positions.is_empty() || positions.iter().any(|&p| p >= self.context) {
            return Err("invalid rotary position".into());
        }
        let freq = self.frequencies();
        let mut out = Vec::with_capacity(positions.len() * 64 * 4);
        for &pos in positions {
            for f in freq {
                let (s, c) = (pos as f64 * f).sin_cos();
                out.extend((s as f32).to_ne_bytes());
                out.extend((c as f32).to_ne_bytes());
            }
        }
        Ok(out)
    }
}

fn tensor<'a>(
    archive: &SafeTensors<'a>,
    name: &str,
    shape: &[usize],
    dtype: Dtype,
) -> Result<&'a [u8]> {
    let t = archive.tensor(name).map_err(|e| format!("{name}: {e}"))?;
    if t.shape() != shape || t.dtype() != dtype {
        return Err(format!("{name}: expected {dtype:?} {shape:?}"));
    }
    Ok(t.data())
}

fn upload(d: &Device, bytes: &[u8]) -> Result<Buffer> {
    let out = d.alloc(bytes.len())?;
    d.upload(&out, bytes)?;
    Ok(out)
}

fn read(d: &Device, b: &Buffer, bytes: usize) -> Result<Vec<u8>> {
    let mut data = vec![0; bytes];
    d.download(b, &mut data)?;
    Ok(data)
}

fn dump(d: &Device, dir: &Path, name: &str, b: &Buffer, bytes: usize) -> Result<()> {
    fs::write(dir.join(name), read(d, b, bytes)?).map_err(|e| e.to_string())
}

fn inputs(d: &Device, table: &[u8], width: usize, ids: &[u32]) -> Result<Buffer> {
    let mut data = Vec::with_capacity(ids.len() * width * 2);
    for &token in ids {
        let base = token as usize * width * 2;
        data.extend_from_slice(
            table
                .get(base..base + width * 2)
                .ok_or("invalid slice input ID")?,
        );
    }
    upload(d, &data)
}

// Both slices use a BF16 low-rank query projection with FP32 RMS statistics.
struct Query {
    hidden: Vec<u8>,
    qa: Buffer,
    gain: Buffer,
    qb: Buffer,
}

impl Query {
    fn load(d: &Device, cfg: Config, a: &SafeTensors, vocab: usize) -> Result<Self> {
        let (qa, gain, qb, dtype, width) = if cfg.indexer == 0 {
            (
                "q_a_proj.weight",
                "q_a_layernorm.weight",
                "q_b_proj.weight",
                Dtype::BF16,
                cfg.dim + 64,
            )
        } else {
            ("qa", "gain", "qb", Dtype::F32, 128)
        };
        Ok(Self {
            hidden: tensor(a, "hidden", &[vocab, cfg.hidden], Dtype::BF16)?.to_vec(),
            qa: upload(d, tensor(a, qa, &[cfg.rank, cfg.hidden], Dtype::BF16)?)?,
            gain: upload(d, tensor(a, gain, &[cfg.rank], dtype)?)?,
            qb: upload(
                d,
                tensor(a, qb, &[cfg.heads * width, cfg.rank], Dtype::BF16)?,
            )?,
        })
    }

    fn project(
        &self,
        d: &Device,
        cfg: Config,
        ids: &[u32],
        phases: &Buffer,
    ) -> Result<(Buffer, Buffer)> {
        let n = ids.len();
        let width = if cfg.indexer == 0 { cfg.dim + 64 } else { 128 };
        let x = inputs(d, &self.hidden, cfg.hidden, ids)?;
        let qr = d.alloc(n * cfg.rank * 2)?;
        let q = d.alloc(n * cfg.heads * width * 2)?;
        d.linear(&x, &self.qa, &qr, n, cfg.hidden, cfg.rank)?;
        // SAFETY: fixed profile, one block per allocated row. DSA gain is FP32.
        unsafe {
            d.launch(
                "rms",
                [n as u32, 1, 1],
                [128, 1, 1],
                &[
                    Ptr(qr.addr()),
                    Ptr(self.gain.addr()),
                    I32(cfg.rank as i32),
                    I32(cfg.rank as i32),
                    F32(cfg.eps),
                    I32(i32::from(cfg.indexer != 0)),
                ],
            )?;
        }
        d.linear(&qr, &self.qb, &q, n, cfg.rank, cfg.heads * width)?;
        rotate(d, &q, phases, n, cfg.heads, width, cfg.indexer)?;
        Ok((x, q))
    }
}

// MLA rotates the last 64 channels, DSA the first 64. Only DeepSeek's
// indexer pairs two halves instead of interleaving adjacent components.
fn rotate(
    d: &Device,
    x: &Buffer,
    phases: &Buffer,
    n: usize,
    heads: usize,
    width: usize,
    tag: u8,
) -> Result<()> {
    let start = if tag == 0 { width - 64 } else { 0 };
    // SAFETY: all callers supply [n,heads,width] and [n,32,2].
    unsafe {
        d.launch(
            "rotate",
            [n as u32, heads as u32, 1],
            [32, 1, 1],
            &[
                Ptr(x.addr()),
                Ptr(phases.addr()),
                I32(width as i32),
                I32(start as i32),
                I32(i32::from(tag == 1)),
            ],
        )
    }
}

fn parse_rows(value: &Value) -> Result<Vec<Row>> {
    value
        .as_array()
        .ok_or("expected scheduler rows")?
        .iter()
        .map(|v| {
            let id = |k: &str| {
                v[k].as_u64()
                    .filter(|&x| x != 0)
                    .ok_or("invalid row identity")
            };
            Ok(Row {
                rid: id("rid")?,
                ticket: id("ticket")?,
                start: serde_json::from_value(v["start"].clone()).map_err(|e| e.to_string())?,
                tokens: serde_json::from_value(v["tokens"].clone()).map_err(|e| e.to_string())?,
                pages: serde_json::from_value(v["pages"].clone()).map_err(|e| e.to_string())?,
            })
        })
        .collect()
}

fn requests(mut run: impl FnMut(Value) -> Result<()>) -> Result<()> {
    for line in io::stdin().lock().lines() {
        let line = line.map_err(|e| e.to_string())?;
        run(serde_json::from_str(&line).map_err(|e| e.to_string())?)?;
        println!("OK");
    }
    Ok(())
}

pub fn probe() -> Result<()> {
    let name = env::var("SGL_PACKED_CASE").map_err(|_| "expected SGL_PACKED_CASE")?;
    let dir = PathBuf::from(env::var_os("SGL_PACKED_DIR").ok_or("expected SGL_PACKED_DIR")?);
    let cfg = Config::profile(&name)?;
    let data = fs::read(dir.join("input.safetensors")).map_err(|e| e.to_string())?;
    let archive = SafeTensors::deserialize(&data).map_err(|e| e.to_string())?;
    if name == "tier" || name == "split" {
        let mode = if name == "tier" { Mode::Tier } else { Mode::Pd };
        return copy::serve(mode, cfg, &archive, &dir);
    }
    if cfg.indexer != 0 {
        let mut slice = dsa::Indexer::new(cfg, &archive)?;
        return requests(|v| slice.execute(&parse_rows(&v)?, &dir));
    }
    let layout = Layout {
        pages: 32,
        width: 16,
        limit: 2,
    };
    let mut slice = mla::Layer::new(0, cfg, layout, &archive, name == "post-rope")?;
    requests(|v| {
        if let Some(positions) = v.get("positions") {
            let p: Vec<usize> =
                serde_json::from_value(positions.clone()).map_err(|e| e.to_string())?;
            return slice.positions(&p, &dir);
        }
        if let Some(page) = v["clear"].as_u64() {
            return slice.poison(page as usize);
        }
        let ids = slice.execute(&parse_rows(&v)?, &dir, false)?;
        fs::write(dir.join("proxy.json"), serde_json::json!(ids).to_string())
            .map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yarn_boundaries_and_context() {
        for (name, theta, factor, lo, hi) in [
            ("v3-r1", 10000_f64, 40., 10., 23.),
            ("kimi-k2", 50000., 32., 19., 20.),
            ("glm-4.7-flash", 1e6, 1., 0., 1.),
        ] {
            let cfg = Config::profile(name).unwrap();
            for (j, freq) in cfg.frequencies().iter().enumerate() {
                let ramp = ((j as f64 - lo) / (hi - lo)).clamp(0., 1.);
                let target = (1. - ramp + ramp / factor) / theta.powf(j as f64 / 32.);
                assert!((freq - target).abs() < 1e-14);
            }
            assert_eq!(
                cfg.phases(&[0, 4096, cfg.context - 1]).unwrap().len(),
                3 * 64 * 4
            );
            assert!(cfg.phases(&[cfg.context]).is_err());
        }
        assert_eq!(Config::profile("v3-r1").unwrap().scale(), 0.13523378);
        assert!(Config::profile("unrecognized").is_err());
    }
}
