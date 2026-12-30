//! NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 at bf77c3174f68ad409e1c2aa60daeb46e32d1c606.
//! The caller owns the tensors. Only expert address tables need device storage.
use super::driver::{Buffer, Device};
use serde_json::Value;
use std::collections::HashMap;

const PATTERN: &[u8] = b"MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME";
const H: usize = 2688;
const EXPERTS: usize = 128;

pub(super) struct Weights<B = Buffer> {
    pub embed: B,
    pub norm: B,
    pub head: B,
    pub layers: Vec<(B, Mixer<B>)>,
}

pub(super) enum Mixer<B = Buffer> {
    Mamba {
        input: B,
        conv: B,
        bias: B,
        dt: B,
        a: B,
        d: B,
        norm: B,
        output: B,
    },
    Attention {
        q: B,
        k: B,
        v: B,
        o: B,
    },
    Experts {
        router: B,
        correction: B,
        up: B,
        down: B,
        shared_up: B,
        shared_down: B,
    },
}

#[derive(Clone, Copy)]
struct Span {
    addr: u64,
    bytes: usize,
}

#[derive(Clone, Copy)]
enum Dtype {
    Bf16,
    F32,
}

impl Dtype {
    fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::F32 => "f32",
        }
    }

    fn bytes(self, dims: &[usize]) -> usize {
        // These dimensions always come from the fixed architecture below.
        let width = match self {
            Self::Bf16 => 2,
            Self::F32 => 4,
        };
        width * dims.iter().product::<usize>()
    }
}

// Walk one schema for both preflight and binding. Expert addresses must be in
// numerical ID order, independent of JSON iteration order or shard boundaries.
fn layout<B>(
    mut read: impl FnMut(&str, Dtype, &[usize]) -> Result<Span, String>,
    bind: impl Fn(Span) -> Result<B, String>,
    upload: impl Fn(&[u8]) -> Result<B, String>,
) -> Result<Weights<B>, String> {
    use Dtype::{Bf16, F32};
    let embed = bind(read("backbone.embeddings.weight", Bf16, &[131072, H])?)?;
    let norm = bind(read("backbone.norm_f.weight", Bf16, &[H])?)?;
    let head = bind(read("lm_head.weight", Bf16, &[131072, H])?)?;
    let mut layers = Vec::with_capacity(PATTERN.len());
    for (i, &kind) in PATTERN.iter().enumerate() {
        let layer = format!("backbone.layers.{i}");
        let input_norm = bind(read(&format!("{layer}.norm.weight"), Bf16, &[H])?)?;
        let mut w = |name: &str, dtype, shape: &[usize]| {
            bind(read(&format!("{layer}.mixer.{name}"), dtype, shape)?)
        };
        let mixer = match kind {
            b'M' => Mixer::Mamba {
                input: w("in_proj.weight", Bf16, &[10304, H])?,
                conv: w("conv1d.weight", Bf16, &[6144, 1, 4])?,
                bias: w("conv1d.bias", Bf16, &[6144])?,
                dt: w("dt_bias", F32, &[64])?,
                a: w("A_log", F32, &[64])?,
                d: w("D", F32, &[64])?,
                norm: w("norm.weight", Bf16, &[4096])?,
                output: w("out_proj.weight", Bf16, &[H, 4096])?,
            },
            b'*' => Mixer::Attention {
                q: w("q_proj.weight", Bf16, &[4096, H])?,
                k: w("k_proj.weight", Bf16, &[256, H])?,
                v: w("v_proj.weight", Bf16, &[256, H])?,
                o: w("o_proj.weight", Bf16, &[H, 4096])?,
            },
            b'E' => {
                let router = w("gate.weight", F32, &[EXPERTS, H])?;
                let correction = w("gate.e_score_correction_bias", F32, &[EXPERTS])?;
                let shared_up = w("shared_experts.up_proj.weight", Bf16, &[3712, H])?;
                let shared_down = w("shared_experts.down_proj.weight", Bf16, &[H, 3712])?;
                let mut table = |projection: &str, shape: &[usize]| {
                    let mut bytes = [[0; 8]; EXPERTS];
                    for (e, slot) in bytes.iter_mut().enumerate() {
                        let key = format!("{layer}.mixer.experts.{e}.{projection}_proj.weight");
                        let span = read(&key, Bf16, shape)?;
                        *slot = span.addr.to_le_bytes();
                    }
                    upload(bytes.as_flattened())
                };
                Mixer::Experts {
                    router,
                    correction,
                    up: table("up", &[1856, H])?,
                    down: table("down", &[H, 1856])?,
                    shared_up,
                    shared_down,
                }
            }
            _ => unreachable!(),
        };
        layers.push((input_norm, mixer));
    }
    Ok(Weights {
        embed,
        norm,
        head,
        layers,
    })
}

fn prepare<B>(
    weights: &Value,
    bind: impl Fn(Span) -> Result<B, String>,
    upload: impl Fn(&[u8]) -> Result<B, String>,
) -> Result<Weights<B>, String> {
    let object = weights.as_object().ok_or("expected Nemotron tensor map")?;
    let mut tensors = HashMap::new();
    let mut ranges = Vec::new();
    let check = |key: &str, dtype: Dtype, dims: &[usize]| {
        let entry = object.get(key).ok_or_else(|| format!("missing {key}"))?;
        let Some([address, kind, shape]) = entry.as_array().map(Vec::as_slice) else {
            return Err(format!("{key}: expected [address, dtype, shape]"));
        };
        let shape_matches = shape.as_array().is_some_and(|sizes| {
            sizes
                .iter()
                .map(Value::as_u64)
                .eq(dims.iter().map(|&d| Some(d as u64)))
        });
        if kind.as_str() != Some(dtype.name()) || !shape_matches {
            return Err(format!("{key}: expected {} {dims:?}", dtype.name()));
        }
        let addr = address
            .as_u64()
            .ok_or_else(|| format!("{key}: invalid address"))?;
        if addr == 0 || !addr.is_multiple_of(16) {
            return Err(format!("{key}: null or unaligned device address"));
        }
        let bytes = dtype.bytes(dims);
        let end = addr
            .checked_add(bytes as u64)
            .ok_or_else(|| format!("{key}: address overflow"))?;
        let span = Span { addr, bytes };
        tensors.insert(key.to_owned(), span);
        ranges.push((addr, end, key.to_owned()));
        Ok(span)
    };
    layout(check, |_| Ok(()), |_| Ok(()))?;
    if let Some(extra) = object.keys().find(|key| !tensors.contains_key(*key)) {
        return Err(format!("unexpected Nemotron tensor {extra}"));
    }
    ranges.sort_unstable_by_key(|r| r.0);
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(format!(
                "overlapping tensors {} and {}",
                pair[0].2, pair[1].2
            ));
        }
    }
    layout(|name, _, _| Ok(tensors[name]), bind, upload)
}

/// # Safety
/// Each entry must identify a contiguous, initialized tensor on this device
/// matching its manifest. Keep all backing allocations live and immutable
/// until every consumer, including any queued CUDA work, has finished.
pub(super) unsafe fn load(device: &Device, weights: &Value) -> Result<Weights, String> {
    prepare(
        weights,
        // SAFETY: the caller guarantees allocation provenance and lifetime.
        |span| unsafe { device.borrow(span.addr, span.bytes) },
        |bytes| {
            let buffer = device.alloc(bytes.len())?;
            device.upload(&buffer, bytes)?;
            Ok(buffer)
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn fixture() -> Value {
        let mut entries = serde_json::Map::new();
        let mut addr = 1u64 << 40;
        layout(
            |key, dtype, dims| {
                let descriptor = json!([addr, dtype.name(), dims]);
                assert!(entries.insert(key.into(), descriptor).is_none());
                let span = Span {
                    addr,
                    bytes: dtype.bytes(dims),
                };
                addr += span.bytes as u64;
                Ok(span)
            },
            |_| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
        // Pinned index, after the caller promotes the small FP32 tensors.
        assert_eq!(entries.len(), 6243);
        assert_eq!(addr - (1u64 << 40), 63_171_722_240);
        Value::Object(entries)
    }

    #[test]
    fn expert_tables_preserve_numeric_ids_and_projection_direction() {
        let input = fixture();
        let weights = prepare(
            &input,
            |span| Ok(vec![span.addr, span.bytes as u64]),
            |data| {
                Ok(data
                    .as_chunks::<8>()
                    .0
                    .iter()
                    .map(|&chunk| u64::from_le_bytes(chunk))
                    .collect())
            },
        )
        .unwrap();
        assert_eq!(weights.layers.len(), 52);
        let Mixer::Mamba { conv, dt, .. } = &weights.layers[0].1 else {
            panic!()
        };
        assert_eq!((conv[1], dt[1]), (6144 * 4 * 2, 64 * 4));
        let Mixer::Attention { q, k, .. } = &weights.layers[5].1 else {
            panic!()
        };
        assert_eq!((q[1], k[1]), (4096 * 2688 * 2, 256 * 2688 * 2));
        let Mixer::Experts { up, down, .. } = &weights.layers[51].1 else {
            panic!()
        };
        for (kind, table) in [("up", up), ("down", down)] {
            assert_eq!(table.len(), 128);
            for (expert, &address) in table.iter().enumerate() {
                let name = format!("backbone.layers.51.mixer.experts.{expert}.{kind}_proj.weight");
                assert_eq!(input[name][0], address);
            }
        }
    }

    #[test]
    fn malformed_or_aliased_manifest_never_touches_the_device() {
        let mut input = fixture();
        let reject = |manifest: &Value, reason: &str| {
            let outcome = prepare::<()>(
                manifest,
                |_| panic!("premature device borrow"),
                |_| panic!("premature address table upload"),
            );
            assert!(matches!(outcome, Err(error) if error.contains(reason)));
        };
        let last = "backbone.layers.51.mixer.experts.127.down_proj.weight";
        let first = input["backbone.embeddings.weight"][0].as_u64().unwrap();
        for (name, field, invalid, reason) in [
            (last, 0, json!(first + 16), "overlapping"),
            (last, 0, json!(u64::MAX - 15), "overflow"),
            (last, 0, json!(0), "null"),
            (last, 0, json!(first + 2), "unaligned"),
            (last, 0, json!(-1), "invalid address"),
            (last, 2, json!([1856, 2688]), "expected bf16"),
            (
                "backbone.layers.0.mixer.conv1d.weight",
                2,
                json!([6144, 4]),
                "expected bf16",
            ),
            (
                "backbone.layers.1.mixer.gate.weight",
                1,
                json!("bf16"),
                "expected f32",
            ),
        ] {
            let original = std::mem::replace(&mut input[name][field], invalid);
            reject(&input, reason);
            input[name][field] = original;
        }
        input["other"] = input["lm_head.weight"].clone();
        reject(&input, "unexpected");
        input.as_object_mut().unwrap().remove(last);
        reject(&input, "missing");
    }
}
