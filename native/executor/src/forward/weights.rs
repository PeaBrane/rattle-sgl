//! One unsharded Qwen3-0.6B checkpoint. The embedding also projects logits.
use super::driver::{Buffer, Device};
use super::{EPS, HEAD_DIM, HIDDEN, KV, KV_HEADS, LAYERS, MLP, Q, Q_HEADS, THETA};
use safetensors::{Dtype, SafeTensors};
use serde_json::{Value, json};
use sgl_device::VOCAB;
use std::{borrow::Cow, fs::File, io::Read, path::Path};

const CONTEXT: usize = 40960;

pub(super) struct Weights {
    pub(super) embed: Buffer,
    pub(super) layers: Vec<Layer>,
    pub(super) norm: Buffer,
    pub(super) context: usize,
}

pub(super) struct Layer<B = Buffer> {
    pub(super) input_norm: B,
    pub(super) qkv: B,
    pub(super) q_norm: B,
    pub(super) k_norm: B,
    pub(super) o: B,
    pub(super) post_norm: B,
    pub(super) gate_up: B,
    pub(super) down: B,
}

fn check_config(bytes: &[u8]) -> Result<(), String> {
    let config: Value = serde_json::from_slice(bytes).map_err(|e| format!("config.json: {e}"))?;
    let expected = json!({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "torch_dtype": "bfloat16",
        "vocab_size": VOCAB,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "hidden_size": HIDDEN,
        "intermediate_size": MLP,
        "max_position_embeddings": CONTEXT,
        "hidden_act": "silu",
        "attention_bias": false,
        "tie_word_embeddings": true,
        "use_sliding_window": false,
        "sliding_window": null,
        "rope_scaling": null,
        "rope_parameters": null,
        "quantization_config": null,
    });
    for (key, value) in expected.as_object().unwrap() {
        if config[key] != *value {
            return Err(format!("unsupported Qwen3-0.6B config field {key}"));
        }
    }
    for (key, value) in [("rms_norm_eps", EPS), ("rope_theta", THETA)] {
        if config[key].as_f64() != Some(value) {
            return Err(format!("unsupported Qwen3-0.6B config field {key}"));
        }
    }
    Ok(())
}

fn tensor<'a>(archive: &SafeTensors<'a>, name: &str, shape: &[usize]) -> Result<&'a [u8], String> {
    let view = archive.tensor(name).map_err(|e| format!("{name}: {e}"))?;
    if view.dtype() != Dtype::BF16 || view.shape() != shape {
        return Err(format!(
            "{name}: expected BF16 {shape:?}, got {:?} {:?}",
            view.dtype(),
            view.shape()
        ));
    }
    Ok(view.data())
}

fn layer<B>(
    archive: &SafeTensors<'_>,
    index: usize,
    put: impl Fn(&[&[u8]]) -> Result<B, String>,
) -> Result<Layer<B>, String> {
    let w = |key: &str, shape: &[usize]| {
        tensor(
            archive,
            &format!("model.layers.{index}.{key}.weight"),
            shape,
        )
    };
    Ok(Layer {
        input_norm: put(&[w("input_layernorm", &[HIDDEN])?])?,
        qkv: put(&[
            w("self_attn.q_proj", &[Q, HIDDEN])?,
            w("self_attn.k_proj", &[KV, HIDDEN])?,
            w("self_attn.v_proj", &[KV, HIDDEN])?,
        ])?,
        q_norm: put(&[w("self_attn.q_norm", &[HEAD_DIM])?])?,
        k_norm: put(&[w("self_attn.k_norm", &[HEAD_DIM])?])?,
        o: put(&[w("self_attn.o_proj", &[HIDDEN, Q])?])?,
        post_norm: put(&[w("post_attention_layernorm", &[HIDDEN])?])?,
        gate_up: put(&[
            w("mlp.gate_proj", &[MLP, HIDDEN])?,
            w("mlp.up_proj", &[MLP, HIDDEN])?,
        ])?,
        down: put(&[w("mlp.down_proj", &[HIDDEN, MLP])?])?,
    })
}

fn rows<'a>(parts: &[&'a [u8]]) -> Cow<'a, [u8]> {
    match parts {
        [single] => Cow::Borrowed(single),
        _ => Cow::Owned(parts.concat()),
    }
}

fn read(dir: &Path, name: &str, limit: u64) -> Result<Vec<u8>, String> {
    let mut file = File::open(dir.join(name)).map_err(|e| format!("{name}: {e}"))?;
    let info = file.metadata().map_err(|e| format!("{name}: {e}"))?;
    if !info.is_file() || info.len() > limit {
        return Err(format!("unsupported {name} file or size"));
    }
    let mut bytes = vec![0; info.len() as usize];
    file.read_exact(&mut bytes)
        .map_err(|e| format!("{name}: {e}"))?;
    Ok(bytes)
}

#[cfg(test)]
include!("../../../../tests/native_abi/fixture.rs");

impl Weights {
    pub(super) fn load(path: &str, device: &Device) -> Result<Self, String> {
        #[cfg(test)]
        if path == "native-abi" {
            return Self::fixture(device);
        }
        let dir = Path::new(path);
        check_config(&read(dir, "config.json", 1 << 20)?)?;
        let bytes = read(dir, "model.safetensors", 2 << 30)?;
        // SafeTensors validates contiguous offsets and exact payload lengths.
        let archive =
            SafeTensors::deserialize(&bytes).map_err(|e| format!("model.safetensors: {e}"))?;
        let embed_shape = [VOCAB as usize, HIDDEN];
        let embed = tensor(&archive, "model.embed_tokens.weight", &embed_shape)?;
        let norm = tensor(&archive, "model.norm.weight", &[HIDDEN])?;
        // Validate every layer before allocating device storage or fusing any rows.
        for index in 0..LAYERS {
            layer(&archive, index, |_| Ok(()))?;
        }
        let has_head = archive.names().contains(&"lm_head.weight");
        if archive.len() != 2 + LAYERS * 11 + usize::from(has_head) {
            return Err("unexpected tensors in Qwen3-0.6B checkpoint".into());
        }
        if has_head && tensor(&archive, "lm_head.weight", &embed_shape)? != embed {
            return Err("lm_head.weight differs from the tied embedding".into());
        }

        let put = |parts: &[&[u8]]| -> Result<Buffer, String> {
            let data = rows(parts);
            let buffer = device.alloc(data.len())?;
            device.upload(&buffer, &data)?;
            Ok(buffer)
        };
        Ok(Self {
            embed: put(&[embed])?,
            layers: (0..LAYERS)
                .map(|i| layer(&archive, i, put))
                .collect::<Result<_, _>>()?,
            norm: put(&[norm])?,
            context: CONTEXT,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{serialize, tensor::TensorView};

    #[test]
    fn requires_tied_bf16_qwen3_with_the_kernel_geometry() {
        let config = json!({
            "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3",
            "torch_dtype": "bfloat16", "vocab_size": 151936, "num_hidden_layers": 28,
            "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
            "hidden_size": 1024, "intermediate_size": 3072, "max_position_embeddings": 40960,
            "hidden_act": "silu", "attention_bias": false, "tie_word_embeddings": true,
            "use_sliding_window": false, "rms_norm_eps": 1e-6, "rope_theta": 1000000
        });
        check_config(config.to_string().as_bytes()).unwrap();
        for (key, bad) in [
            ("tie_word_embeddings", json!(false)),
            ("torch_dtype", json!("float16")),
            ("num_key_value_heads", json!(4)),
            ("max_position_embeddings", json!(40961)),
            ("rope_theta", json!(10000)),
            ("rms_norm_eps", json!(1e-5)),
            ("rope_scaling", json!({"type":"linear"})),
        ] {
            let mut other = config.clone();
            other[key] = bad;
            assert!(
                check_config(other.to_string().as_bytes())
                    .unwrap_err()
                    .contains(key)
            );
        }
    }

    #[test]
    fn rejects_missing_wrong_shape_and_wrong_dtype_even_at_equal_byte_length() {
        let data = [0; 12];
        let bytes = serialize(
            [
                (
                    "w",
                    TensorView::new(Dtype::BF16, vec![3, 2], &data).unwrap(),
                ),
                (
                    "half",
                    TensorView::new(Dtype::F16, vec![2, 3], &data).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        let archive = SafeTensors::deserialize(&bytes).unwrap();
        for name in ["missing", "w", "half"] {
            assert!(tensor(&archive, name, &[2, 3]).unwrap_err().contains(name));
        }
    }

    #[test]
    fn fuses_qkv_and_gate_up_in_execution_order_from_one_full_size_layer() {
        let fields = [
            ("self_attn.k_proj", vec![1024, 1024]),
            ("self_attn.v_proj", vec![1024, 1024]),
            ("self_attn.q_proj", vec![2048, 1024]),
            ("mlp.up_proj", vec![3072, 1024]),
            ("mlp.gate_proj", vec![3072, 1024]),
            ("mlp.down_proj", vec![1024, 3072]),
            ("self_attn.o_proj", vec![1024, 2048]),
            ("self_attn.q_norm", vec![128]),
            ("self_attn.k_norm", vec![128]),
            ("input_layernorm", vec![1024]),
            ("post_attention_layernorm", vec![1024]),
        ];
        let payloads: Vec<_> = fields
            .iter()
            .enumerate()
            .map(|(i, (_, shape))| vec![i as u8; 2 * shape.iter().product::<usize>()])
            .collect();
        let views = fields
            .into_iter()
            .zip(&payloads)
            .map(|((key, shape), data)| {
                (
                    format!("model.layers.9.{key}.weight"),
                    TensorView::new(Dtype::BF16, shape, data).unwrap(),
                )
            });
        let bytes = serialize(views, None).unwrap();
        let archive = SafeTensors::deserialize(&bytes).unwrap();
        let loaded = layer(&archive, 9, |parts| Ok(rows(parts).into_owned())).unwrap();
        let (q, kv) = loaded.qkv.split_at(payloads[2].len());
        let (k, v) = kv.split_at(payloads[0].len());
        let (gate, up) = loaded.gate_up.split_at(payloads[4].len());
        assert!(q == payloads[2] && k == payloads[0] && v == payloads[1]);
        assert!(gate == payloads[4] && up == payloads[3]);
        assert!(loaded.q_norm == payloads[7] && loaded.k_norm == payloads[8]);
        assert!(loaded.input_norm == payloads[9] && loaded.post_norm == payloads[10]);
        assert!(loaded.down == payloads[5] && loaded.o == payloads[6]);
        assert!(layer(&archive, 0, |_| Ok(())).is_err());
    }
}
