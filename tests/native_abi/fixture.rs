// Compiled only into the native-gpu test binary. The CPU driver uses opaque
// device addresses and backs only buffers involved in host transfers.
impl Weights {
    fn fixture(device: &Device) -> Result<Self, String> {
        let bf16 = |elements: usize| device.alloc(2 * elements);
        let mut layers = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            layers.push(Layer {
                input_norm: bf16(HIDDEN)?,
                qkv: bf16((Q + 2 * KV) * HIDDEN)?,
                q_norm: bf16(HEAD_DIM)?,
                k_norm: bf16(HEAD_DIM)?,
                o: bf16(HIDDEN * Q)?,
                post_norm: bf16(HIDDEN)?,
                gate_up: bf16(2 * MLP * HIDDEN)?,
                down: bf16(HIDDEN * MLP)?,
            });
        }
        Ok(Self {
            embed: bf16(VOCAB as usize * HIDDEN)?,
            layers,
            norm: bf16(HIDDEN)?,
            context: CONTEXT,
        })
    }
}

#[test]
#[ignore = "requires the private CPU driver from tests/native_abi/check.py"]
fn native_abi_worker() -> Result<(), String> {
    assert_eq!(std::env::var("SGL_NATIVE_ABI").as_deref(), Ok("spec"));
    let args = ["--backend", "native", "--model", "native-abi", "--mode", "spec"];
    crate::run(args.into_iter().map(String::from))
}

// Format 2 encodes each granted range plane first, then slot. Each slot
// carries its plane index for the driver and a distinct byte for the reader.
fn tagged(slots: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(slots.len() * 56 * 2048);
    for plane in 0..56 {
        for &slot in slots {
            bytes.push(plane);
            bytes.resize(bytes.len() + 2047, slot);
        }
    }
    bytes
}

#[test]
#[ignore = "requires the private CPU driver from tests/native_abi/check.py"]
fn native_abi_storage() -> Result<(), String> {
    assert_eq!(std::env::var("SGL_NATIVE_ABI").as_deref(), Ok("tier"));
    let layout = sgl_device::Layout {
        pages: 3,
        width: 16,
        limit: 1,
    };
    let worker = super::start("native-abi", sgl_device::Mode::Tier, layout)?;
    assert_eq!(worker.peer_format(), 2);
    assert_eq!(worker.peer_size(), 56 * 16 * 2048);
    let last = sgl_device::CPU_PAGES - 1;
    assert!(worker.peer_export(last).is_err());
    let original = tagged(b"ABCDEFGHIJKLMNOP");
    worker.write_kv(&[(32, 16)], &original)?;
    worker.tier(false, &[(2, last)])?;
    let snapshot = worker.peer_export(last)?;
    assert!(snapshot == original);

    let mut incoming = tagged(b"abcdefghijklmnop");
    worker.peer_import(0, &incoming)?;
    incoming.fill(0);
    worker.tier(true, &[(1, 0), (0, last)])?;

    // Read wider ranges across a page boundary so the neighbors on both
    // sides must survive. The wire order differs from physical slot order.
    worker.write_kv(&[(30, 2), (2, 3)], &[tagged(b"xy"), tagged(b"123")].concat())?;
    let partial = worker.read_kv(&[(29, 4), (1, 5)])?;
    assert!(partial == [tagged(b"nxyA"), tagged(b"B123F")].concat());
    worker.tier(false, &[(1, last)])?;
    assert!(worker.peer_export(last)? == tagged(b"abcdefghijklmnxy"));
    assert!(worker.peer_export(0)? == tagged(b"abcdefghijklmnop"));
    assert!(snapshot == original);
    Ok(())
}
