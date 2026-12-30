//! Synchronous C ABI. Open, step, read errors and close on one owner thread.
//! Calls must not reenter the bridge. A failure returns -1 and discards the
//! session. Discard its KV file on failed commit, including partial file I/O.

use crate::forward;
use crate::session::{Kind, Session};
use serde_json::Value;
use sgl_device::{Layout, Mode};
use std::{
    cell::RefCell,
    ffi::{CString, c_char},
    panic::{AssertUnwindSafe, catch_unwind},
};

thread_local! {
    static ACTIVE: RefCell<Option<Session>> = const { RefCell::new(None) };
    static ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn invoke(operation: impl FnOnce(&mut Option<Session>) -> Result<i32, String>) -> i32 {
    let result: Result<i32, String> = catch_unwind(AssertUnwindSafe(|| {
        ACTIVE
            .try_with(|state| {
                let mut slot = state.try_borrow_mut().map_err(|_| "reentrant model call")?;
                // Keep ownership local through parsing and execution. On any error
                // or panic the old session drops without being published again.
                let mut active = slot.take();
                let value = operation(&mut active)?;
                *slot = active;
                Ok(value)
            })
            .unwrap_or_else(|_| Err("model thread unavailable".into()))
    }))
    .unwrap_or_else(|_| Err("native model panicked".into()));
    let (status, error) = match result {
        Ok(value) => (value, None),
        Err(message) => (
            -1,
            Some(CString::new(message.replace('\0', "\\0")).unwrap_or_default()),
        ),
    };
    let _ = ERROR.try_with(|slot| slot.replace(error));
    status
}

// Scan only through the terminator. A short C string need not be backed by
// an allocation as large as the maximum allowed message.
unsafe fn json<T>(
    input: *const c_char,
    bound: usize,
    parse: impl FnOnce(&[u8]) -> serde_json::Result<T>,
) -> Result<T, String> {
    if input.is_null() {
        return Err("null model input".into());
    }
    for len in 0..bound {
        // SAFETY: the caller supplies a readable, immutable C string.
        if unsafe { *input.add(len) } == 0 {
            let bytes = unsafe { std::slice::from_raw_parts(input.cast::<u8>(), len) };
            return parse(bytes).map_err(|e| format!("invalid model JSON: {e}"));
        }
    }
    Err("model input exceeds byte limit".into())
}

fn path<'a>(value: &'a Value, field: &str) -> Result<&'a str, String> {
    value[field]
        .as_str()
        .filter(|s| !s.is_empty() && !s.contains('\0'))
        .ok_or_else(|| format!("invalid Qwen {field}"))
}

/// Open one session and return 0. The JSON config is either
/// `{"model":"qwen","path":"snapshot","file":"kv"}` or
/// `{"model":"nemotron","weights":{...}}` keyed by tensor name.
///
/// # Safety
/// Supply an immutable NUL-terminated UTF-8 string (at most 8 MiB including
/// NUL). The caller owns the private Qwen KV file and its prefix mapping.
/// Each Nemotron weight `[address, dtype, dimensions]` (dtype `bf16` or `f32`)
/// must describe a contiguous, initialized, 16-byte-aligned tensor in device
/// zero's primary CUDA context. Synchronize all producers first. Keep these
/// allocations alive and immutable until close on this thread
/// or until a failed call returns and has dropped the session.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sgl_open(config: *const c_char) -> i32 {
    invoke(|active| {
        if active.is_some() {
            return Err("model session already open".into());
        }
        // SAFETY: the input string is borrowed only during this call.
        let value: Value = unsafe { json(config, 8 << 20, |bytes| serde_json::from_slice(bytes)) }?;
        let fields = value
            .as_object()
            .ok_or("expected model configuration")?
            .len();
        let session = match value["model"].as_str() {
            Some("qwen") if fields == 3 => {
                let directory = path(&value, "path")?;
                let file = path(&value, "file")?;
                let layout = Layout {
                    pages: 80,
                    width: 16,
                    limit: 1,
                };
                let start = forward::start;
                #[cfg(test)]
                let start = if tests::MOCK.get() {
                    tests::mock::start
                } else {
                    start
                };
                let backend = start(directory, Mode::Compute, layout)?;
                Session::new(Kind::Qwen, backend, Some(file))?
            }
            Some("nemotron") if fields == 2 => {
                let weights = &value["weights"];
                if weights.as_object().is_none_or(|map| map.is_empty()) {
                    return Err("missing Nemotron weight descriptors".into());
                }
                let start = forward::nemo::start;
                #[cfg(test)]
                let start = if tests::MOCK.get() {
                    tests::mock::nemo::start
                } else {
                    start
                };
                // SAFETY: the caller guarantees the lifetime, device and
                // contents of the borrowed tensors. The loader checks shapes.
                let backend = unsafe { start(weights) }?;
                Session::new(Kind::Nemotron, backend, None)?
            }
            _ => return Err("invalid model configuration".into()),
        };
        *active = Some(session);
        Ok(0)
    })
}

/// Run `[start, [physical pages], [input token IDs]]` and return a greedy ID.
///
/// # Safety
/// Supply an immutable NUL-terminated UTF-8 JSON string (at most 16 KiB
/// including NUL). The first Qwen row may reference initialized host slots
/// belonging to this file and model. Preserve the sgl_open weight lease.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sgl_step(row: *const c_char) -> i32 {
    invoke(|active| {
        let session = active.as_mut().ok_or("no open model session")?;
        // SAFETY: the row is borrowed only while decoding its owned arrays.
        let (start, pages, tokens) =
            unsafe { json(row, 16 << 10, |bytes| serde_json::from_slice(bytes)) }?;
        Ok(session.step(start, pages, tokens)? as i32)
    })
}

/// Commit with 1 or abort with 0. Aborting an already closed session is safe.
#[unsafe(no_mangle)]
pub extern "C" fn sgl_close(commit: i32) -> i32 {
    invoke(|active| {
        let session = active.take();
        match commit {
            0 => {}
            1 => session.ok_or("no open model session")?.finish()?,
            _ => return Err("expected commit flag 0 or 1".into()),
        }
        Ok(0)
    })
}

/// Borrow the last error (empty on success). Do not modify or free it.
/// The pointer expires on the next open, step, close or owner thread exit.
#[unsafe(no_mangle)]
pub extern "C" fn sgl_error() -> *const c_char {
    ERROR
        .try_with(|slot| slot.borrow().as_ref().map_or(c"".as_ptr(), |s| s.as_ptr()))
        .unwrap_or(c"model thread unavailable".as_ptr())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::ffi::CStr;

    thread_local! {
        pub(super) static MOCK: Cell<bool> = const { Cell::new(false) };
    }

    // Only the loader is replaced. Even malformed inputs exercise the C ABI,
    // thread-local lifetime, config parser and the production Session.
    pub(super) mod mock {
        use super::*;
        use sgl_device::{Backend, Row};

        pub(crate) fn start(
            path: &str,
            mode: Mode,
            layout: Layout,
        ) -> Result<Box<dyn Backend>, String> {
            assert_eq!(path, "snapshot");
            assert_eq!(mode, Mode::Compute);
            assert_eq!((layout.pages, layout.width, layout.limit), (80, 16, 1));
            Ok(Box::new(Fake))
        }

        pub(crate) mod nemo {
            use super::*;

            pub(crate) unsafe fn start(weights: &Value) -> Result<Box<dyn Backend>, String> {
                if weights["norm"] != serde_json::json!([4096, "bf16", [64]]) {
                    return Err("bad\0weight".into());
                }
                Ok(Box::new(Fake))
            }
        }

        struct Fake;
        impl Backend for Fake {
            fn forward(&self, _: usize, rows: &[Row], _: &[usize]) -> Result<Vec<u32>, String> {
                let token = *rows[0].tokens.last().unwrap();
                assert_ne!(token, 999, "simulated backend panic");
                Ok(vec![token + 1])
            }
            fn peer_format(&self) -> u64 {
                2
            }
            fn peer_size(&self) -> usize {
                16 * 56 * 2048
            }
            fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
                assert_eq!(ranges, [(48, 2)]);
                Ok(vec![23; 2 * 56 * 2048])
            }
            fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<(), String> {
                assert_eq!(ranges, [(48, 2)]);
                assert_eq!(bytes.len(), 2 * 56 * 2048);
                assert!(bytes.iter().all(|&b| b == 23));
                Ok(())
            }
            fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<(), String> {
                unreachable!()
            }
            fn tier(&self, _: bool, _: &[(usize, usize)]) -> Result<(), String> {
                unreachable!()
            }
            fn clear(&self, _: &[(usize, usize)]) -> Result<(), String> {
                unreachable!()
            }
            fn eos(&self, _: u32) -> bool {
                unreachable!()
            }
        }
    }

    const COLD: &str = r#"{"model":"nemotron","weights":{"norm":[4096,"bf16",[64]]}}"#;

    fn open(config: &str) -> i32 {
        let config = CString::new(config).unwrap();
        MOCK.set(true);
        // SAFETY: the mock accepts descriptors as data, never pointers.
        let code = unsafe { sgl_open(config.as_ptr()) };
        MOCK.set(false);
        code
    }

    fn step(row: &str) -> i32 {
        let row = CString::new(row).unwrap();
        unsafe { sgl_step(row.as_ptr()) }
    }

    fn error() -> String {
        unsafe { CStr::from_ptr(sgl_error()) }
            .to_str()
            .unwrap()
            .into()
    }

    #[test]
    fn qwen_abort_commit_and_restore_through_the_c_abi() {
        let dir = std::env::temp_dir().join(format!("sgl-bridge-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let file = dir.join("kv");
        let config =
            serde_json::json!({"model":"qwen", "path":"snapshot", "file":file}).to_string();
        for commit in [0, 1] {
            assert_eq!(open(&config), 0);
            assert_eq!(step("[0,[3],[12,13]]"), 14);
            assert_eq!(sgl_close(commit), 0);
            assert_eq!(file.exists(), commit == 1);
        }
        assert_eq!(open(&config), 0);
        assert_eq!(step("[2,[3],[21]]"), 22);
        assert_eq!(sgl_close(0), 0);
        std::fs::remove_file(file).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn thread_local_errors_do_not_touch_another_owners_cold_session() {
        assert_eq!(open(COLD), 0);
        assert_eq!(step("[0,[2],[1,3]]"), 4);
        std::thread::spawn(|| {
            assert_eq!(step("[2,[2],[4]]"), -1);
            assert!(error().contains("no open"));
            assert_eq!(open(COLD), 0);
            assert!(error().is_empty());
            assert_eq!(sgl_close(0), 0);
        })
        .join()
        .unwrap();
        assert!(error().is_empty());
        assert_eq!(step("[2,[2],[4]]"), 5);
        assert_eq!(sgl_close(1), 0);
        assert_eq!(sgl_close(1), -1);
    }

    #[test]
    fn errors_and_panics_abort_before_the_next_call() {
        for row in [
            "[0,[1],[-3]]",
            "[0,[1],[131072]]",
            "[0,[1],[999]]",
            "[0,[1],[7],8]",
        ] {
            assert_eq!(open(COLD), 0);
            assert_eq!(step(row), -1);
            assert!(!error().is_empty());
            assert_eq!(step("[0,[1],[1]]"), -1);
            assert!(error().contains("no open"));
            assert_eq!(sgl_close(0), 0);
        }
        assert_eq!(open(COLD), 0);
        assert_eq!(open(COLD), -1);
        assert_eq!(sgl_close(1), -1);
        assert_eq!(open(COLD), 0);
        assert_eq!(sgl_close(2), -1);
        assert_eq!(sgl_close(1), -1);
    }

    #[test]
    fn rejects_bad_configs_null_pointers_and_oversized_rows() {
        assert_eq!(unsafe { sgl_open(std::ptr::null()) }, -1);
        for config in [
            r#"{"model":"qwen","file":"","path":"snapshot"}"#,
            r#"{"model":"qwen","file":"host","path":"snap\u0000shot"}"#,
            r#"{"model":"nemotron","weights":{}}"#,
            r#"{"model":"nemotron","weights":{"norm":[]},"file":"kv"}"#,
        ] {
            assert_eq!(open(config), -1);
        }
        assert_eq!(open(r#"{"model":"nemotron","weights":{"norm":[]}}"#), -1);
        assert_eq!(error(), "bad\\0weight");
        assert_eq!(open(COLD), 0);
        assert_eq!(unsafe { sgl_step(std::ptr::null()) }, -1);
        assert_eq!(open(COLD), 0);
        assert_eq!(step(&format!("{}[0,[0],[7]]", " ".repeat(16 << 10))), -1);
        assert!(error().contains("byte limit"));
        assert_eq!(sgl_close(1), -1);
    }
}
