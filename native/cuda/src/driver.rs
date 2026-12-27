//! 64-bit CUDA Driver API. The library stays loaded for the process lifetime.

use super::{Error, Result};
use std::ffi::{c_char, c_int, c_void};
use std::sync::OnceLock;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(name: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

pub type Handle = *mut c_void;

macro_rules! bindings {
    ($($field:ident: $symbol:ident($($arg:ty),*)),* $(,)?) => {
        pub struct Driver {
            $(pub $field: unsafe extern "C" fn($($arg),*) -> c_int,)*
        }

        impl Driver {
            fn load() -> Result<Self> {
                const RTLD_NOW: c_int = 2;
                let library = unsafe { dlopen(c"libcuda.so.1".as_ptr(), RTLD_NOW) };
                if library.is_null() {
                    return Err(Error::Unavailable("libcuda.so.1"));
                }
                Ok(Self {
                    $($field: {
                        let name = concat!(stringify!($symbol), "\0");
                        let p = unsafe { dlsym(library, name.as_ptr().cast()) };
                        if p.is_null() {
                            return Err(Error::Unavailable(stringify!($symbol)));
                        }
                        // POSIX dlsym permits the cast to this symbol's exact ABI.
                        unsafe { std::mem::transmute::<Handle, unsafe extern "C" fn($($arg),*) -> c_int>(p) }
                    },)*
                })
            }
        }
    };
}

bindings! {
    init: cuInit(u32),
    device: cuDeviceGet(*mut i32, i32),
    retain: cuDevicePrimaryCtxRetain(*mut Handle, i32),
    release: cuDevicePrimaryCtxRelease_v2(i32),
    push: cuCtxPushCurrent_v2(Handle),
    pop: cuCtxPopCurrent_v2(*mut Handle),
    stream_create: cuStreamCreate(*mut Handle, u32),
    stream_destroy: cuStreamDestroy_v2(Handle),
    stream_context: cuStreamGetCtx(Handle, *mut Handle),
    capture: cuStreamIsCapturing(Handle, *mut i32),
    drain: cuStreamSynchronize(Handle),
    event_create: cuEventCreate(*mut Handle, u32),
    event_record: cuEventRecord(Handle, Handle),
    event_wait: cuEventSynchronize(Handle),
    event_destroy: cuEventDestroy_v2(Handle),
    alloc: cuMemHostAlloc(*mut Handle, usize, u32),
    free: cuMemFreeHost(Handle),
    spill: cuMemcpyDtoHAsync_v2(Handle, u64, usize, Handle),
    restore: cuMemcpyHtoDAsync_v2(u64, *const c_void, usize, Handle),
    clear: cuMemsetD8Async(u64, u8, usize, Handle),
}

pub fn load() -> Result<&'static Driver> {
    static DRIVER: OnceLock<Result<Driver>> = OnceLock::new();
    DRIVER.get_or_init(Driver::load).as_ref().map_err(|e| *e)
}

pub fn check(name: &'static str, code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    Err(Error::Cuda(name, code))
}

pub fn require<T>(result: Result<T>) -> T {
    result.unwrap_or_else(|error| {
        // Unwinding may drop the model and recycle buffers still in use.
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!("sgl-cuda fatal: {error}\n"),
        );
        std::process::abort()
    })
}
