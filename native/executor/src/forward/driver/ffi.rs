//! Linux CUDA 12/13 C ABIs. Libraries remain loaded for the worker's lifetime.

use super::Result;
use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::OnceLock;

pub(super) type Handle = *mut c_void;
type Input = *const c_void;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(name: *const c_char, mode: i32) -> Handle;
    fn dlsym(handle: Handle, name: *const c_char) -> Handle;
}

fn library(name: &CStr) -> Option<Handle> {
    const RTLD_NOW: i32 = 2;
    let lib = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
    (!lib.is_null()).then_some(lib)
}

macro_rules! bindings {
    ($($lib:ident { $($field:ident: $symbol:ident($($arg:ty),*)),* $(,)? })+) => {
        pub(super) struct Api {
            $($(pub $field: unsafe extern "C" fn($($arg),*) -> i32,)*)+
        }

        fn resolve($($lib: Handle),+) -> Result<Api> {
            Ok(Api {
                $($($field: {
                    let name = concat!(stringify!($symbol), "\0");
                    let ptr = unsafe { dlsym($lib, name.as_ptr().cast()) };
                    if ptr.is_null() {
                        return Err(concat!("missing CUDA symbol ", stringify!($symbol)).into());
                    }
                    // POSIX dlsym with the corresponding NVIDIA header signature.
                    unsafe { std::mem::transmute::<Handle, unsafe extern "C" fn($($arg),*) -> i32>(ptr) }
                },)*)+
            })
        }
    };
}

bindings! {
    cuda {
        device: cuDeviceGet(*mut i32, i32),
        attr: cuDeviceGetAttribute(*mut i32, i32, i32),
        stream: cuStreamCreate(*mut Handle, u32),
        sync: cuStreamSynchronize(Handle),
        destroy_stream: cuStreamDestroy_v2(Handle),
        alloc: cuMemAlloc_v2(*mut u64, usize),
        free: cuMemFree_v2(u64),
        alloc_host: cuMemHostAlloc(*mut Handle, usize, u32),
        free_host: cuMemFreeHost(Handle),
        upload: cuMemcpyHtoDAsync_v2(u64, Input, usize, Handle),
        download: cuMemcpyDtoHAsync_v2(Handle, u64, usize, Handle),
        module: cuModuleLoadData(*mut Handle, Input),
        unload: cuModuleUnload(Handle),
        function: cuModuleGetFunction(*mut Handle, Handle, *const c_char),
        launch: cuLaunchKernel(Handle, u32, u32, u32, u32, u32, u32, u32, Handle, *mut Handle, *mut Handle),
        begin: cuStreamBeginCapture_v2(Handle, i32),
        end: cuStreamEndCapture(Handle, *mut Handle),
        instantiate: cuGraphInstantiateWithFlags(*mut Handle, Handle, u64),
        replay: cuGraphLaunch(Handle, Handle),
        destroy_graph: cuGraphDestroy(Handle),
        destroy_exec: cuGraphExecDestroy(Handle),
    }
    blas {
        create_blas: cublasCreate_v2(*mut Handle),
        destroy_blas: cublasDestroy_v2(Handle),
        set_stream: cublasSetStream_v2(Handle, Handle),
        set_math: cublasSetMathMode(Handle, i32),
        gemm: cublasGemmEx(Handle, i32, i32, i32, i32, i32, Input, Input, i32, i32, Input, i32, i32, Input, Handle, i32, i32, i32, i32),
    }
    rtc {
        program: nvrtcCreateProgram(*mut Handle, *const c_char, *const c_char, i32, *const *const c_char, *const *const c_char),
        compile: nvrtcCompileProgram(Handle, i32, *const *const c_char),
        log_size: nvrtcGetProgramLogSize(Handle, *mut usize),
        log: nvrtcGetProgramLog(Handle, *mut c_char),
        ptx_size: nvrtcGetPTXSize(Handle, *mut usize),
        ptx: nvrtcGetPTX(Handle, *mut c_char),
        destroy_program: nvrtcDestroyProgram(*mut Handle),
    }
}

pub(super) fn api() -> Result<&'static Api> {
    static API: OnceLock<Result<Api>> = OnceLock::new();
    API.get_or_init(|| {
        let cuda = library(c"libcuda.so.1").ok_or("missing libcuda.so.1")?;
        for (blas, rtc) in [
            (c"libcublas.so.12", c"libnvrtc.so.12"),
            (c"libcublas.so.13", c"libnvrtc.so.13"),
        ] {
            if let (Some(blas), Some(rtc)) = (library(blas), library(rtc)) {
                return resolve(cuda, blas, rtc);
            }
        }
        Err("missing matching libcublas and libnvrtc (CUDA 12 or 13)".into())
    })
    .as_ref()
    .map_err(Clone::clone)
}

pub(super) fn check(name: &str, rc: i32) -> Result<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("{name} failed with status {rc}"))
    }
}

struct Program<'a>(&'a Api, Handle);

impl Drop for Program<'_> {
    fn drop(&mut self) {
        unsafe { (self.0.destroy_program)(&mut self.1) };
    }
}

impl Api {
    pub fn compile(&self, ordinal: i32, source: &str) -> Result<Vec<u8>> {
        let mut device = 0;
        let (mut major, mut minor) = (0, 0);
        unsafe {
            check("cuDeviceGet", (self.device)(&mut device, ordinal))?;
            // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
            check("cuDeviceGetAttribute", (self.attr)(&mut major, 75, device))?;
            check("cuDeviceGetAttribute", (self.attr)(&mut minor, 76, device))?;
        }
        if major < 8 {
            return Err(format!("BF16 requires SM80+, found SM{major}{minor}"));
        }
        let arch =
            std::ffi::CString::new(format!("--gpu-architecture=compute_{major}{minor}")).unwrap();
        let options = [arch.as_ptr(), c"--std=c++17".as_ptr()];
        let source = std::ffi::CString::new(source).map_err(|_| "NUL in CUDA source")?;
        let mut program = null_mut();
        unsafe {
            check(
                "nvrtcCreateProgram",
                (self.program)(
                    &mut program,
                    source.as_ptr(),
                    c"forward.cu".as_ptr(),
                    0,
                    null(),
                    null(),
                ),
            )?;
            let program = Program(self, program);
            let mut len = 0;
            let rc = (self.compile)(program.1, options.len() as i32, options.as_ptr());
            if rc != 0 {
                check(
                    "nvrtcGetProgramLogSize",
                    (self.log_size)(program.1, &mut len),
                )?;
                let mut log = vec![0_u8; len.max(1)];
                check(
                    "nvrtcGetProgramLog",
                    (self.log)(program.1, log.as_mut_ptr().cast()),
                )?;
                let detail = String::from_utf8_lossy(&log[..len.min(4096)]);
                return Err(format!(
                    "nvrtcCompileProgram failed ({rc}) {}",
                    detail.trim_end_matches('\0')
                ));
            }
            check("nvrtcGetPTXSize", (self.ptx_size)(program.1, &mut len))?;
            if len == 0 {
                return Err("NVRTC produced empty PTX".into());
            }
            let mut ptx = vec![0_u8; len];
            check(
                "nvrtcGetPTX",
                (self.ptx)(program.1, ptx.as_mut_ptr().cast()),
            )?;
            Ok(ptx)
        }
    }
}
