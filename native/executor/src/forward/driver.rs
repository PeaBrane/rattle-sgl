//! Single-owner BF16 inference. The model serializes calls. Each allocation
//! retains the stream, module, cuBLAS handle and primary context.

#[path = "driver/ffi.rs"]
mod ffi;

use ffi::{Api, Handle, check};
use sgl_cuda::{Cuda, Event};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::CString;
use std::ptr::{copy_nonoverlapping, from_ref, null_mut};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

type Result<T> = std::result::Result<T, String>;

struct Runtime {
    api: &'static Api,
    context: Cuda,
    stream: Handle,
    module: Handle,
    blas: Handle,
}

// SAFETY: The owning Device is !Sync. Only it can submit work or touch cuBLAS.
// Independent destructors fence the stream and release their own handles.
// Each thread binds the retained context before accessing these handles.
unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

pub struct Device {
    rt: Arc<Runtime>,
    ordinal: usize,
    functions: RefCell<HashMap<String, usize>>,
    capturing: Cell<bool>,
}

pub struct Buffer {
    owned: bool,
    rt: Arc<Runtime>,
    addr: u64,
    len: usize,
}

pub struct Graph {
    rt: Arc<Runtime>,
    exec: usize,
}

// The device link admits one reply at the fence and one batch in submission.
// Each slot has its own input and prediction ranges in one pinned allocation.
const SLOTS: usize = 2;

struct Pinned {
    rt: Arc<Runtime>,
    host: usize,
    layout: HostLayout,
    busy: [AtomicBool; SLOTS],
}

pub struct Staging(Arc<Pinned>);

struct HostLayout {
    input: usize,
    stride: usize,
}

impl HostLayout {
    fn new(input: usize, rows: usize) -> Result<Self> {
        if input == 0 || !input.is_multiple_of(4) || rows == 0 {
            return Err("invalid staging dimensions".into());
        }
        let stride = rows
            .checked_mul(4)
            .and_then(|n| n.checked_add(input))
            .filter(|&n| n <= isize::MAX as usize / SLOTS)
            .ok_or("staging allocation overflow")?;
        Ok(Self { input, stride })
    }

    fn validate(&self, bytes: usize, rows: usize) -> Result<()> {
        if bytes == 0
            || !bytes.is_multiple_of(4)
            || bytes > self.input
            || rows == 0
            || rows > (self.stride - self.input) / 4
        {
            return Err("batch exceeds native staging bounds".into());
        }
        Ok(())
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        self.rt.context.with_current(|| {
            require("cuMemFreeHost", unsafe {
                (self.rt.api.free_host)(self.host as Handle)
            });
        });
    }
}

enum Fence {
    Submitting,
    Recorded(Event),
    Complete,
}

#[must_use = "dropping predictions fences the batch and discards the result"]
pub struct Predictions {
    pinned: Arc<Pinned>,
    slot: usize,
    rows: usize,
    fence: Fence,
}

impl Predictions {
    fn metadata(&self) -> *mut u8 {
        (self.pinned.host + self.slot * self.pinned.layout.stride) as *mut u8
    }

    fn output(&self) -> *mut u32 {
        self.metadata()
            .wrapping_add(self.pinned.layout.input)
            .cast()
    }

    fn finish(&mut self) {
        match std::mem::replace(&mut self.fence, Fence::Complete) {
            Fence::Submitting => {
                // Covers partial enqueue, callback unwind, and failure to
                // validate or record the event. Never recycle on ambiguity.
                let rt = &self.pinned.rt;
                rt.context.with_current(|| rt.drain());
            }
            Fence::Recorded(event) => event.wait(),
            Fence::Complete => {}
        }
    }

    pub fn wait(mut self) -> Vec<u32> {
        self.finish();
        // The event follows DtoH. The slot stays exclusive through the copy.
        unsafe { std::slice::from_raw_parts(self.output(), self.rows) }.to_vec()
    }
}

impl Drop for Predictions {
    fn drop(&mut self) {
        self.finish();
        self.pinned.busy[self.slot].store(false, Ordering::Release);
    }
}

pub enum Arg {
    Ptr(u64),
    I32(i32),
    F32(f32),
}

impl Arg {
    fn param(&self) -> Handle {
        match self {
            Self::Ptr(p) => from_ref(p).cast_mut().cast(),
            Self::I32(i) => from_ref(i).cast_mut().cast(),
            Self::F32(f) => from_ref(f).cast_mut().cast(),
        }
    }
}

fn require(name: &str, rc: i32) {
    if rc != 0 {
        // A failed drain must never return a borrowed host slice to its caller.
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!("fatal native CUDA error in {name} ({rc})\n"),
        );
        std::process::abort();
    }
}

impl Runtime {
    fn drain(&self) {
        require("cuStreamSynchronize", unsafe {
            (self.api.sync)(self.stream)
        });
    }
}

impl Drop for Runtime {
    fn drop(&mut self) {
        self.context.with_current(|| unsafe {
            if !self.stream.is_null() {
                self.drain();
            }
            if !self.blas.is_null() {
                require("cublasDestroy", (self.api.destroy_blas)(self.blas));
            }
            if !self.module.is_null() {
                require("cuModuleUnload", (self.api.unload)(self.module));
            }
            if !self.stream.is_null() {
                require("cuStreamDestroy", (self.api.destroy_stream)(self.stream));
            }
        });
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        self.rt.context.with_current(|| {
            self.rt.drain();
            require("cuMemFree", unsafe { (self.rt.api.free)(self.addr) });
        });
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        self.rt.context.with_current(|| {
            self.rt.drain();
            require("cuGraphExecDestroy", unsafe {
                (self.rt.api.destroy_exec)(self.exec as Handle)
            });
        });
    }
}

fn range(addr: u64, len: usize, offset: usize, bytes: usize) -> Result<u64> {
    if bytes == 0 || offset > len || bytes > len - offset || addr == 0 {
        return Err("invalid device byte range".into());
    }
    addr.checked_add((offset + bytes) as u64)
        .ok_or("device address overflow")?;
    Ok(addr + offset as u64)
}

impl Buffer {
    pub fn addr(&self) -> u64 {
        self.addr
    }
    pub fn at(&self, offset: usize) -> Result<u64> {
        range(self.addr, self.len, offset, 1)
    }
}

impl Device {
    pub fn new(ordinal: usize, source: &str) -> Result<Self> {
        let index = i32::try_from(ordinal).map_err(|_| "invalid GPU ordinal")?;
        let (api, compiler) = ffi::api()?;
        let mut rt = Runtime {
            api,
            context: Cuda::new(ordinal).map_err(|e| e.to_string())?,
            stream: null_mut(),
            module: null_mut(),
            blas: null_mut(),
        };
        rt.context.with_current(|| -> Result<()> {
            let ptx = compiler.compile(api.capability(index)?, source)?;
            const CU_STREAM_NON_BLOCKING: u32 = 1;
            // Preserve FP32 accumulation across split-K reductions too.
            const CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION: i32 = 16;
            unsafe {
                check(
                    "cuStreamCreate",
                    (api.stream)(&mut rt.stream, CU_STREAM_NON_BLOCKING),
                )?;
                check(
                    "cuModuleLoadData",
                    (api.module)(&mut rt.module, ptx.as_ptr().cast()),
                )?;
                check("cublasCreate", (api.create_blas)(&mut rt.blas))?;
                check("cublasSetStream", (api.set_stream)(rt.blas, rt.stream))?;
                check(
                    "cublasSetMathMode",
                    (api.set_math)(rt.blas, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION),
                )
            }
        })?;
        Ok(Self {
            rt: Arc::new(rt),
            ordinal,
            functions: RefCell::default(),
            capturing: Cell::new(false),
        })
    }

    pub(super) fn ordinal(&self) -> usize {
        self.ordinal
    }

    pub(super) fn context(&self) -> Cuda {
        self.rt.context.clone()
    }

    pub(super) fn stream(&self) -> u64 {
        self.rt.stream as u64
    }

    fn outside_capture(&self) -> Result<()> {
        if self.capturing.get() {
            return Err("operation unavailable during graph capture".into());
        }
        Ok(())
    }

    fn span(&self, buffer: &Buffer, bytes: usize) -> Result<u64> {
        if !Arc::ptr_eq(&self.rt, &buffer.rt) {
            return Err("buffer belongs to another worker".into());
        }
        range(buffer.addr, buffer.len, 0, bytes)
    }

    // The capture guard already has the context bound. Synchronizing the
    // stream midway through recording would invalidate the capture.
    fn submit(&self, operation: impl FnOnce(&Runtime) -> Result<()>) -> Result<()> {
        if self.capturing.get() {
            return operation(&self.rt);
        }
        self.rt.context.with_current(|| {
            let result = operation(&self.rt);
            if result.is_err() {
                self.rt.drain();
            }
            result
        })
    }

    /// # Safety
    /// Caller owns this immutable CUDA region in the same primary context
    /// until every submission using the buffer has drained.
    pub unsafe fn borrow(&self, addr: u64, bytes: usize) -> Result<Buffer> {
        if addr == 0 || bytes == 0 || addr.checked_add(bytes as u64).is_none() {
            return Err("invalid borrowed CUDA region".into());
        }
        Ok(Buffer {
            rt: self.rt.clone(),
            addr,
            len: bytes,
            owned: false,
        })
    }

    pub fn alloc(&self, bytes: usize) -> Result<Buffer> {
        self.outside_capture()?;
        let mut addr = 0;
        self.submit(|r| {
            if bytes == 0 || bytes > isize::MAX as usize {
                return Err("invalid GPU allocation size".into());
            }
            check("cuMemAlloc", unsafe { (r.api.alloc)(&mut addr, bytes) })
        })?;
        Ok(Buffer {
            owned: true,
            rt: self.rt.clone(),
            addr,
            len: bytes,
        })
    }

    pub fn upload(&self, buffer: &Buffer, data: &[u8]) -> Result<()> {
        self.outside_capture()?;
        self.submit(|r| {
            let dst = self.span(buffer, data.len())?;
            let rc = unsafe { (r.api.upload)(dst, data.as_ptr().cast(), data.len(), r.stream) };
            r.drain();
            check("cuMemcpyHtoDAsync", rc)
        })
    }

    pub fn download(&self, buffer: &Buffer, data: &mut [u8]) -> Result<()> {
        self.outside_capture()?;
        self.submit(|r| {
            let src = self.span(buffer, data.len())?;
            let rc =
                unsafe { (r.api.download)(data.as_mut_ptr().cast(), src, data.len(), r.stream) };
            r.drain();
            check("cuMemcpyDtoHAsync", rc)
        })
    }

    pub fn staging(&self, max_input_bytes: usize, max_rows: usize) -> Result<Staging> {
        self.outside_capture()?;
        let layout = HostLayout::new(max_input_bytes, max_rows)?;
        let mut host = null_mut();
        self.submit(|r| {
            check("cuMemHostAlloc", unsafe {
                (r.api.alloc_host)(&mut host, SLOTS * layout.stride, 0)
            })
        })?;
        let pinned = Pinned {
            rt: self.rt.clone(),
            host: host as usize,
            layout,
            busy: Default::default(),
        };
        if !host.cast::<u32>().is_aligned() || host.is_null() {
            return Err("invalid pinned prediction address".into());
        }
        Ok(Staging(Arc::new(pinned)))
    }

    /// Enqueue metadata, the whole forward pass and prediction readback in
    /// order. The same stream can reuse scratch after this submission.
    pub fn predict<T>(
        &self,
        staging: &Staging,
        input: &Buffer,
        bytes: &[u8],
        output: &Buffer,
        rows: usize,
        run: impl FnOnce() -> Result<T>,
    ) -> Result<(Predictions, T)> {
        self.outside_capture()?;
        let pinned = &staging.0;
        if !Arc::ptr_eq(&self.rt, &pinned.rt) {
            return Err("staging belongs to another worker".into());
        }
        pinned.layout.validate(bytes.len(), rows)?;
        let dst = self.span(input, bytes.len())?;
        let src = self.span(output, rows * 4)?;
        let slot = reserve(&pinned.busy)?;
        let mut pending = Predictions {
            pinned: pinned.clone(),
            slot,
            rows,
            fence: Fence::Submitting,
        };
        let rt = &self.rt;
        rt.context.with_current(|| {
            // A successful reservation owns disjoint, bounded pinned ranges.
            unsafe {
                copy_nonoverlapping(bytes.as_ptr(), pending.metadata(), bytes.len());
                check(
                    "cuMemcpyHtoDAsync",
                    (rt.api.upload)(dst, pending.metadata().cast(), bytes.len(), rt.stream),
                )?;
            }
            let work = run()?;
            // The retained runtime owns this explicit non-capturing stream.
            // The pinned lease survives through the event. Device buffer and
            // graph destructors also drain the stream before releasing memory.
            unsafe {
                check(
                    "cuMemcpyDtoHAsync",
                    (rt.api.download)(pending.output().cast(), src, rows * 4, rt.stream),
                )?;
                let event = rt
                    .context
                    .defer(rt.stream as u64)
                    .map_err(|e| e.to_string())?;
                pending.fence = Fence::Recorded(event);
            }
            Ok((pending, work))
        })
    }

    pub fn sync(&self) -> Result<()> {
        self.outside_capture()?;
        self.rt.context.with_current(|| self.rt.drain());
        Ok(())
    }

    /// Contiguous BF16 Y[rows,output] = X[rows,input] W[output,input]^T.
    pub fn linear(
        &self,
        x: &Buffer,
        w: &Buffer,
        y: &Buffer,
        rows: usize,
        input: usize,
        output: usize,
    ) -> Result<()> {
        self.project((x, 0), w, (y, 0), rows, input, output)
    }

    /// Offsets into input and output are byte offsets.
    pub fn project(
        &self,
        x: (&Buffer, usize),
        w: &Buffer,
        y: (&Buffer, usize),
        rows: usize,
        input: usize,
        output: usize,
    ) -> Result<()> {
        let span = |(buf, offset): (&Buffer, usize), size| {
            self.span(buf, 1)?;
            if offset % 2 != 0 {
                return Err("misaligned BF16 matrix".into());
            }
            range(buf.addr, buf.len, offset, size)
        };
        self.submit(|r| {
            let [m, n, k] = gemm_shape(rows, input, output)?;
            let a = self.span(w, output * input * 2)?;
            let b = span(x, rows * input * 2)?;
            let c = span(y, rows * output * 2)?;
            if c == a || c == b {
                return Err("aliased GEMM output".into());
            }
            const CUBLAS_OP_T: i32 = 1;
            const CUBLAS_OP_N: i32 = 0;
            const CUDA_R_16BF: i32 = 14;
            const CUBLAS_COMPUTE_32F: i32 = 68;
            const CUBLAS_GEMM_DEFAULT: i32 = -1;
            // Column-major views give Y^T = W X^T. Host scalars are
            // consumed during submission, including during graph capture.
            let (alpha, beta) = (1.0f32, 0.0f32);
            check("cublasGemmEx", unsafe {
                (r.api.gemm)(
                    r.blas,
                    CUBLAS_OP_T,
                    CUBLAS_OP_N,
                    m,
                    n,
                    k,
                    from_ref(&alpha).cast(),
                    a as _,
                    CUDA_R_16BF,
                    k,
                    b as _,
                    CUDA_R_16BF,
                    k,
                    from_ref(&beta).cast(),
                    c as _,
                    CUDA_R_16BF,
                    m,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT,
                )
            })
        })
    }

    fn function(&self, name: &str) -> Result<Handle> {
        let mut cache = self.functions.borrow_mut();
        if let Some(&handle) = cache.get(name) {
            return Ok(handle as Handle);
        }
        let symbol = CString::new(name).map_err(|_| "NUL in kernel name")?;
        let mut handle = null_mut();
        check("cuModuleGetFunction", unsafe {
            (self.rt.api.function)(&mut handle, self.rt.module, symbol.as_ptr())
        })?;
        cache.insert(name.to_owned(), handle as usize);
        Ok(handle)
    }

    /// # Safety
    /// Match the kernel's exact argument count and ABI. Every address must
    /// denote a live, aligned, sufficiently sized region on this device with
    /// access granted through stream completion, including every replay.
    pub unsafe fn launch(
        &self,
        name: &str,
        grid: [u32; 3],
        block: [u32; 3],
        args: &[Arg],
    ) -> Result<()> {
        self.submit(|r| {
            validate_launch(grid, block)?;
            let mut params = [null_mut(); 32];
            let dst = params
                .get_mut(..args.len())
                .ok_or("too many kernel parameters")?;
            for (slot, value) in dst.iter_mut().zip(args) {
                *slot = value.param();
            }
            let function = self.function(name)?;
            check(name, unsafe {
                (r.api.launch)(
                    function,
                    grid[0],
                    grid[1],
                    grid[2],
                    block[0],
                    block[1],
                    block[2],
                    0,
                    r.stream,
                    params.as_mut_ptr(),
                    null_mut(),
                )
            })
        })
    }

    /// # Safety
    /// Record only fixed-buffer operations and propagate all errors. Keep
    /// every captured allocation alive and valid for every replay. Never
    /// release buffers or graphs inside the recording closure.
    pub unsafe fn capture(&self, record: impl FnOnce() -> Result<()>) -> Result<Graph> {
        self.outside_capture()?;
        self.rt.context.with_current(|| {
            let r = &self.rt;
            r.drain();
            const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: i32 = 1;
            check("cuStreamBeginCapture", unsafe {
                (r.api.begin)(r.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            })?;
            self.capturing.set(true);
            let mut capture = Capture {
                device: self,
                graph: null_mut(),
            };
            let result = record();
            let ended = capture.end();
            result?;
            ended?;
            let mut exec = null_mut();
            check("cuGraphInstantiateWithFlags", unsafe {
                (r.api.instantiate)(&mut exec, capture.graph, 0)
            })?;
            Ok(Graph {
                rt: r.clone(),
                exec: exec as usize,
            })
        })
    }

    pub fn replay(&self, graph: &Graph) -> Result<()> {
        self.outside_capture()?;
        self.submit(|r| {
            if !Arc::ptr_eq(&graph.rt, &self.rt) {
                return Err("graph belongs to another worker".into());
            }
            check("cuGraphLaunch", unsafe {
                (r.api.replay)(graph.exec as Handle, r.stream)
            })
        })
    }
}

// Always pair begin/end, even on callback error, invalidation or unwind.
struct Capture<'a> {
    device: &'a Device,
    graph: Handle,
}

impl Capture<'_> {
    fn end(&mut self) -> Result<()> {
        let r = &self.device.rt;
        self.device.capturing.set(false);
        check("cuStreamEndCapture", unsafe {
            (r.api.end)(r.stream, &mut self.graph)
        })
    }
}

impl Drop for Capture<'_> {
    fn drop(&mut self) {
        if self.device.capturing.get() {
            let _ = self.end();
        }
        let rt = &self.device.rt;
        if !self.graph.is_null() {
            require("cuGraphDestroy", unsafe {
                (rt.api.destroy_graph)(self.graph)
            });
        }
    }
}

fn reserve(busy: &[AtomicBool; SLOTS]) -> Result<usize> {
    busy.iter()
        .position(|slot| {
            slot.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        })
        .ok_or_else(|| "native prediction slots exhausted".into())
}

fn gemm_shape(rows: usize, input: usize, output: usize) -> Result<[i32; 3]> {
    // Two dimensions and a BF16 element size always fit usize on this 64-bit ABI.
    let dims = [output, rows, input];
    if dims.iter().any(|&d| d == 0 || d > i32::MAX as usize) {
        return Err("invalid BF16 GEMM shape".into());
    }
    Ok(dims.map(|d| d as i32))
}

fn validate_launch(grid: [u32; 3], block: [u32; 3]) -> Result<()> {
    let [x, y, z] = grid;
    if grid.contains(&0) || x > i32::MAX as u32 || y > 65535 || z > 65535 {
        return Err("invalid CUDA grid".into());
    }
    let [x, y, z] = block;
    if block.contains(&0) || x > 1024 || y > 1024 || z > 64 || x * y * z > 1024 {
        return Err("invalid CUDA block".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pinned_metadata_and_predictions_are_bounded_independently() {
        let layout = HostLayout::new(512, 8).unwrap();
        layout.validate(512, 8).unwrap();
        layout.validate(60, 1).unwrap();
        for (bytes, rows) in [
            (0, 1),
            (511, 1),
            (516, 1),
            (128, 9),
            (128, usize::MAX),
            (128, 0),
        ] {
            assert!(layout.validate(bytes, rows).is_err());
        }
        assert!(HostLayout::new(usize::MAX - 3, 1).is_err());
        assert!(HostLayout::new(4, usize::MAX).is_err());
        assert!(HostLayout::new(1 << 62, 8).is_err());
    }

    #[test]
    fn two_submissions_exclude_a_third_until_return() {
        let slots = Default::default();
        let first = reserve(&slots).unwrap();
        let second = reserve(&slots).unwrap();
        assert_ne!(first, second);
        assert!(reserve(&slots).is_err());
        std::thread::scope(|s| {
            s.spawn(|| slots[second].store(false, Ordering::Release));
        });
        assert_eq!(reserve(&slots).unwrap(), second);
        assert!(reserve(&slots).is_err());
    }

    #[test]
    fn large_kv_and_partial_metadata_transfers() {
        let base = 0x1000_0000_0000;
        let len = 8usize << 30;
        assert_eq!(
            range(base, len, len - 256, 256).unwrap(),
            base + (8 << 30) - 256
        );
        assert_eq!(range(base, 4096, 0, 104).unwrap(), base);
        for (offset, bytes) in [
            (0, 0),
            (len, 1),
            (len - 1, 2),
            (usize::MAX, 4),
            (4, usize::MAX),
        ] {
            assert!(range(base, len, offset, bytes).is_err());
        }
        assert!(range(u64::MAX - 8, 16, 4, 8).is_err());
        assert!(range(0, 4, 0, 4).is_err());
    }

    #[test]
    fn row_major_projection_uses_column_major_output_view() {
        // Compare the column-major cuBLAS result layout to two independent
        // row-wise projections, using distinct row, input and output counts.
        let x = [2, 3, 4, 1, 0, -1];
        let w = [3, 2, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1];
        let [m, n, k] = gemm_shape(2, 3, 4).unwrap().map(|d| d as usize);
        let mut y = vec![];
        for j in 0..n {
            for i in 0..m {
                y.push((0..k).map(|p| w[i * k + p] * x[j * k + p]).sum::<i32>());
            }
        }
        assert_eq!(y, [16, 2, 3, 4, 2, 1, 0, -1]);
        for invalid in [0, i32::MAX as usize + 1, usize::MAX] {
            assert!(gemm_shape(invalid, 1024, 151936).is_err());
            assert!(gemm_shape(8, invalid, 151936).is_err());
            assert!(gemm_shape(8, 1024, invalid).is_err());
        }
    }

    #[test]
    fn kernel_parameters_are_addresses_of_individual_native_values() {
        let args = [
            Arg::Ptr(0x1234_5678_9abc_def0),
            Arg::I32(-123),
            Arg::F32(1e-6),
        ];
        let params = args.each_ref().map(Arg::param);
        // Mimic cuLaunchKernel copying from each host argument address.
        unsafe {
            assert_eq!(*params[0].cast::<u64>(), 0x1234_5678_9abc_def0);
            assert_eq!(*params[1].cast::<i32>(), -123);
            assert_eq!(*params[2].cast::<f32>(), 1e-6);
        }
    }

    #[test]
    fn reject_impossible_launch_dimensions_before_multiplication() {
        let grid = [262144, 16, 1];
        let block = [32, 4, 1];
        validate_launch(grid, block).unwrap();
        for invalid in [[0, 1, 1], [u32::MAX, 2, 2], [1, 65536, 1], [1, 1, 65536]] {
            assert!(validate_launch(invalid, block).is_err());
        }
        for invalid in [[1, 0, 1], [32, 33, 1], [1, 1, 65], [u32::MAX; 3]] {
            assert!(validate_launch(grid, invalid).is_err());
        }
    }
}
