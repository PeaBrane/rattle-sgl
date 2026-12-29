//! Native execution boundary for scheduler-authorized KV operations.
//! Synchronous calls and deferred event waits fence one stream, never the
//! entire device. Submission alone never authorizes a worker reply.

mod driver;
mod staging;
mod tier;

use driver::{Driver, Handle, check, require};
pub use staging::Staging;
use std::fmt;
use std::ptr::null_mut;
use std::sync::Arc;
pub use tier::Tier;

#[cfg(not(target_pointer_width = "64"))]
compile_error!("sgl-cuda requires a 64-bit host");

#[derive(Debug, Clone, Copy)]
pub enum Error {
    Invalid(&'static str),
    Unavailable(&'static str),
    Cuda(&'static str, i32),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(message) => f.write_str(message),
            Self::Unavailable(name) => write!(f, "unavailable CUDA dependency: {name}"),
            Self::Cuda(call, code) => write!(f, "{call} failed with CUDA status {code}"),
        }
    }
}

impl std::error::Error for Error {}
type Result<T> = std::result::Result<T, Error>;

/// One contiguous tensor viewed as physical token slots.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub address: u64,
    pub bytes: usize,
    pub slot_bytes: usize,
    pub device: usize,
}

fn slots(device: usize, planes: &[Plane]) -> Result<usize> {
    let mut count = 0;
    let mut spans = Vec::with_capacity(planes.len());
    for p in planes {
        if p.device != device
            || p.address == 0
            || p.bytes == 0
            || p.slot_bytes == 0
            || !p.bytes.is_multiple_of(p.slot_bytes)
        {
            return Err(Error::Invalid("invalid KV plane"));
        }
        if count != 0 && count != p.bytes / p.slot_bytes {
            return Err(Error::Invalid("inconsistent KV slot count"));
        }
        count = p.bytes / p.slot_bytes;
        let end = p
            .address
            .checked_add(p.bytes as u64)
            .ok_or(Error::Invalid("KV address overflow"))?;
        spans.push((p.address, end));
    }
    spans.sort_unstable();
    if count == 0 || spans.windows(2).any(|w| w[0].1 > w[1].0) {
        return Err(Error::Invalid("empty or overlapping KV planes"));
    }
    Ok(count)
}

/// A retained reference to the device primary context shared with PyTorch.
#[derive(Clone)]
pub struct Cuda(Arc<Context>);

struct Context {
    driver: &'static Driver,
    ordinal: usize,
    device: i32,
    handle: usize,
}

impl Drop for Context {
    fn drop(&mut self) {
        require(check("cuDevicePrimaryCtxRelease", unsafe {
            (self.driver.release)(self.device)
        }));
    }
}

struct Current<'a>(&'a Context);

impl Drop for Current<'_> {
    fn drop(&mut self) {
        let mut previous = null_mut();
        require(check("cuCtxPopCurrent", unsafe {
            (self.0.driver.pop)(&mut previous)
        }));
        if previous as usize != self.0.handle {
            require::<()>(Err(Error::Invalid("CUDA context stack changed")));
        }
    }
}

struct Recording<'a> {
    driver: &'a Driver,
    stream: Handle,
    event: Handle,
    recorded: bool,
}

impl Drop for Recording<'_> {
    fn drop(&mut self) {
        if self.recorded {
            return;
        }
        // Includes event creation/record failure, partial enqueue and unwinding.
        require(check("cuStreamSynchronize", unsafe {
            (self.driver.drain)(self.stream)
        }));
        if !self.event.is_null() {
            require(check("cuEventDestroy", unsafe {
                (self.driver.event_destroy)(self.event)
            }));
        }
    }
}

fn wait_and_destroy(driver: &Driver, event: Handle) {
    require(check("cuEventSynchronize", unsafe {
        (driver.event_wait)(event)
    }));
    require(check("cuEventDestroy", unsafe {
        (driver.event_destroy)(event)
    }));
}

/// An owned stream position. Moving it to a reply thread retains the primary
/// context. Dropping it there also waits, even if the caller abandoned a reply.
#[must_use = "dropping the event waits for completion"]
pub struct Event {
    cuda: Cuda,
    handle: usize,
}

impl Event {
    /// Consume the event once. An unconfirmed completion is process-fatal.
    pub fn wait(self) {
        drop(self);
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        let _current = self.cuda.enter();
        wait_and_destroy(self.cuda.0.driver, self.handle as Handle);
    }
}

impl Cuda {
    pub fn new(device: usize) -> Result<Self> {
        Self::open(driver::load()?, device)
    }

    fn open(driver: &'static Driver, ordinal: usize) -> Result<Self> {
        let index = ordinal
            .try_into()
            .map_err(|_| Error::Invalid("invalid CUDA ordinal"))?;
        let mut device = 0;
        let mut handle = null_mut();
        check("cuInit", unsafe { (driver.init)(0) })?;
        check("cuDeviceGet", unsafe {
            (driver.device)(&mut device, index)
        })?;
        check("cuDevicePrimaryCtxRetain", unsafe {
            (driver.retain)(&mut handle, device)
        })?;
        Ok(Self(Arc::new(Context {
            driver,
            ordinal,
            device,
            handle: handle as usize,
        })))
    }

    fn enter(&self) -> Current<'_> {
        require(check("cuCtxPushCurrent", unsafe {
            (self.0.driver.push)(self.0.handle as Handle)
        }));
        Current(&self.0)
    }

    /// Bind this primary context for synchronous native calls on this thread.
    /// The caller must leave the CUDA context stack balanced.
    pub fn with_current<T>(&self, f: impl FnOnce() -> T) -> T {
        let _current = self.enter();
        f()
    }

    fn batch(
        &self,
        stream: u64,
        enqueue: impl FnOnce(&Driver, Handle) -> Result<()>,
    ) -> Result<()> {
        if stream <= 2 {
            return Err(Error::Invalid("expected an explicit CUDA stream"));
        }
        let _current = self.enter();
        let event = self.record_current(stream as Handle, enqueue)?;
        wait_and_destroy(self.0.driver, event);
        Ok(())
    }

    fn record_current(
        &self,
        stream: Handle,
        enqueue: impl FnOnce(&Driver, Handle) -> Result<()>,
    ) -> Result<Handle> {
        let driver = self.0.driver;
        let mut context = null_mut();
        let mut capture = 0;
        require(check("cuStreamGetCtx", unsafe {
            (driver.stream_context)(stream, &mut context)
        }));
        require(check("cuStreamIsCapturing", unsafe {
            (driver.capture)(stream, &mut capture)
        }));
        if context as usize != self.0.handle || capture != 0 {
            return Err(Error::Invalid(
                "wrong CUDA context or active stream capture",
            ));
        }
        let mut batch = Recording {
            driver,
            stream,
            event: null_mut(),
            recorded: false,
        };
        const DISABLE_TIMING: u32 = 2;
        let mut event = null_mut();
        check("cuEventCreate", unsafe {
            (driver.event_create)(&mut event, DISABLE_TIMING)
        })?;
        batch.event = event;
        enqueue(driver, stream)?;
        check("cuEventRecord", unsafe {
            (driver.event_record)(event, stream)
        })?;
        batch.recorded = true;
        Ok(event)
    }

    /// Record an event after previously submitted work without waiting.
    ///
    /// # Safety
    /// Meet [Self::fence]'s stream contract and keep every owner alive until
    /// the event is waited or dropped. Failed stream validation cannot prove
    /// quiescence. Event creation/record errors drain the validated stream.
    pub unsafe fn defer(&self, stream: u64) -> Result<Event> {
        if stream <= 2 {
            return Err(Error::Invalid("expected an explicit CUDA stream"));
        }
        let _current = self.enter();
        let handle = self.record_current(stream as Handle, |_, _| Ok(()))?;
        Ok(Event {
            cuda: self.clone(),
            handle: handle as usize,
        })
    }

    /// Fence all previously submitted work on the explicit forward stream.
    ///
    /// # Safety
    /// Pass a live, non-capturing stream from this device's primary context.
    /// Join auxiliary producers to that stream and retain all owners through
    /// return. A failed validation does not fence external work.
    pub unsafe fn fence(&self, stream: u64) -> Result<()> {
        self.batch(stream, |_, _| Ok(()))
    }

    /// Clear physical (first slot, count) ranges in every plane, then fence.
    /// All proposals accepted is represented by an empty range list.
    ///
    /// # Safety
    /// Meet [Self::fence]'s stream contract. Planes must accurately describe live
    /// allocations on this device. Exclude conflicting access through return.
    pub unsafe fn clear(
        &self,
        stream: u64,
        planes: &[Plane],
        ranges: &[(usize, usize)],
    ) -> Result<()> {
        let count = slots(self.0.ordinal, planes)?;
        for &(start, len) in ranges {
            if len == 0 || start >= count || len > count - start {
                return Err(Error::Invalid("invalid KV clear range"));
            }
        }
        self.batch(stream, |driver, stream| {
            for &(start, len) in ranges {
                for p in planes {
                    let address = p.address + (start * p.slot_bytes) as u64;
                    check("cuMemsetD8Async", unsafe {
                        (driver.clear)(address, 0, len * p.slot_bytes, stream)
                    })?;
                }
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests;
