//! Serialized, process-local NIXL copies between registered CUDA KV pools.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plane {
    pub address: u64,
    pub bytes: usize,
    pub slot_bytes: usize,
    pub device: usize,
}

use std::fmt;
use std::ops::Range;

#[cfg(any(test, all(feature = "nixl", target_os = "linux")))]
mod engine;
#[cfg(all(feature = "nixl", target_os = "linux"))]
mod nixl;

#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    Invalid(&'static str),
    Unavailable,
    Native(&'static str, String),
    TimedOut,
    Quarantined,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(why) => write!(f, "invalid KV transfer: {why}"),
            Self::Unavailable => {
                f.write_str("NIXL requires Linux, the nixl feature and a matching runtime")
            }
            Self::Native(operation, reason) => write!(f, "NIXL {operation} failed: {reason}"),
            Self::TimedOut => f.write_str("NIXL completion unconfirmed after timeout"),
            Self::Quarantined => f.write_str("NIXL pools quarantined pending process exit"),
        }
    }
}

impl std::error::Error for Error {}

/// One serialized, bidirectional transfer lane. Share via a mutex if necessary.
pub struct Transfer {
    #[cfg(all(feature = "nixl", target_os = "linux"))]
    engine: engine::Engine<nixl::Nixl>,
    #[cfg(not(all(feature = "nixl", target_os = "linux")))]
    unavailable: std::convert::Infallible,
}

impl Transfer {
    /// Registers one contiguous region per KV plane on each device.
    ///
    /// # Safety
    ///
    /// The caller must retain the CUDA allocations and contexts at stable addresses
    /// until process exit. Use non-aliasing, writable, contiguous tensors in one UVA
    /// address space, paired in the same layer, component, dtype and slot order.
    /// Finish initialization before registration. Across all future copies, fence
    /// prior writes to the source and all prior destination uses, then exclude
    /// conflicting work until success. On any error or panic, discard the worker
    /// incarnation without reusing or freeing its pools. Keep the plugin alive
    /// through process termination, even if this value is dropped or forgotten.
    pub unsafe fn new(prefill: Vec<Plane>, decode: Vec<Plane>) -> Result<Self, Error> {
        #[cfg(all(feature = "nixl", target_os = "linux"))]
        {
            let layout = engine::Layout::new([prefill, decode])?;
            let backend = nixl::Nixl::register(&layout)?;
            Ok(Self {
                engine: engine::Engine::new(layout, backend),
            })
        }
        #[cfg(not(all(feature = "nixl", target_os = "linux")))]
        {
            let _ = (prefill, decode);
            Err(Error::Unavailable)
        }
    }

    /// Copy identical physical slot indices from GPU 0 or 1 to its peer.
    /// A successful return fences every submitted descriptor. Errors and panics
    /// do not fence anything. Wait on a worker thread, outside scheduler locks.
    pub fn copy(&mut self, from: usize, ranges: &[Range<usize>]) -> Result<(), Error> {
        #[cfg(all(feature = "nixl", target_os = "linux"))]
        {
            self.engine.copy(from, ranges)
        }
        #[cfg(not(all(feature = "nixl", target_os = "linux")))]
        {
            let _ = (from, ranges);
            match self.unavailable {}
        }
    }
}
