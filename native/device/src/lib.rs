//! Loopback device links for the Rattle token server in src/device.rt.
//! The host owns ticket issuance, cross-lane exclusion, valid prefixes and
//! retirement. A worker incarnation serves exactly one trusted host.
//! A failed link discards the entire instance. There is no reconnect or
//! permission to recover its allocations from a timeout or partial response.
#![forbid(unsafe_code)]

mod mock;
mod server;
mod wire;

use std::{fmt, io};

pub use mock::Mock;
pub use server::serve;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Compute,
    Tier,
    Spec,
    Pd,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Layout {
    pub pages: usize,
    pub width: usize,
    pub limit: usize,
}

pub const CPU_PAGES: usize = 512;
pub const VOCAB: u32 = 151936;
const MAX_SLOTS: usize = 1 << 18;
const MAX_BATCH: usize = 8;
const STANDARD: Layout = Layout {
    pages: 256,
    width: 16,
    limit: MAX_BATCH,
};

impl Layout {
    fn valid(self) -> bool {
        self.width > 0
            && self.pages > 0
            && self.pages <= MAX_SLOTS / self.width
            && (1..=MAX_BATCH).contains(&self.limit)
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Row {
    pub rid: u64,
    pub ticket: u64,
    pub start: usize,
    pub pages: Vec<usize>,
    pub tokens: Vec<u32>,
}

impl Row {
    fn slot(&self, width: usize, pos: usize) -> usize {
        self.pages[pos / width] * width + pos % width
    }
}

/// Calls on distinct lanes may overlap. An Ok result certifies that *all*
/// users of these regions have quiesced, including DMA on both devices.
/// Keep borrowed data local to the call, retain every staging allocation
/// through completion and drain partially submitted work on error. An
/// ambiguous failure must quarantine the affected resources. Termination
/// depends on the backend eventually returning from each operation.
pub trait Backend: Send + Sync {
    /// Read the prefix and write only the row's token span. Reserved pages
    /// past its end are inaccessible. Return the last `widths[i] + 1` causal
    /// predictions of each row, flattened in row order. Device 1 is PD decode.
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String>;
    /// Copy (physical slot, length) ranges to matching slots on the other GPU.
    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String>;
    /// Each pair is (GPU page, CPU page). Restore copies CPU to GPU.
    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String>;
    /// Scrub granted (physical slot, length) ranges. Full acceptance can
    /// yield an empty slice and a racing cancellation can enlarge the scrub.
    fn clear(&self, ranges: &[(usize, usize)]) -> Result<(), String>;
    fn eos(&self, token: u32) -> bool;
}

#[derive(Debug)]
enum Error {
    Io(io::Error),
    Protocol(&'static str),
    Backend(String),
    Panicked,
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Self::Io(err)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "device I/O: {err}"),
            Self::Protocol(msg) => write!(f, "device protocol: {msg}"),
            Self::Backend(msg) => write!(f, "device backend: {msg}"),
            Self::Panicked => f.write_str("device worker panicked"),
        }
    }
}

type DeviceResult<T> = Result<T, Error>;
