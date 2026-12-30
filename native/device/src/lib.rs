//! Loopback device links for the Rattle token server in src/device.rt.
//! The host owns ticket issuance, cross-lane exclusion, valid prefixes and
//! retirement. A worker incarnation serves exactly one trusted host.
//! A failed link discards the entire instance. There is no reconnect or
//! permission to recover its allocations from a timeout or partial response.
#![forbid(unsafe_code)]

mod mock;
mod peer;
mod pipeline;
mod server;
mod split;
mod wire;

use std::{fmt, io};

pub use mock::Mock;
pub use pipeline::serve_pipeline;
pub use server::{rank_links, serve, serve_peer};
pub use split::{serve_decode, serve_prefill};
pub use wire::{Dispatch, read_rows_for_rank};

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
pub const TP_VOCAB: u32 = 131072;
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

/// Own all staging and completion handles until the reply thread fences
/// this submission. Success certifies quiescence and one prediction per row.
/// On failure drain or quarantine every outstanding access before returning.
pub trait Pending: Send {
    fn wait(self: Box<Self>) -> Result<Vec<u32>, String>;
}

/// Calls on distinct lanes may overlap. Except for submission, Ok certifies
/// that all users have quiesced, including DMA on both devices.
/// Keep borrowed data local to the call, retain every staging allocation
/// through completion and drain partially submitted work on error. An
/// ambiguous failure must quarantine the affected resources. Termination
/// depends on the backend eventually returning from each operation.
pub trait Backend: Send + Sync {
    /// Read the prefix and write only the row's token span. Reserved pages
    /// past its end are inaccessible. Return the last `widths[i] + 1` causal
    /// predictions of each row, flattened in row order. Device 1 is PD decode.
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String>;
    /// Pipeline only, device zero. Slots are validated input destinations
    /// in row-major order. The host selects the exact row count as graph
    /// bucket for all-single-token batches and zero otherwise. Use one
    /// explicit ordered stream. A second submission may overlap the preceding wait.
    /// Success only transfers ownership to Pending, never authorizes reuse.
    fn submit_forward(&self, _plan: &Dispatch) -> Result<Box<dyn Pending>, String> {
        Err("backend does not support pipelined compute".into())
    }
    /// Copy (physical slot, length) ranges to matching slots on the other GPU.
    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String>;
    /// Each pair is (GPU page, CPU page). Restore copies CPU to GPU.
    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String>;
    /// Stable host-page encoding. Zero disables peer exchange. The scheduler's
    /// shared domain must additionally identify the exact weights and KV layout.
    fn peer_format(&self) -> u64 {
        0
    }
    /// Bytes per full host page, fixed for the lifetime of this backend.
    fn peer_size(&self) -> usize {
        0
    }
    /// Read exact (physical slot, count) spans from device zero in order.
    /// Split workers agree on peer_format and peer_size / page width bytes
    /// per slot. Never include an ungranted prefix, suffix or gap.
    fn read_kv(&self, _ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
        Err("split KV read unavailable".into())
    }
    /// Apply the matching packed image to just the granted device-zero spans.
    /// Both operations must fence every submitted access before success.
    fn write_kv(&self, _ranges: &[(usize, usize)], _bytes: &[u8]) -> Result<(), String> {
        Err("split KV write unavailable".into())
    }
    /// Copy one pinned host page to private storage. Both peer operations
    /// must be quiescent even on Err, which is treated as a recoverable miss.
    fn peer_export(&self, _slot: usize) -> Result<Vec<u8>, String> {
        Err("peer export unavailable".into())
    }
    /// Only the local scheduler may grant this unpublished destination.
    /// Never retain the buffer. On Err its slot will be discarded.
    fn peer_import(&self, _slot: usize, _bytes: &[u8]) -> Result<(), String> {
        Err("peer import unavailable".into())
    }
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
