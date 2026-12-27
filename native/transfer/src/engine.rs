use std::mem::ManuallyDrop;
use std::ops::Range;
use std::task::Poll;
use std::time::{Duration, Instant};

use crate::{Error, Plane};

pub(super) struct Layout {
    pub pools: [Vec<Plane>; 2],
    slots: usize,
}

impl Layout {
    pub fn new(pools: [Vec<Plane>; 2]) -> Result<Self, Error> {
        let [a, b] = &pools;
        if a.is_empty() || a.len() != b.len() {
            return Err(Error::Invalid("plane count"));
        }
        let mut bounds = Vec::new();
        for (device, planes) in pools.iter().enumerate() {
            for plane in planes {
                if plane.device != device || plane.address == 0 {
                    return Err(Error::Invalid("device or address"));
                }
                let end = usize::try_from(plane.address)
                    .ok()
                    .and_then(|base| base.checked_add(plane.bytes))
                    .ok_or(Error::Invalid("address overflow"))?;
                if plane.bytes == 0 || plane.slot_bytes == 0 || plane.bytes % plane.slot_bytes != 0
                {
                    return Err(Error::Invalid("slot stride"));
                }
                bounds.push((plane.address as usize, end));
            }
        }
        bounds.sort_unstable();
        if bounds.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(Error::Invalid("overlapping CUDA regions"));
        }
        let slots = a[0].bytes / a[0].slot_bytes;
        for (src, dst) in a.iter().zip(b) {
            if src.bytes != dst.bytes
                || src.slot_bytes != dst.slot_bytes
                || src.bytes / src.slot_bytes != slots
            {
                return Err(Error::Invalid("mismatched pool layouts"));
            }
        }
        Ok(Self { pools, slots })
    }

    fn plan(
        &self,
        from: usize,
        ranges: &[Range<usize>],
    ) -> Result<impl Iterator<Item = [Span; 2]>, Error> {
        if from > 1 || ranges.is_empty() {
            return Err(Error::Invalid("direction or empty request"));
        }
        let mut runs = ranges.to_vec();
        runs.sort_unstable_by_key(|range| range.start);
        let mut count = 0;
        for i in 0..runs.len() {
            let range = runs[i].clone();
            if range.is_empty() || range.end > self.slots {
                return Err(Error::Invalid("slot range out of bounds"));
            }
            if count > 0 {
                let prev = &mut runs[count - 1];
                if range.start < prev.end {
                    return Err(Error::Invalid("overlapping slot ranges"));
                }
                if range.start == prev.end {
                    prev.end = range.end;
                    continue;
                }
            }
            runs[count] = range;
            count += 1;
        }
        runs.truncate(count);
        // The native createXferReq indexes descriptors with a signed int.
        if count > i32::MAX as usize / self.pools[0].len() {
            return Err(Error::Invalid("too many descriptors"));
        }
        let pairs = self.pools[from].iter().zip(&self.pools[1 - from]);
        Ok(runs.into_iter().flat_map(move |range| {
            pairs.clone().map(move |(src, dst)| {
                [src, dst].map(|plane| Span {
                    // Registration bounds and the common slot count bound both products.
                    address: plane.address as usize + range.start * plane.slot_bytes,
                    bytes: range.len() * plane.slot_bytes,
                    device: plane.device as u64,
                })
            })
        }))
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(super) struct Span {
    pub address: usize,
    pub bytes: usize,
    pub device: u64,
}

pub(super) trait Backend {
    type Request;

    fn prepare(&self, pairs: impl Iterator<Item = [Span; 2]>) -> Result<Self::Request, Error>;
    fn post(&self, request: &Self::Request) -> Result<Poll<()>, Error>;
    fn poll(&self, request: &Self::Request) -> Result<Poll<()>, Error>;
}

pub(super) struct Engine<B> {
    layout: Layout,
    ready: Option<B>,
    timeout: Duration,
}

impl<B: Backend> Engine<B> {
    pub fn new(layout: Layout, backend: B) -> Self {
        Self {
            layout,
            ready: Some(backend),
            timeout: Duration::from_secs(30),
        }
    }

    pub fn copy(&mut self, from: usize, ranges: &[Range<usize>]) -> Result<(), Error> {
        let backend = self.ready.as_ref().ok_or(Error::Quarantined)?;
        let request = backend.prepare(self.layout.plan(from, ranges)?)?;

        // From the first post attempt even Err or unwind can leave a live DMA.
        // Retain the whole native ownership chain until a positive completion.
        let flight = ManuallyDrop::new((request, self.ready.take().unwrap()));
        let (request, backend) = &*flight;
        let started = Instant::now();
        let mut status = backend.post(request)?;
        while status.is_pending() {
            if started.elapsed() >= self.timeout {
                return Err(Error::TimedOut);
            }
            std::thread::yield_now();
            status = backend.poll(request)?;
        }
        let (request, backend) = ManuallyDrop::into_inner(flight);
        drop(request);
        self.ready = Some(backend);
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
