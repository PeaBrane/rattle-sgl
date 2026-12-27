use super::{Cuda, Error, Handle, Plane, Result, check, require, slots};
use std::ptr::{copy_nonoverlapping, null_mut};
use std::sync::Mutex;

/// Exact physical KV transfers between single-device executors. Each direction
/// acquires a private stream and pinned scratch space only on first use.
pub struct Staging {
    cuda: Cuda,
    planes: Vec<Plane>,
    slots: usize,
    slot_bytes: usize,
    page_bytes: usize,
    lanes: [Mutex<Option<Buffer>>; 2],
}

struct Buffer {
    cuda: Cuda,
    host: usize,
    capacity: usize,
    stream: u64,
}

impl Buffer {
    fn new(cuda: &Cuda, capacity: usize) -> Result<Self> {
        let _current = cuda.enter();
        let driver = cuda.0.driver;
        let mut host = null_mut();
        check("cuMemHostAlloc", unsafe {
            (driver.alloc)(&mut host, capacity, 0)
        })?;
        let mut buffer = Self {
            cuda: cuda.clone(),
            host: host as usize,
            capacity,
            stream: 0,
        };
        let mut stream = null_mut();
        const NON_BLOCKING: u32 = 1;
        check("cuStreamCreate", unsafe {
            (driver.stream_create)(&mut stream, NON_BLOCKING)
        })?;
        buffer.stream = stream as u64;
        Ok(buffer)
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let _current = self.cuda.enter();
        let driver = self.cuda.0.driver;
        if self.stream != 0 {
            require(check("cuStreamDestroy", unsafe {
                (driver.stream_destroy)(self.stream as Handle)
            }));
        }
        require(check("cuMemFreeHost", unsafe {
            (driver.free)(self.host as Handle)
        }));
    }
}

impl Cuda {
    /// # Safety
    /// Retain the fixed contiguous planes in this device's primary context
    /// for the lifetime of the returned staging lanes.
    pub unsafe fn staging(&self, planes: &[Plane], page_slots: usize) -> Result<Staging> {
        let count = slots(self.0.ordinal, planes)?;
        if page_slots == 0 || !count.is_multiple_of(page_slots) {
            return Err(Error::Invalid("invalid staging dimensions"));
        }
        let overflow = Error::Invalid("KV staging overflow");
        let slot_bytes = planes
            .iter()
            .try_fold(0usize, |n, p| n.checked_add(p.slot_bytes).ok_or(overflow))?;
        Ok(Staging {
            cuda: self.clone(),
            planes: planes.to_vec(),
            slots: count,
            slot_bytes,
            page_bytes: slot_bytes.checked_mul(page_slots).ok_or(overflow)?,
            lanes: Default::default(),
        })
    }
}

impl Staging {
    pub fn peer_size(&self) -> usize {
        self.page_bytes
    }

    fn length(&self, ranges: &[(usize, usize)]) -> Result<usize> {
        if ranges.is_empty() || ranges.len() > self.slots {
            return Err(Error::Invalid("invalid KV staging range count"));
        }
        // Sort only the validation copy. The wire order can jump backwards.
        let mut sorted = ranges.to_vec();
        sorted.sort_unstable();
        let (mut end, mut total) = (0, 0usize);
        for (start, count) in sorted {
            if start < end || start >= self.slots || count == 0 || count > self.slots - start {
                return Err(Error::Invalid("invalid or overlapping KV staging range"));
            }
            end = start + count;
            total += count;
        }
        total
            .checked_mul(self.slot_bytes)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(Error::Invalid("KV staging overflow"))
    }

    /// Return [range][plane][slots] in grant order. A single full-page
    /// range has the same encoding as a peer host-page snapshot.
    ///
    /// # Safety
    /// Pin initialized source slots and exclude writers through return.
    pub unsafe fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>> {
        self.transfer(ranges, None)
    }

    /// # Safety
    /// Grant exclusive destination slots through return. The source must
    /// use the same range lengths, plane order and layout. Discard the
    /// destination on failure, since some writes may already have landed.
    pub unsafe fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<()> {
        self.transfer(ranges, Some(bytes)).map(drop)
    }

    fn transfer(&self, ranges: &[(usize, usize)], input: Option<&[u8]>) -> Result<Vec<u8>> {
        let len = self.length(ranges)?;
        if input.is_some_and(|bytes| bytes.len() != len) {
            return Err(Error::Invalid("invalid KV staging payload length"));
        }
        let mut lane = self.lanes[usize::from(input.is_some())]
            .lock()
            .map_err(|_| Error::Invalid("poisoned KV staging lane"))?;
        if lane.as_ref().is_none_or(|buf| buf.capacity < len) {
            *lane = None;
            *lane = Some(Buffer::new(&self.cuda, len)?);
        }
        let buf = lane.as_ref().unwrap();
        let host = buf.host as *mut u8;
        if let Some(bytes) = input {
            // SAFETY: exclusive lane, private allocation with at least len bytes.
            unsafe { copy_nonoverlapping(bytes.as_ptr(), host, len) };
        }
        // The guard outlives both event completion and the partial-batch drain.
        self.cuda.batch(buf.stream, |driver, stream| {
            let mut offset = 0;
            for &(start, count) in ranges {
                for p in &self.planes {
                    let device = p.address + (start * p.slot_bytes) as u64;
                    let size = count * p.slot_bytes;
                    let ptr = (buf.host + offset) as Handle;
                    if input.is_some() {
                        check("cuMemcpyHtoDAsync", unsafe {
                            (driver.restore)(device, ptr, size, stream)
                        })?;
                    } else {
                        check("cuMemcpyDtoHAsync", unsafe {
                            (driver.spill)(ptr, device, size, stream)
                        })?;
                    }
                    offset += size;
                }
            }
            Ok(())
        })?;
        if input.is_some() {
            return Ok(Vec::new());
        }
        // SAFETY: successful DMA initialized exactly len bytes, with no padding.
        Ok(unsafe { std::slice::from_raw_parts(host, len) }.to_vec())
    }
}
