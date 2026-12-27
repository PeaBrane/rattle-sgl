use super::{Cuda, Error, Handle, Plane, Result, check, require, slots};
use std::ptr::{copy_nonoverlapping, null_mut};
use std::sync::{Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Pinned storage indexed by `[CPU page][plane][slot]`, with independently
/// ordered, nonblocking spill and restore streams.
pub struct Tier {
    cuda: Cuda,
    streams: [Mutex<u64>; 2],
    host: usize,
    // Guards cover the corresponding host bytes through DMA completion
    // or drain. Read pins can fan out to both restores and peer exports.
    initialized: Vec<RwLock<bool>>,
    gpu_pages: usize,
    page_bytes: usize,
    planes: Vec<Plane>,
    page_slots: usize,
}

impl Cuda {
    /// Allocate a private, initially empty host tier.
    ///
    /// # Safety
    /// The supplied descriptors must describe contiguous tensor planes
    /// in this device's primary context. Keep their owners alive and the
    /// addresses stable for the lifetime of the returned tier.
    pub unsafe fn tier(
        &self,
        planes: &[Plane],
        page_slots: usize,
        host_pages: usize,
    ) -> Result<Tier> {
        let count = slots(self.0.ordinal, planes)?;
        if page_slots == 0 || !count.is_multiple_of(page_slots) || host_pages == 0 {
            return Err(Error::Invalid("invalid tier dimensions"));
        }
        let overflow = Error::Invalid("host tier overflow");
        let page_bytes = planes.iter().try_fold(0usize, |n, p| {
            n.checked_add(p.slot_bytes * page_slots).ok_or(overflow)
        })?;
        let bytes = page_bytes
            .checked_mul(host_pages)
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or(overflow)?;
        let _current = self.enter();
        let driver = self.0.driver;
        let mut host = null_mut();
        check("cuMemHostAlloc", unsafe {
            (driver.alloc)(&mut host, bytes, 0)
        })?;
        let mut tier = Tier {
            cuda: self.clone(),
            streams: [Mutex::new(0), Mutex::new(0)],
            host: host as usize,
            initialized: (0..host_pages).map(|_| RwLock::new(false)).collect(),
            gpu_pages: count / page_slots,
            page_bytes,
            planes: planes.to_vec(),
            page_slots,
        };
        const NON_BLOCKING: u32 = 1;
        for lane in &mut tier.streams {
            let mut stream = null_mut();
            check("cuStreamCreate", unsafe {
                (driver.stream_create)(&mut stream, NON_BLOCKING)
            })?;
            *lane.get_mut().unwrap() = stream as u64;
        }
        Ok(tier)
    }
}

impl Tier {
    fn read(&self, slot: usize) -> Result<RwLockReadGuard<'_, bool>> {
        let guard = self
            .initialized
            .get(slot)
            .ok_or(Error::Invalid("tier page out of bounds"))?
            .try_read()
            .map_err(|_| Error::Invalid("host page unavailable"))?;
        if !*guard {
            return Err(Error::Invalid("uninitialized host page"));
        }
        Ok(guard)
    }

    fn write(&self, slot: usize) -> Result<RwLockWriteGuard<'_, bool>> {
        self.initialized
            .get(slot)
            .ok_or(Error::Invalid("tier page out of bounds"))?
            .try_write()
            .map_err(|_| Error::Invalid("host page unavailable"))
    }

    pub fn peer_size(&self) -> usize {
        self.page_bytes
    }

    /// Take a private snapshot under a scheduler-authorized source pin.
    /// A completed write establishes initialization only, never provenance.
    pub fn peer_export(&self, slot: usize) -> Result<Vec<u8>> {
        let _pin = self.read(slot)?;
        let source = (self.host + slot * self.page_bytes) as *const u8;
        // SAFETY: the bounds-checked guard excludes writers for the full
        // copy. Only a full import or a fenced, full spill initializes it.
        Ok(unsafe { std::slice::from_raw_parts(source, self.page_bytes) }.to_vec())
    }

    /// Install one complete private payload under an exclusive destination
    /// grant. The scheduler separately validates format and prefix lineage.
    pub fn peer_import(&self, slot: usize, bytes: &[u8]) -> Result<()> {
        if bytes.len() != self.page_bytes {
            return Err(Error::Invalid("invalid peer page length"));
        }
        let mut initialized = self.write(slot)?;
        let destination = (self.host + slot * self.page_bytes) as *mut u8;
        // SAFETY: the bounds-checked exclusive guard covers this entire
        // page. The tier never lends out references into its allocation.
        unsafe { copy_nonoverlapping(bytes.as_ptr(), destination, self.page_bytes) };
        *initialized = true;
        Ok(())
    }

    /// Copy (GPU page, CPU page) pairs, restoring to GPU when requested.
    /// A shared source may fan out. Each destination must be unique.
    ///
    /// # Safety
    /// Only submit authorized work. Exclude conflicting reads/writes across
    /// lanes and external users until return. The scheduler must establish
    /// generation and prefix validity. Every byte in every source plane of
    /// a spill must be initialized, since the CPU may export it afterwards.
    pub unsafe fn copy(&self, restore: bool, pages: &[(usize, usize)]) -> Result<()> {
        if pages.is_empty() {
            return Err(Error::Invalid("empty tier batch"));
        }
        let lane = self.streams[usize::from(restore)]
            .lock()
            .map_err(|_| Error::Invalid("poisoned tier lane"))?;
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for (i, &(gpu, cpu)) in pages.iter().enumerate() {
            if gpu >= self.gpu_pages || cpu >= self.initialized.len() {
                return Err(Error::Invalid("tier page out of bounds"));
            }
            if pages[..i]
                .iter()
                .any(|&(g, c)| if restore { g == gpu } else { c == cpu })
            {
                return Err(Error::Invalid("duplicate tier destination"));
            }
            if !restore {
                writes.push(self.write(cpu)?);
            } else if !pages[..i].iter().any(|&(_, c)| c == cpu) {
                reads.push(self.read(cpu)?);
            }
        }
        for page in &mut writes {
            **page = false;
        }
        self.cuda.batch(*lane, |driver, stream| {
            for &(gpu, cpu) in pages {
                let mut offset = cpu * self.page_bytes;
                for p in &self.planes {
                    let size = p.slot_bytes * self.page_slots;
                    let device = p.address + (gpu * size) as u64;
                    let host = (self.host + offset) as Handle;
                    if restore {
                        check("cuMemcpyHtoDAsync", unsafe {
                            (driver.restore)(device, host, size, stream)
                        })?;
                    } else {
                        check("cuMemcpyDtoHAsync", unsafe {
                            (driver.spill)(host, device, size, stream)
                        })?;
                    }
                    offset += size;
                }
            }
            Ok(())
        })?;
        for mut page in writes {
            *page = true;
        }
        Ok(())
    }
}

impl Drop for Tier {
    fn drop(&mut self) {
        let _current = self.cuda.enter();
        let driver = self.cuda.0.driver;
        for lane in &mut self.streams {
            let stream = *lane.get_mut().unwrap_or_else(|e| e.into_inner());
            if stream != 0 {
                require(check("cuStreamDestroy", unsafe {
                    (driver.stream_destroy)(stream as Handle)
                }));
            }
        }
        require(check("cuMemFreeHost", unsafe {
            (driver.free)(self.host as Handle)
        }));
    }
}
