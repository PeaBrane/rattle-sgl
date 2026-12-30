//! DMA lanes use stable KV addresses without locking either forward lane.
use super::{KV, LAYERS};
use sgl_cuda::{Cuda, Plane, Staging, Tier};
use sgl_device::{CPU_PAGES, Layout, Mode};
#[cfg(feature = "nixl")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Pool {
    cuda: Cuda,
    stream: u64,
    planes: Vec<Plane>,
}

#[cfg(feature = "nixl")]
impl Pool {
    fn regions(&self) -> Vec<sgl_transfer::Plane> {
        self.planes
            .iter()
            .map(|p| sgl_transfer::Plane {
                address: p.address,
                bytes: p.bytes,
                slot_bytes: p.slot_bytes,
                device: p.device,
            })
            .collect()
    }
}

// Both peers advertise format 2. Even internally consistent descriptors
// must agree with the negotiated page geometry and Qwen's BF16 K/V stride.
fn check_planes(layout: Layout, device: usize, planes: &[Plane]) -> Result<(), String> {
    check_geometry(layout, device, planes, 2 * LAYERS, 2 * KV)
}

fn check_geometry(
    layout: Layout,
    device: usize,
    planes: &[Plane],
    count: usize,
    stride: usize,
) -> Result<(), String> {
    let bytes = layout
        .pages
        .checked_mul(layout.width)
        .and_then(|slots| slots.checked_mul(stride))
        .filter(|&n| n > 0)
        .ok_or("invalid native KV dimensions")?;
    if planes.len() != count
        || planes
            .iter()
            .any(|p| p.device != device || p.slot_bytes != stride || p.bytes != bytes)
    {
        return Err("incompatible native KV planes".into());
    }
    Ok(())
}

#[derive(Default)]
struct Receipts {
    copies: [AtomicU64; 2],
    pages: [AtomicU64; 2],
    scrub: AtomicU64,
    read: AtomicU64,
    written: AtomicU64,
}

pub(super) struct Storage {
    mode: Mode,
    pools: Vec<Pool>,
    tier: Option<Tier>,
    staging: Option<Staging>,
    #[cfg(feature = "nixl")]
    transfer: Option<Mutex<sgl_transfer::Transfer>>,
    receipts: Receipts,
}

impl Storage {
    /// # Safety
    /// Provide fenced, non-aliasing, contiguous BF16 planes in layer/K/V
    /// order and a live explicit stream in each ordinal's primary context.
    /// Keep their owners stable through drop, or through process exit for PD
    /// (even on error or panic). The host must pin initialized sources and
    /// exclude conflicting uses through completion of each grant.
    pub(super) unsafe fn new(
        mode: Mode,
        layout: Layout,
        pools: Vec<(Cuda, u64, Vec<Plane>)>,
    ) -> Result<Self, String> {
        for (device, (_, _, planes)) in pools.iter().enumerate() {
            check_planes(layout, device, planes)?;
        }
        unsafe { Self::register(mode, layout, pools, true) }
    }

    /// Same ownership and fencing requirements as new, with one packed
    /// latent + rotary plane. Never advertise it as Qwen peer format 2.
    pub(super) unsafe fn new_packed(
        mode: Mode,
        layout: Layout,
        pools: Vec<(Cuda, u64, Vec<Plane>)>,
    ) -> Result<Self, String> {
        if !matches!(mode, Mode::Tier | Mode::Pd) || layout.width != 16 {
            return Err("unsupported packed transfer layout".into());
        }
        for (device, (_, _, planes)) in pools.iter().enumerate() {
            check_geometry(layout, device, planes, 1, super::packed::SLOT_BYTES)?;
        }
        unsafe { Self::register(mode, layout, pools, false) }
    }

    unsafe fn register(
        mode: Mode,
        layout: Layout,
        pools: Vec<(Cuda, u64, Vec<Plane>)>,
        enable_peer: bool,
    ) -> Result<Self, String> {
        #[cfg(not(feature = "nixl"))]
        if mode == Mode::Pd {
            return Err("no NIXL transport".into());
        }
        if pools.len() != if mode == Mode::Pd { 2 } else { 1 } {
            return Err("invalid native KV pool count".into());
        }
        let mut devices = Vec::with_capacity(pools.len());
        for (cuda, stream, planes) in pools {
            devices.push(Pool {
                cuda,
                stream,
                planes,
            });
        }
        let first = &devices[0];
        let staging =
            if enable_peer && matches!(mode, Mode::Tier | Mode::Compute) && layout.width == 16 {
                // SAFETY: the model retains every plane for the lifetime of the lanes.
                Some(
                    unsafe { first.cuda.staging(&first.planes, layout.width) }
                        .map_err(|e| e.to_string())?,
                )
            } else {
                None
            };
        let tier = if mode == Mode::Tier {
            // SAFETY: the same retained planes and order as staging.
            Some(
                unsafe { first.cuda.tier(&first.planes, layout.width, CPU_PAGES) }
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        #[cfg(feature = "nixl")]
        let transfer = if mode == Mode::Pd {
            // SAFETY: both models were fenced and retained through process
            // exit before registration, including any quarantined DMA.
            let link = first.cuda.with_current(|| unsafe {
                sgl_transfer::Transfer::new(first.regions(), devices[1].regions())
            });
            Some(Mutex::new(link.map_err(|e| e.to_string())?))
        } else {
            None
        };
        Ok(Self {
            mode,
            pools: devices,
            tier,
            staging,
            #[cfg(feature = "nixl")]
            transfer,
            receipts: Receipts::default(),
        })
    }

    #[cfg(feature = "nixl")]
    pub(super) fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
        let link = self.transfer.as_ref().ok_or("no NIXL transport")?;
        let pool = self.pools.get(source).ok_or("invalid PD source")?;
        let spans = ranges
            .iter()
            .map(|&(start, len)| {
                let end = start.checked_add(len).ok_or("PD range overflow")?;
                Ok(start..end)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut guard = link.lock().map_err(|_| "transfer failed")?;
        // UCX needs the source context on the calling thread. After a
        // failed post neither lane may reuse any registered allocation.
        pool.cuda
            .with_current(|| guard.copy(source, &spans))
            .unwrap_or_else(|e| {
                eprintln!("device completion unconfirmed: {e}");
                std::process::abort()
            });
        self.receipts.copies[source].fetch_add(spans.len() as u64, Relaxed);
        Ok(())
    }

    #[cfg(not(feature = "nixl"))]
    pub(super) fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<(), String> {
        Err("no NIXL transport".into())
    }

    pub(super) fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String> {
        let tier = self.tier.as_ref().ok_or("no host pool")?;
        // SAFETY: the host spills only initialized pages, pins sources and
        // holds exclusive destination grants until the copy has fenced.
        unsafe { tier.copy(restore, pages) }.map_err(|e| e.to_string())?;
        self.receipts.pages[usize::from(restore)].fetch_add(pages.len() as u64, Relaxed);
        Ok(())
    }

    pub(super) fn peer_format(&self) -> u64 {
        if self.staging.is_some() { 2 } else { 0 }
    }

    pub(super) fn peer_size(&self) -> usize {
        self.staging.as_ref().map_or(0, Staging::peer_size)
    }

    pub(super) fn peer_export(&self, slot: usize) -> Result<Vec<u8>, String> {
        self.tier
            .as_ref()
            .ok_or("no host pool")?
            .peer_export(slot)
            .map_err(|e| e.to_string())
    }

    pub(super) fn peer_import(&self, slot: usize, bytes: &[u8]) -> Result<(), String> {
        self.tier
            .as_ref()
            .ok_or("no host pool")?
            .peer_import(slot, bytes)
            .map_err(|e| e.to_string())
    }

    pub(super) fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
        let stage = self.staging.as_ref().ok_or("no KV staging lane")?;
        // SAFETY: all source slots are initialized and pinned by the host.
        let bytes = unsafe { stage.read_kv(ranges) }.map_err(|e| e.to_string())?;
        self.receipts.read.fetch_add(bytes.len() as u64, Relaxed);
        Ok(bytes)
    }

    pub(super) fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<(), String> {
        let stage = self.staging.as_ref().ok_or("no KV staging lane")?;
        // SAFETY: paired sessions verify identical grants and layout. The
        // host holds unpublished destinations exclusively until the fence.
        unsafe { stage.write_kv(ranges, bytes) }.map_err(|e| e.to_string())?;
        self.receipts.written.fetch_add(bytes.len() as u64, Relaxed);
        Ok(())
    }

    pub(super) fn clear(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        if self.mode != Mode::Spec {
            return Err("no speculative cleanup lane".into());
        }
        let pool = &self.pools[0];
        // SAFETY: the spec lane owns the staged suffix through this fence.
        unsafe { pool.cuda.clear(pool.stream, &pool.planes, ranges) }.map_err(|e| e.to_string())?;
        let slots = ranges.iter().map(|&(_, n)| n as u64).sum();
        self.receipts.scrub.fetch_add(slots, Relaxed);
        Ok(())
    }

    pub(super) fn report(&self, forward: usize, decode: usize) {
        let [pd, dp] = self.receipts.copies.each_ref().map(|c| c.load(Relaxed));
        let [spill, restore] = self.receipts.pages.each_ref().map(|c| c.load(Relaxed));
        let scrub = self.receipts.scrub.load(Relaxed);
        let read = self.receipts.read.load(Relaxed);
        let written = self.receipts.written.load(Relaxed);
        if read != 0 || written != 0 {
            eprintln!(
                "split receipts pid={} read_bytes={read} written_bytes={written}",
                std::process::id()
            );
        }
        eprintln!(
            "device receipts forward={forward} decode={decode} pd={pd} dp={dp} spill={spill} restore={restore} scrub={scrub}"
        );
    }
}

#[cfg(feature = "nixl")]
impl Drop for Storage {
    fn drop(&mut self) {
        if let Some(transfer) = self.transfer.take() {
            self.pools[0].cuda.with_current(|| drop(transfer));
        }
    }
}

#[test]
fn packed_transfer_rejects_partial_or_extra_planes() {
    let layout = Layout {
        pages: 4,
        width: 16,
        limit: 1,
    };
    let stride = super::packed::SLOT_BYTES;
    let plane = |slot_bytes| Plane {
        device: 0,
        address: 4096,
        slot_bytes,
        bytes: 64 * slot_bytes,
    };
    let check = |planes: &[Plane]| check_geometry(layout, 0, planes, 1, stride);
    check(&[plane(1152)]).unwrap();
    assert!(check_planes(layout, 0, &[plane(1152)]).is_err());
    assert!(check(&[plane(1024)]).is_err());
    assert!(check(&[plane(1024), plane(128)]).is_err());
    assert!(
        check(&[Plane {
            bytes: 63 * 1152,
            ..plane(1152)
        }])
        .is_err()
    );
}

#[test]
fn reject_consistent_but_incompatible_native_kv_before_registration() {
    let layout = Layout {
        pages: 3,
        width: 16,
        limit: 1,
    };
    let bytes = 3 * 16 * 2048;
    let mut planes: Vec<_> = (1..=56)
        .map(|i| Plane {
            device: 1,
            address: (i * bytes) as u64,
            bytes,
            slot_bytes: 2048,
        })
        .collect();
    check_planes(layout, 1, &planes).unwrap();
    assert!(check_planes(layout, 0, &planes).is_err());
    assert!(check_planes(layout, 1, &planes[..54]).is_err());
    assert!(check_planes(Layout { pages: 2, ..layout }, 1, &planes).is_err());
    for p in &mut planes {
        p.bytes /= 2;
        p.slot_bytes /= 2;
    }
    assert!(check_planes(layout, 1, &planes).is_err());
}
