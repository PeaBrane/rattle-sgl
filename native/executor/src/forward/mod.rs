//! Native BF16 Qwen3-0.6B. The checked host supplies initialized prefixes
//! and holds every page grant until the corresponding lane acknowledges.
mod driver;
pub(crate) mod experts;
pub(crate) mod fp8;
pub(crate) mod linear;
mod model;
pub(crate) mod nemo;
mod nemo_weights;
pub(crate) mod packed;
mod storage;
pub(crate) mod tp;
mod weights;

use crate::pack::Batch;
use model::{Model, Submission};
use sgl_device::{Backend, Layout, Mode, Pending, Row, VOCAB};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use storage::Storage;

const SOURCE: &str = include_str!("kernels.cu");
const LAYERS: usize = 28;
const HIDDEN: usize = 1024;
const Q_HEADS: usize = 16;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const Q: usize = Q_HEADS * HEAD_DIM;
const KV: usize = KV_HEADS * HEAD_DIM;
const MLP: usize = 3072;
const EPS: f64 = 1e-6;
const THETA: f64 = 1e6;

const SPEC_WIDTH: usize = 4;

struct Worker {
    // Drop transfer lanes before the models backing their raw planes.
    storage: Storage,
    models: Vec<Arc<Mutex<Model>>>,
    mode: Mode,
    rows: [AtomicUsize; 2],
}

struct Reply {
    pending: Submission,
    // Keep the model, cache, graphs and stream alive even across disconnect.
    _owner: Arc<Mutex<Model>>,
}

impl Pending for Reply {
    fn wait(self: Box<Self>) -> Result<Vec<u32>, String> {
        // Never hold the submission lock while waiting on the reply thread.
        self.pending.wait()
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        for model in &self.models {
            if let Ok(model) = model.lock() {
                model.report();
            }
        }
        self.storage
            .report(self.rows[0].load(Relaxed), self.rows[1].load(Relaxed));
    }
}

pub fn start(path: &str, mode: Mode, layout: Layout) -> Result<Box<dyn Backend>, String> {
    if mode == Mode::Pd && !cfg!(feature = "nixl") {
        return Err("PD requires --features nixl".into());
    }
    // Match the wire bounds. All device element indices fit a signed int.
    if layout.width == 0
        || layout.pages == 0
        || layout.pages > (1 << 18) / layout.width
        || !(1..=8).contains(&layout.limit)
    {
        return Err("invalid native KV layout".into());
    }
    let mut models = Vec::new();
    let mut pools = Vec::new();
    for ordinal in 0..if mode == Mode::Pd { 2 } else { 1 } {
        let mut model = Model::load(path, ordinal, layout)?;
        model.warm()?;
        if mode == Mode::Spec {
            model.warm_spec()?;
        }
        pools.push((
            model.device.context(),
            model.device.stream(),
            model.planes(),
        ));
        models.push(Arc::new(Mutex::new(model)));
    }
    if mode == Mode::Pd {
        // Even failed NIXL registration may retain pointers. The single-use
        // worker must keep both pools alive until process exit.
        for owner in &models {
            std::mem::forget(Arc::clone(owner));
        }
    }
    // SAFETY: model warmup fences every stream. Plane addresses are stable
    // for the life of the lanes. The host grants disjoint accesses.
    let storage = unsafe { Storage::new(mode, layout, pools)? };
    Ok(Box::new(Worker {
        storage,
        models,
        mode,
        rows: Default::default(),
    }))
}

impl Backend for Worker {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        if self.mode != Mode::Spec && widths.iter().any(|&w| w != 0) {
            return Err("draft predictions require speculative mode".into());
        }
        let model = self.models.get(device).ok_or("invalid native device")?;
        let result = model
            .lock()
            .map_err(|_| "native Qwen worker poisoned")?
            .forward(rows, widths)?;
        self.rows[device].fetch_add(rows.len(), Relaxed);
        Ok(result)
    }

    fn submit_forward(&self, plan: &sgl_device::Dispatch) -> Result<Box<dyn Pending>, String> {
        if self.mode != Mode::Compute {
            return Err("pipeline requires compute mode".into());
        }
        let owner = &self.models[0];
        let mut model = owner.lock().map_err(|_| "native Qwen worker poisoned")?;
        let pending = model.pipeline(plan)?;
        self.rows[0].fetch_add(plan.rows().len(), Relaxed);
        Ok(Box::new(Reply {
            pending,
            _owner: owner.clone(),
        }))
    }

    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
        self.storage.copy(source, ranges)
    }

    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String> {
        self.storage.tier(restore, pages)
    }

    fn clear(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        self.storage.clear(ranges)
    }

    fn peer_format(&self) -> u64 {
        self.storage.peer_format()
    }

    fn peer_size(&self) -> usize {
        self.storage.peer_size()
    }

    fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
        self.storage.read_kv(ranges)
    }

    fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<(), String> {
        self.storage.write_kv(ranges, bytes)
    }

    fn peer_export(&self, slot: usize) -> Result<Vec<u8>, String> {
        self.storage.peer_export(slot)
    }

    fn peer_import(&self, slot: usize, bytes: &[u8]) -> Result<(), String> {
        self.storage.peer_import(slot, bytes)
    }

    fn eos(&self, token: u32) -> bool {
        matches!(token, 151643 | 151645)
    }
}

/// The wire decoder already rejects aliases. Also defend the safe Backend
/// interface against direct callers before handing raw pointers to CUDA.
fn check_pages(layout: Layout, rows: &[Row], context: usize) -> Result<(), String> {
    if rows.is_empty() || rows.len() > layout.limit {
        return Err("invalid native compute batch".into());
    }
    let mut access = vec![0u8; layout.pages];
    for (i, row) in rows.iter().enumerate() {
        let end = row
            .start
            .checked_add(row.tokens.len())
            .ok_or("row overflow")?;
        let used = end.div_ceil(layout.width);
        let pages = row.pages.get(..used).ok_or("short native page table")?;
        if row.tokens.is_empty() || end > context || used > layout.pages {
            return Err("invalid native token span".into());
        }
        for (j, &page) in pages.iter().enumerate() {
            let mark = access.get_mut(page).ok_or("invalid native page")?;
            let writer = j >= row.start / layout.width;
            // The most recent reader suffices because rows are visited in order.
            let reader = i as u8 + 1;
            if *mark == reader || *mark == u8::MAX || (writer && *mark != 0) {
                return Err("aliased native page".into());
            }
            *mark = if writer { u8::MAX } else { reader };
        }
    }
    Ok(())
}

fn pack(layout: Layout, rows: &[Row], widths: &[usize], context: usize) -> Result<Batch, String> {
    check_pages(layout, rows, context)?;
    if widths.iter().any(|&w| w > SPEC_WIDTH) {
        return Err("native draft exceeds speculative width".into());
    }
    Batch::new(layout, rows, widths, context, VOCAB)
}

#[cfg(test)]
mod tests {
    use super::*;

    const LAYOUT: Layout = Layout {
        pages: 5,
        width: 4,
        limit: 2,
    };

    fn row(start: usize, pages: &[usize], tokens: &[u32]) -> Row {
        Row {
            rid: 1,
            ticket: 1,
            start,
            pages: pages.to_vec(),
            tokens: tokens.to_vec(),
        }
    }

    #[test]
    fn shared_read_only_prefix_and_private_chunk_writes() {
        let a = row(7, &[4, 1, 0, 3], &[41, 42]);
        let b = row(4, &[4, 3], &[43]);
        let batch = |a, b| pack(LAYOUT, &[a, b], &[0, 0], 10);
        let packed = batch(a.clone(), b.clone()).unwrap();
        // Page 3 is reserved but untouched in the first row, whose
        // two-token chunk crosses from physical page 1 to page 0.
        let slots = packed.bytes[24..36].as_chunks::<4>().0;
        assert_eq!(slots, [7u32, 0, 12].map(u32::to_ne_bytes));
        for bad in [
            row(4, &[4, 0], &[43]),
            row(4, &[1, 3], &[43]),
            row(4, &[4, 4], &[43]),
        ] {
            assert!(batch(a.clone(), bad.clone()).is_err());
            assert!(batch(bad, a.clone()).is_err());
        }
        assert!(batch(row(7, &[4, 1], &[41, 42]), b).is_err());
    }

    #[test]
    fn reject_invalid_inputs_before_device_access() {
        for r in [
            row(usize::MAX, &[], &[1]),
            row(0, &[5], &[1]),
            row(0, &[0], &[VOCAB]),
            row(0, &[0], &[]),
            row(10, &[0, 1, 2], &[1]),
        ] {
            assert!(pack(LAYOUT, &[r], &[0], 10).is_err());
        }
        assert!(pack(LAYOUT, &[row(0, &[0, 1], &[1; 6])], &[5], 10).is_err());
        assert!(start("", Mode::Pd, LAYOUT).is_err());
    }
}
