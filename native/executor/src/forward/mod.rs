//! Native BF16 Qwen3-0.6B. The checked host supplies initialized prefixes
//! and holds every page grant until the single compute lane acknowledges.
mod driver;
mod model;
mod weights;

use crate::pack::Batch;
use model::{Model, Submission};
use sgl_device::{Backend, Layout, Mode, Pending, Row, VOCAB};
use std::sync::{Arc, Mutex};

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

struct Worker(Arc<Mutex<Model>>);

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
        if let Ok(model) = self.0.lock() {
            model.report();
        }
    }
}

pub fn start(path: &str, mode: Mode, layout: Layout) -> Result<Box<dyn Backend>, String> {
    if mode != Mode::Compute {
        return Err("native Qwen supports only compute mode".into());
    }
    // Match the wire bounds. All device element indices fit a signed int.
    if layout.width == 0
        || layout.pages == 0
        || layout.pages > (1 << 18) / layout.width
        || !(1..=8).contains(&layout.limit)
    {
        return Err("invalid native KV layout".into());
    }
    let mut model = Model::load(path, layout)?;
    model.warm()?;
    Ok(Box::new(Worker(Arc::new(Mutex::new(model)))))
}

impl Backend for Worker {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        if device != 0 {
            return Err("native Qwen requires device zero".into());
        }
        self.0
            .lock()
            .map_err(|_| "native Qwen worker poisoned")?
            .forward(rows, widths)
    }

    fn submit_forward(&self, plan: &sgl_device::Dispatch) -> Result<Box<dyn Pending>, String> {
        let mut model = self.0.lock().map_err(|_| "native Qwen worker poisoned")?;
        let pending = model.pipeline(plan)?;
        Ok(Box::new(Reply {
            pending,
            _owner: self.0.clone(),
        }))
    }

    fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<(), String> {
        Err("no disaggregated transfer in compute mode".into())
    }

    fn tier(&self, _: bool, _: &[(usize, usize)]) -> Result<(), String> {
        Err("no host tier in compute mode".into())
    }

    fn clear(&self, _: &[(usize, usize)]) -> Result<(), String> {
        Err("no speculative cleanup in compute mode".into())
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
    if widths.iter().any(|&w| w != 0) {
        return Err("speculative predictions unavailable in compute mode".into());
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
        assert!(pack(LAYOUT, &[row(0, &[0], &[1, 2])], &[1], 10).is_err());
        assert!(start("", Mode::Pd, LAYOUT).is_err());
    }
}
