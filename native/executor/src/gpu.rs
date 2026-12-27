//! Trusted model ABI. One process owns one incarnation with one forward
//! lane per GPU. Physical addresses stay on this side of the device link.
use crate::pack::Batch;
use pyo3::{prelude::*, types::PyByteArray};
use sgl_cuda::{Cuda, Plane, Staging, Tier};
use sgl_device::{Backend, CPU_PAGES, Layout, Mode, Row, VOCAB};
#[cfg(feature = "nixl")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Model {
    python: Py<PyAny>,
    cuda: Cuda,
    layout: Layout,
    stream: u64,
    context: usize,
    planes: Vec<Plane>,
}

fn python<T>(f: impl FnOnce(Python<'_>) -> PyResult<T>) -> Result<T, String> {
    Python::with_gil(f).map_err(|e| e.to_string())
}

fn fatal(reason: impl std::fmt::Display) -> ! {
    eprintln!("device completion unconfirmed: {reason}");
    std::process::abort()
}

type Plugin = (Py<PyAny>, u64, usize, u32, Vec<(u64, usize)>);

impl Model {
    fn load(path: &str, device: usize, layout: Layout) -> Result<Self, String> {
        let cuda = Cuda::new(device).map_err(|e| e.to_string())?;
        let (model, stream, context, vocab, storage): Plugin = python(|py| {
            py.import("serving.qwen")?
                .call_method1("open_device", (path, device, layout.pages, layout.width))?
                .extract()
        })?;
        let slots = layout.pages * layout.width;
        if slots < 3 || stream <= 2 || vocab != VOCAB || storage.is_empty() || context < 3 {
            return Err("unsupported model or pool configuration".into());
        }
        let mut planes = Vec::with_capacity(storage.len());
        for (address, bytes) in storage {
            if address == 0 || bytes == 0 || bytes % slots != 0 {
                return Err("invalid KV plane".into());
            }
            planes.push(Plane {
                address,
                bytes,
                slot_bytes: bytes / slots,
                device,
            });
        }
        Ok(Self {
            python: model,
            cuda,
            layout,
            stream,
            context,
            planes,
        })
    }

    fn launch(&self, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        let batch = Batch::new(self.layout, rows, widths, self.context, VOCAB)?;
        let (_input, pending) = Python::with_gil(|py| {
            let input = PyByteArray::new(py, &batch.bytes);
            let output = self
                .python
                .call_method1(py, "launch", (&input, batch.sizes.to_vec()));
            (input.unbind(), output)
        });
        // SAFETY: the plugin joins producers and the pinned result copy
        // onto its stable stream. Retain both buffers through the event,
        // with the GIL released. A partial launch gets no acknowledgement.
        unsafe { self.cuda.fence(self.stream) }.unwrap_or_else(|e| fatal(e));
        let output = pending.map_err(|e| e.to_string())?;
        let tokens: Vec<u32> = python(|py| output.call_method0(py, "tolist")?.extract(py))?;
        if tokens.len() != batch.sizes[5] || tokens.iter().any(|&t| t >= VOCAB) {
            return Err("invalid model predictions".into());
        }
        Ok(tokens)
    }

    fn warm(&self, mode: Mode) -> Result<(), String> {
        let row = Row {
            rid: 1,
            ticket: 1,
            start: 0,
            pages: (0..3usize.div_ceil(self.layout.width)).collect(),
            tokens: vec![100, 101, 102],
        };
        self.launch(&[row], &[if mode == Mode::Spec { 2 } else { 0 }])?;
        // Finish graph capture before any other stream may be active.
        let mut rows = Vec::new();
        for i in 0..self.layout.limit.min(self.layout.pages) {
            rows.push(Row {
                rid: i as u64 + 1,
                ticket: i as u64 + 1,
                start: 0,
                pages: vec![i],
                tokens: vec![100],
            });
            for _ in 0..2 {
                self.launch(&rows, &vec![0; rows.len()])?;
            }
        }
        Ok(())
    }

    #[cfg(feature = "nixl")]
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

struct Worker {
    tier: Option<Tier>,
    staging: Option<Staging>,
    #[cfg(feature = "nixl")]
    transfer: Option<Mutex<sgl_transfer::Transfer>>,
    models: Vec<&'static Model>,
    counters: [AtomicU64; 9],
}

pub fn start(path: &str, mode: Mode, layout: Layout) -> Result<Box<dyn Backend>, String> {
    let mut models = Vec::new();
    for device in 0..if mode == Mode::Pd { 2 } else { 1 } {
        let model = Model::load(path, device, layout)?;
        model.warm(mode)?;
        // One-shot executable. Registration and any quarantined DMA must
        // outlive even a panic in a sibling lane. Never unload the plugin.
        let owner: &'static Model = Box::leak(Box::new(model));
        models.push(owner);
    }
    let first = models[0];
    let staging = if matches!(mode, Mode::Tier | Mode::Compute) && layout.width == 16 {
        // SAFETY: the single-device model retains these planes in layer/K/V
        // order. No DMA buffers or streams are allocated until a grant arrives.
        Some(
            unsafe { first.cuda.staging(&first.planes, layout.width) }
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let tier = if mode == Mode::Tier {
        // SAFETY: fixed contiguous planes retained above, in layer/K/V order.
        Some(
            unsafe { first.cuda.tier(&first.planes, layout.width, CPU_PAGES) }
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    #[cfg(feature = "nixl")]
    let transfer = if mode == Mode::Pd {
        // SAFETY: warmup fenced both models. The host excludes conflicting
        // readers and writers until every lane acknowledges its grant.
        let registration = first.cuda.with_current(|| unsafe {
            sgl_transfer::Transfer::new(first.regions(), models[1].regions())
        });
        Some(Mutex::new(registration.map_err(|e| e.to_string())?))
    } else {
        None
    };
    Ok(Box::new(Worker {
        tier,
        staging,
        #[cfg(feature = "nixl")]
        transfer,
        models,
        counters: Default::default(),
    }))
}

impl Backend for Worker {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        let result = self.models[device].launch(rows, widths)?;
        self.counters[device].fetch_add(rows.len() as u64, Relaxed);
        Ok(result)
    }

    #[cfg(feature = "nixl")]
    fn copy(&self, source: usize, ranges: &[(usize, usize)]) -> Result<(), String> {
        let spans: Vec<_> = ranges
            .iter()
            .map(|&(start, len)| start..start + len)
            .collect();
        let link = self.transfer.as_ref().ok_or("no NIXL transport")?;
        let mut guard = link.lock().map_err(|_| "transfer failed")?;
        // UCX runs on the calling thread. A CUDA context set by the model
        // thread does not follow either of the two independent copy lanes.
        self.models[source]
            .cuda
            .with_current(|| guard.copy(source, &spans))
            .unwrap_or_else(|e| fatal(e));
        self.counters[2 + source].fetch_add(spans.len() as u64, Relaxed);
        Ok(())
    }

    #[cfg(not(feature = "nixl"))]
    fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<(), String> {
        Err("no NIXL transport".into())
    }

    fn tier(&self, restore: bool, pages: &[(usize, usize)]) -> Result<(), String> {
        let tier = self.tier.as_ref().ok_or("no host pool")?;
        // SAFETY: the Rattle host spills only fully written pages and holds
        // source pins and exclusive destination grants through completion.
        unsafe { tier.copy(restore, pages) }.map_err(|e| e.to_string())?;
        self.counters[4 + usize::from(restore)].fetch_add(pages.len() as u64, Relaxed);
        Ok(())
    }

    fn peer_format(&self) -> u64 {
        if self.staging.is_some() { 2 } else { 0 }
    }

    fn peer_size(&self) -> usize {
        self.staging.as_ref().map_or(0, Staging::peer_size)
    }

    fn read_kv(&self, ranges: &[(usize, usize)]) -> Result<Vec<u8>, String> {
        let stage = self.staging.as_ref().ok_or("no KV staging lane")?;
        // SAFETY: the host pins initialized source slots until transfer completion.
        let bytes = unsafe { stage.read_kv(ranges) }.map_err(|e| e.to_string())?;
        self.counters[7].fetch_add(bytes.len() as u64, Relaxed);
        Ok(bytes)
    }

    fn write_kv(&self, ranges: &[(usize, usize)], bytes: &[u8]) -> Result<(), String> {
        let stage = self.staging.as_ref().ok_or("no KV staging lane")?;
        // SAFETY: the paired session checks the layout and identical grants.
        // The host holds unpublished destinations exclusively through completion.
        unsafe { stage.write_kv(ranges, bytes) }.map_err(|e| e.to_string())?;
        self.counters[8].fetch_add(bytes.len() as u64, Relaxed);
        Ok(())
    }

    fn peer_export(&self, slot: usize) -> Result<Vec<u8>, String> {
        self.tier
            .as_ref()
            .ok_or("no host pool")?
            .peer_export(slot)
            .map_err(|e| e.to_string())
    }

    fn peer_import(&self, slot: usize, bytes: &[u8]) -> Result<(), String> {
        self.tier
            .as_ref()
            .ok_or("no host pool")?
            .peer_import(slot, bytes)
            .map_err(|e| e.to_string())
    }

    fn clear(&self, ranges: &[(usize, usize)]) -> Result<(), String> {
        let model = self.models[0];
        // SAFETY: the spec lane owns the staged suffix until final cleanup.
        unsafe { model.cuda.clear(model.stream, &model.planes, ranges) }
            .map_err(|e| e.to_string())?;
        self.counters[6].fetch_add(ranges.iter().map(|&(_, n)| n as u64).sum(), Relaxed);
        Ok(())
    }

    fn eos(&self, token: u32) -> bool {
        matches!(token, 151643 | 151645)
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        #[cfg(feature = "nixl")]
        if let Some(transfer) = self.transfer.take() {
            self.models[0].cuda.with_current(|| drop(transfer));
        }
        let [
            forward,
            decode,
            pd,
            dp,
            spill,
            restore,
            scrub,
            read,
            written,
        ] = self.counters.each_ref().map(|c| c.load(Relaxed));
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
