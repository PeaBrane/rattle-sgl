//! Trusted model ABI. One process owns one incarnation with one forward
//! lane per GPU. Physical addresses stay on this side of the device link.
use crate::pack::Batch;
use pyo3::{prelude::*, types::PyByteArray};
use sgl_cuda::{Cuda, Event, Plane, Staging, Tier};
use sgl_device::{Backend, CPU_PAGES, Dispatch, Layout, Mode, Pending, Row, VOCAB};
use std::sync::Arc;
#[cfg(feature = "nixl")]
use std::sync::Mutex;
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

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

fn predictions(output: Py<PyAny>, count: usize) -> Result<Vec<u32>, String> {
    let tokens: Vec<u32> = python(|py| output.call_method0(py, "tolist")?.extract(py))?;
    if tokens.len() != count || tokens.iter().any(|&t| t >= VOCAB) {
        return Err("invalid model predictions".into());
    }
    Ok(tokens)
}

#[derive(Default)]
struct Pipeline {
    busy: [AtomicBool; 2],
    completed: AtomicU64,
}

impl Pipeline {
    fn acquire(self: &Arc<Self>) -> Result<Bank, String> {
        let index = self
            .busy
            .iter()
            .position(|b| b.compare_exchange(false, true, Acquire, Relaxed).is_ok())
            .ok_or("no free attention plan")?;
        Ok(Bank {
            pipeline: self.clone(),
            index,
        })
    }
}

struct Bank {
    pipeline: Arc<Pipeline>,
    index: usize,
}

impl Drop for Bank {
    fn drop(&mut self) {
        self.pipeline.busy[self.index].store(false, Release);
    }
}

struct Submission {
    // Fields drop in order. Even an abandoned reply waits before releasing
    // packed metadata, the pinned prediction tensor or the plan bank.
    event: Event,
    _input: Py<PyByteArray>,
    output: Py<PyAny>,
    bank: Bank,
    count: usize,
}

impl Pending for Submission {
    fn wait(self: Box<Self>) -> Result<Vec<u32>, String> {
        self.event.wait();
        let result = predictions(self.output, self.count)?;
        self.bank
            .pipeline
            .completed
            .fetch_add(self.count as u64, Relaxed);
        Ok(result)
    }
}

type Plugin = (Py<PyAny>, u64, usize, u32, Vec<(u64, usize)>);
const PIPELINE_ABI: &str = "qwen-pipeline-v1";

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

    fn issue(
        &self,
        batch: &Batch,
        bank: Option<usize>,
        graph_bucket: Option<usize>,
    ) -> (Py<PyByteArray>, PyResult<Py<PyAny>>) {
        Python::with_gil(|py| {
            let input = PyByteArray::new(py, &batch.bytes);
            let sizes = batch.sizes.to_vec();
            let output = match bank {
                None => self.python.call_method1(py, "launch", (&input, sizes)),
                Some(index) => {
                    self.python
                        .call_method1(py, "launch", (&input, sizes, index, graph_bucket))
                }
            };
            (input.unbind(), output)
        })
    }

    fn fence(&self) {
        // SAFETY: the plugin joins all producers to its stable explicit
        // stream, including on partial launch. The caller retains all owners.
        unsafe { self.cuda.fence(self.stream) }.unwrap_or_else(|e| fatal(e));
    }

    fn launch(
        &self,
        rows: &[Row],
        widths: &[usize],
        bank: Option<usize>,
    ) -> Result<Vec<u32>, String> {
        let batch = Batch::new(self.layout, rows, widths, self.context, VOCAB)?;
        let (_input, pending) = self.issue(&batch, bank, None);
        self.fence();
        predictions(pending.map_err(|e| e.to_string())?, batch.sizes[5])
    }

    fn warm(&self, mode: Mode, bank: Option<usize>) -> Result<(), String> {
        let row = Row {
            rid: 1,
            ticket: 1,
            start: 0,
            pages: (0..3usize.div_ceil(self.layout.width)).collect(),
            tokens: vec![100, 101, 102],
        };
        self.launch(&[row], &[if mode == Mode::Spec { 2 } else { 0 }], bank)?;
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
                self.launch(&rows, &vec![0; rows.len()], bank)?;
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
    pipeline: Option<Arc<Pipeline>>,
    counters: [AtomicU64; 9],
}

pub fn start(path: &str, mode: Mode, layout: Layout) -> Result<Box<dyn Backend>, String> {
    build(path, mode, layout, None)
}

pub fn start_pipeline(path: &str, layout: Layout) -> Result<Box<dyn Backend>, String> {
    build(path, Mode::Compute, layout, Some(Arc::default()))
}

fn build(
    path: &str,
    mode: Mode,
    layout: Layout,
    pipeline: Option<Arc<Pipeline>>,
) -> Result<Box<dyn Backend>, String> {
    let mut models = Vec::new();
    for device in 0..if mode == Mode::Pd { 2 } else { 1 } {
        let model = Model::load(path, device, layout)?;
        if let Some(plans) = &pipeline {
            let ready = Python::with_gil(|py| {
                model
                    .python
                    .call_method1(py, "prepare_pipeline", (layout.limit,))
            });
            model.fence();
            let abi: String = python(|py| ready?.extract(py))?;
            if abi != PIPELINE_ABI {
                return Err("unsupported Qwen pipeline ABI".into());
            }
            for bank in 0..plans.busy.len() {
                model.warm(mode, Some(bank))?;
            }
        } else {
            model.warm(mode, None)?;
        }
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
        pipeline,
        counters: Default::default(),
    }))
}

impl Backend for Worker {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        if self.pipeline.is_some() {
            return Err("pipeline requires an authorized plan".into());
        }
        let result = self.models[device].launch(rows, widths, None)?;
        self.counters[device].fetch_add(rows.len() as u64, Relaxed);
        Ok(result)
    }

    fn submit_forward(&self, plan: &Dispatch) -> Result<Box<dyn Pending>, String> {
        let bank = self
            .pipeline
            .as_ref()
            .ok_or("pipeline disabled")?
            .acquire()?;
        let model = self.models[0];
        let batch = Batch::pipeline(model.layout, plan, model.context, VOCAB)?;
        let (input, result) = model.issue(&batch, Some(bank.index), Some(plan.graph_bucket()));
        let output = result.map_err(|e| {
            // A Python exception may follow a partial enqueue. Keep even
            // its traceback alive and fence outside the GIL before reporting.
            model.fence();
            e.to_string()
        })?;
        // SAFETY: launch joins the pinned output copy to the model's one
        // stream. Submission holds every per-call owner through the event.
        let event = unsafe { model.cuda.defer(model.stream) }.unwrap_or_else(|e| fatal(e));
        Ok(Box::new(Submission {
            event,
            _input: input,
            output,
            bank,
            count: plan.rows().len(),
        }))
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
        let forward = forward
            + self
                .pipeline
                .as_ref()
                .map_or(0, |p| p.completed.load(Relaxed));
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

#[test]
fn banks_are_reused_only_after_their_individual_release() {
    let pipeline = Arc::new(Pipeline::default());
    let first = pipeline.acquire().unwrap();
    let second = pipeline.acquire().unwrap();
    assert_ne!(first.index, second.index);
    assert!(pipeline.acquire().is_err());
    let available = second.index;
    std::thread::spawn(move || drop(second)).join().unwrap();
    let replacement = pipeline.acquire().unwrap();
    assert_eq!(replacement.index, available);
    assert!(pipeline.acquire().is_err());
    drop(first);
    assert_ne!(pipeline.acquire().unwrap().index, replacement.index);
}
