use super::{
    Batch, EPS, HIDDEN, KV, KV_HEADS, LAYERS, Layout, MLP, Q, Q_HEADS, Row, SOURCE, THETA, VOCAB,
    driver::{
        Arg::{self, F32, I32, Ptr},
        Buffer, Device, Graph, Predictions, Staging,
    },
    pack,
    weights::Weights,
};
use std::sync::Arc;

pub(super) struct Submission {
    // The event must drain before a growing prefill can release old buffers.
    predictions: Predictions,
    _scratch: Arc<Workspace>,
}

impl Submission {
    pub(super) fn wait(self) -> Result<Vec<u32>, String> {
        let tokens = self.predictions.wait();
        if tokens.iter().any(|&token| token >= VOCAB) {
            return Err("invalid native prediction or nonfinite logits".into());
        }
        Ok(tokens)
    }
}

// Graphs reference only decode, weights and KV. Drop them first. A larger
// prefill can replace its scratch space without invalidating any replay.
pub(super) struct Model {
    graphs: Vec<(Graph, Work)>,
    decode: Arc<Workspace>,
    prefill: Arc<Workspace>,
    staging: Staging,
    cache: Vec<(Buffer, Buffer)>,
    weights: Weights,
    layout: Layout,
    device: Device,
    stats: Stats,
}

#[derive(Default, Clone, Copy)]
struct Work {
    kernels: u64,
    gemms: u64,
}

#[derive(Default)]
struct Stats {
    work: Work,
    batches: u64,
    rows: u64,
    replays: u64,
}

struct Workspace {
    capacity: usize,
    input: Buffer,
    residual: Buffer,
    hidden: Buffer,
    qkv: Buffer,
    context: Buffer,
    gate_up: Buffer,
    activated: Buffer,
    selected: Buffer,
    logits: Buffer,
    predictions: Buffer,
}

fn input_bytes(layout: Layout, context: usize, tokens: usize) -> usize {
    let pages = layout.pages.min(context.div_ceil(layout.width));
    // Three token columns, two indptr arrays, page IDs (including shared
    // prefixes in every row), last-page lengths and one tail per row.
    4 * (3 * tokens + 2 + layout.limit * (4 + pages))
}

impl Workspace {
    fn new(device: &Device, layout: Layout, context: usize, n: usize) -> Result<Self, String> {
        let bf16 = |elements| device.alloc(2usize * elements);
        Ok(Self {
            capacity: n,
            input: device.alloc(input_bytes(layout, context, n))?,
            residual: bf16(n * HIDDEN)?,
            hidden: bf16(n * HIDDEN)?,
            qkv: bf16(n * (Q + 2 * KV))?,
            context: bf16(n * Q)?,
            gate_up: bf16(n * 2 * MLP)?,
            activated: bf16(n * MLP)?,
            selected: bf16(layout.limit * HIDDEN)?,
            logits: bf16(layout.limit * VOCAB as usize)?,
            predictions: device.alloc(layout.limit * 4)?,
        })
    }
}

impl Model {
    pub(super) fn load(path: &str, layout: Layout) -> Result<Self, String> {
        let device = Device::new(0, SOURCE)?;
        let weights = Weights::load(path, &device)?;
        let slots = layout.pages * layout.width;
        let mut cache = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let bytes = 2 * slots * KV;
            cache.push((device.alloc(bytes)?, device.alloc(bytes)?));
        }
        let decode = Workspace::new(&device, layout, weights.context, layout.limit)?;
        let prefill = Workspace::new(
            &device,
            layout,
            weights.context,
            slots.min(128 * layout.limit),
        )?;
        Ok(Self {
            graphs: Vec::new(),
            decode: Arc::new(decode),
            prefill: Arc::new(prefill),
            staging: device.staging(input_bytes(layout, weights.context, slots), layout.limit)?,
            cache,
            weights,
            layout,
            device,
            stats: Stats::default(),
        })
    }

    fn fence(&self) {
        if let Err(reason) = self.device.sync() {
            eprintln!("native device completion unconfirmed: {reason}");
            std::process::abort();
        }
    }

    pub(super) fn warm(&mut self) -> Result<(), String> {
        let count = self.layout.pages.min(self.layout.limit);
        let mut seed: Vec<_> = (0..count)
            .map(|i| Row {
                rid: i as u64 + 1,
                ticket: i as u64 + 1,
                start: 0,
                pages: vec![self.layout.pages - i - 1],
                tokens: vec![100 + i as u32; self.layout.width.min(3)],
            })
            .collect();
        let widths = vec![0; count];
        self.forward(&seed, &widths)?;
        for (i, row) in seed.iter_mut().enumerate() {
            row.start = (1 + i % 3).min(self.layout.width - 1);
            row.tokens = vec![200 + i as u32];
        }
        for n in 1..=count {
            let rows = &mut seed[..n];
            let widths = &widths[..n];
            let mut eager = self.forward(rows, widths)?;
            let batch = pack(self.layout, rows, widths, self.weights.context)?;
            let mut work = Work::default();
            // SAFETY: capture sees the warmed device allocations. All pointers
            // survive replay and destruction. Launches use this stream alone.
            let graph = unsafe {
                self.device.capture(|| {
                    work = self.run(&self.decode, &batch)?;
                    Ok(())
                })
            };
            self.fence();
            self.graphs.push((graph?, work));
            // Exercise changed metadata after capture. Poison the previous
            // result so a missing graph write cannot match by accident.
            rows.reverse();
            eager.reverse();
            self.device
                .upload(&self.decode.predictions, &vec![0xff; 4 * n])?;
            if self.forward(rows, widths)? != eager {
                return Err("native eager and graph warmup disagree".into());
            }
        }
        self.stats = Stats::default();
        eprintln!("native Qwen3-0.6B BF16 ready graphs={}", self.graphs.len());
        Ok(())
    }

    pub(super) fn forward(&mut self, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        let batch = pack(self.layout, rows, widths, self.weights.context)?;
        let bucket = if batch.sizes[0] == 3 * rows.len() {
            rows.len()
        } else {
            0
        };
        self.execute(batch, bucket)?.wait()
    }

    pub(super) fn pipeline(&mut self, plan: &sgl_device::Dispatch) -> Result<Submission, String> {
        let batch = Batch::pipeline(self.layout, plan, self.weights.context, VOCAB)?;
        self.execute(batch, plan.graph_bucket())
    }

    fn execute(&mut self, batch: Batch, bucket: usize) -> Result<Submission, String> {
        let tokens = batch.sizes[0] / 3;
        if tokens > self.prefill.capacity {
            self.prefill = Arc::new(Workspace::new(
                &self.device,
                self.layout,
                self.weights.context,
                tokens,
            )?);
        }
        let scratch = if bucket > 0 {
            &self.decode
        } else {
            &self.prefill
        };
        let graph = bucket.checked_sub(1).and_then(|i| self.graphs.get(i));
        // One stream orders input upload, kernels and result copy before
        // the next batch overwrites the same device scratch. The two pinned
        // host slots are independent and held until their events complete.
        let (predictions, work) = self.device.predict(
            &self.staging,
            &scratch.input,
            &batch.bytes,
            &scratch.predictions,
            batch.sizes[5],
            || match graph {
                Some((graph, work)) => {
                    self.device.replay(graph)?;
                    Ok(*work)
                }
                None => self.run(scratch, &batch),
            },
        )?;
        self.stats.batches += 1;
        self.stats.rows += batch.sizes[5] as u64;
        self.stats.replays += u64::from(graph.is_some());
        self.stats.work.kernels += work.kernels;
        self.stats.work.gemms += work.gemms;
        Ok(Submission {
            predictions,
            _scratch: scratch.clone(),
        })
    }

    fn run(&self, s: &Workspace, batch: &Batch) -> Result<Work, String> {
        let [inputs, qo, kv, indices, last, rows] = batch.sizes;
        let n = inputs / 3;
        let mut work = Work::default();
        let mut kernel =
            |name: &str, x: usize, y: usize, block: u32, args: &[Arg]| -> Result<(), String> {
                // SAFETY: argument order, scalar types and grid/block dimensions
                // match kernels.cu. Packing bounds all token, slot and page indices.
                // All tensor allocations outlive stream completion and graph use.
                unsafe {
                    self.device
                        .launch(name, [x as u32, y as u32, 1], [block, 1, 1], args)?;
                }
                work.kernels += 1;
                Ok(())
            };
        let mut linear = |x, w, y, m, k, p| -> Result<(), String> {
            self.device.linear(x, w, y, m, k, p)?;
            work.gemms += 1;
            Ok(())
        };
        let ptr = |b: &Buffer| Ptr(b.addr());
        let column = |word: usize| s.input.at(word * 4).map(Ptr);
        let norm = |weight, add| {
            [
                ptr(&s.hidden),
                ptr(&s.residual),
                ptr(weight),
                F32(EPS as f32),
                I32(add),
            ]
        };
        kernel(
            "embed",
            n,
            1,
            256,
            &[ptr(&s.input), ptr(&self.weights.embed), ptr(&s.residual)],
        )?;
        for (i, (layer, (key, value))) in self.weights.layers.iter().zip(&self.cache).enumerate() {
            kernel(
                "add_norm",
                n,
                1,
                256,
                &norm(&layer.input_norm, i32::from(i != 0)),
            )?;
            linear(&s.hidden, &layer.qkv, &s.qkv, n, HIDDEN, Q + 2 * KV)?;
            kernel(
                "qk_rope_store",
                n,
                Q_HEADS + KV_HEADS,
                64,
                &[
                    ptr(&s.qkv),
                    ptr(&layer.q_norm),
                    ptr(&layer.k_norm),
                    column(n)?,
                    column(2 * n)?,
                    ptr(key),
                    ptr(value),
                    F32(EPS as f32),
                    F32(THETA as f32),
                ],
            )?;
            kernel(
                "paged_attention",
                n,
                Q_HEADS,
                128,
                &[
                    ptr(&s.qkv),
                    ptr(key),
                    ptr(value),
                    column(n)?,
                    column(inputs)?,
                    column(inputs + qo)?,
                    column(inputs + qo + kv)?,
                    ptr(&s.context),
                    I32(self.layout.width as i32),
                    I32(rows as i32),
                ],
            )?;
            linear(&s.context, &layer.o, &s.hidden, n, Q, HIDDEN)?;
            kernel("add_norm", n, 1, 256, &norm(&layer.post_norm, 1))?;
            linear(&s.hidden, &layer.gate_up, &s.gate_up, n, HIDDEN, 2 * MLP)?;
            kernel(
                "silu_mul",
                n,
                1,
                256,
                &[ptr(&s.gate_up), ptr(&s.activated), I32(MLP as i32)],
            )?;
            linear(&s.activated, &layer.down, &s.hidden, n, MLP, HIDDEN)?;
        }
        kernel("add_norm", n, 1, 256, &norm(&self.weights.norm, 1))?;
        // The tail offset varies as the page tables grow. Decode graph
        // replays use only fixed-offset columns and already have one tail
        // per row in the correct order, so skip the gather entirely.
        let selected = if n == rows {
            &s.hidden
        } else {
            let tails = column(inputs + qo + kv + indices + last)?;
            kernel(
                "gather",
                rows,
                1,
                256,
                &[ptr(&s.hidden), tails, ptr(&s.selected)],
            )?;
            &s.selected
        };
        linear(
            selected,
            &self.weights.embed,
            &s.logits,
            rows,
            HIDDEN,
            VOCAB as usize,
        )?;
        kernel(
            "greedy",
            rows,
            1,
            256,
            &[ptr(&s.logits), ptr(&s.predictions), I32(VOCAB as i32)],
        )?;
        Ok(work)
    }

    pub(super) fn report(&self) {
        let Stats {
            work: Work { kernels, gemms },
            batches,
            rows,
            replays,
        } = self.stats;
        // Logical calls in submitted batches, counting the captured work on
        // each replay. cuBLAS may implement a GEMM with several CUDA kernels.
        eprintln!(
            "native receipts batches={batches} kernels={kernels} gemms={gemms} captures={} replays={replays}",
            self.graphs.len()
        );
        eprintln!("device receipts forward={rows} decode=0 pd=0 dp=0 spill=0 restore=0 scrub=0");
    }
}

#[test]
fn decode_storage_includes_repeated_page_tables() {
    let layout = Layout {
        pages: 6,
        width: 4,
        limit: 2,
    };
    let rows = [0, 1].map(|page| Row {
        rid: page + 1,
        ticket: page + 1,
        start: 16,
        pages: vec![5, 3, 4, 2, page as usize],
        tokens: vec![42],
    });
    let batch = pack(layout, &rows, &[0, 0], 17).unwrap();
    // Four shared pages occur twice in attention's index tensor. The final
    // two pages are private, so both writes can proceed in one replay.
    assert_eq!(batch.sizes[3], 10);
    assert_eq!(batch.bytes.len(), input_bytes(layout, 17, 2));
}
