use super::{
    Batch, EPS, HIDDEN, KV, KV_HEADS, LAYERS, Layout, MLP, Q, Q_HEADS, Row, SOURCE, SPEC_WIDTH,
    THETA, VOCAB,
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

// Drop graphs before the weights and KV. Each graph pins its scratch even
// when a later prefill needs a larger allocation.
pub(super) struct Model {
    graphs: Vec<Captured>,
    verify: Vec<(Bucket, Captured)>,
    prefill: Arc<Workspace>,
    staging: Staging,
    cache: Vec<(Buffer, Buffer)>,
    weights: Weights,
    layout: Layout,
    pub(super) device: Device,
    stats: Stats,
}

struct Captured {
    graph: Graph,
    work: Work,
    scratch: Arc<Workspace>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bucket {
    Eager,
    Decode(usize),
    Verify { rows: usize, width: usize },
}

impl Bucket {
    fn select(batch: &Batch, widths: &[usize]) -> Self {
        let [inputs, _, _, _, rows, outputs] = batch.sizes;
        if inputs == 3 * rows {
            return Self::Decode(rows);
        }
        // Only an identity selection can skip the page-dependent tail
        // offset. Keep mixed widths and all longer prefills eager.
        let width = widths[0];
        if inputs == 3 * outputs && widths.iter().all(|&w| w == width) {
            return Self::Verify { rows, width };
        }
        Self::Eager
    }
}

fn verify_shapes(layout: Layout, context: usize) -> impl Iterator<Item = (usize, usize)> {
    // Warm short single-request drafts and full-width batches only.
    (1..=SPEC_WIDTH)
        .map(|width| (1, width))
        .chain((2..=layout.limit).map(|rows| (rows, SPEC_WIDTH)))
        .filter(move |&(rows, width)| {
            width < context && rows * (width + 1).div_ceil(layout.width) <= layout.pages
        })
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
    replays: u64,
    verify_batches: u64,
    verify_replays: u64,
}

struct Workspace {
    capacity: usize,
    outputs: usize,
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

fn input_bytes(layout: Layout, context: usize, tokens: usize, outputs: usize) -> usize {
    let pages = layout.pages.min(context.div_ceil(layout.width));
    // Three token columns, two indptr arrays, page IDs (including shared
    // prefixes in every row), last-page lengths and one tail per prediction.
    4 * (3 * tokens + 2 + layout.limit * (3 + pages) + outputs)
}

impl Workspace {
    fn new(
        device: &Device,
        layout: Layout,
        context: usize,
        n: usize,
        outputs: usize,
    ) -> Result<Self, String> {
        let bf16 = |elements| device.alloc(2usize * elements);
        Ok(Self {
            capacity: n,
            outputs,
            input: device.alloc(input_bytes(layout, context, n, outputs))?,
            residual: bf16(n * HIDDEN)?,
            hidden: bf16(n * HIDDEN)?,
            qkv: bf16(n * (Q + 2 * KV))?,
            context: bf16(n * Q)?,
            gate_up: bf16(n * 2 * MLP)?,
            activated: bf16(n * MLP)?,
            selected: bf16(outputs * HIDDEN)?,
            logits: bf16(outputs * VOCAB as usize)?,
            predictions: device.alloc(outputs * 4)?,
        })
    }
}

impl Model {
    pub(super) fn load(path: &str, device_index: usize, layout: Layout) -> Result<Self, String> {
        let device = Device::new(device_index, SOURCE)?;
        let weights = Weights::load(path, &device)?;
        let slots = layout.pages * layout.width;
        let mut cache = Vec::with_capacity(LAYERS);
        for _ in 0..LAYERS {
            let bytes = 2 * slots * KV;
            cache.push((device.alloc(bytes)?, device.alloc(bytes)?));
        }
        let prefill = Workspace::new(
            &device,
            layout,
            weights.context,
            slots.min(128 * layout.limit),
            layout.limit,
        )?;
        let outputs = layout.limit * (SPEC_WIDTH + 1);
        Ok(Self {
            graphs: Vec::new(),
            verify: Vec::new(),
            prefill: Arc::new(prefill),
            staging: device.staging(
                input_bytes(layout, weights.context, slots, outputs),
                outputs,
            )?,
            cache,
            weights,
            layout,
            device,
            stats: Stats::default(),
        })
    }

    pub(super) fn planes(&self) -> Vec<sgl_cuda::Plane> {
        let slot_bytes = 2 * KV;
        self.cache
            .iter()
            .flat_map(|(key, value)| [key, value])
            .map(|buffer| sgl_cuda::Plane {
                address: buffer.addr(),
                bytes: self.layout.pages * self.layout.width * slot_bytes,
                slot_bytes,
                device: self.device.ordinal(),
            })
            .collect()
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
            self.warm_graph(&mut seed[..n], &widths[..n])?;
        }
        self.stats = Stats::default();
        eprintln!("native Qwen3-0.6B BF16 ready graphs={}", self.graphs.len());
        Ok(())
    }

    pub(super) fn warm_spec(&mut self) -> Result<(), String> {
        let outputs = self.layout.limit * (SPEC_WIDTH + 1);
        self.prefill = Arc::new(Workspace::new(
            &self.device,
            self.layout,
            self.weights.context,
            self.prefill.capacity,
            outputs,
        )?);
        for (count, width) in verify_shapes(self.layout, self.weights.context) {
            let pages = (width + 1).div_ceil(self.layout.width);
            let mut rows: Vec<_> = (0..count)
                .map(|i| Row {
                    rid: i as u64 + 1,
                    ticket: i as u64 + 1,
                    start: 0,
                    pages: (i * pages..(i + 1) * pages).collect(),
                    tokens: (0..=width).map(|j| (300 + 10 * i + j) as u32).collect(),
                })
                .collect();
            self.warm_graph(&mut rows, &vec![width; count])?;
        }
        self.stats = Stats::default();
        Ok(())
    }

    fn warm_graph(&mut self, rows: &mut [Row], widths: &[usize]) -> Result<(), String> {
        let eager = self.forward(rows, widths)?;
        let batch = pack(self.layout, rows, widths, self.weights.context)?;
        let bucket = Bucket::select(&batch, widths);
        if bucket == Bucket::Eager {
            return Err("invalid native graph shape".into());
        }
        let scratch = self.prefill.clone();
        let mut work = Work::default();
        // SAFETY: Captured owns this warmed scratch for every replay. Only
        // fixed-offset columns are referenced and launches use one stream.
        let graph = unsafe {
            self.device.capture(|| {
                work = self.run(&scratch, &batch)?;
                Ok(())
            })
        };
        self.fence();
        let captured = Captured {
            graph: graph?,
            work,
            scratch,
        };
        // Exercise changed metadata and poison every output. Reverse row
        // groups without reversing the causal predictions within each row.
        rows.reverse();
        let expected: Vec<_> = eager
            .chunks_exact(widths[0] + 1)
            .rev()
            .flatten()
            .copied()
            .collect();
        self.device
            .upload(&captured.scratch.predictions, &vec![0xff; 4 * eager.len()])?;
        match bucket {
            Bucket::Decode(_) => self.graphs.push(captured),
            Bucket::Verify { .. } => self.verify.push((bucket, captured)),
            Bucket::Eager => unreachable!(),
        }
        if self.forward(rows, widths)? != expected {
            return Err("native eager and graph warmup disagree".into());
        }
        Ok(())
    }

    pub(super) fn forward(&mut self, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>, String> {
        let batch = pack(self.layout, rows, widths, self.weights.context)?;
        let bucket = Bucket::select(&batch, widths);
        self.execute(batch, bucket)?.wait()
    }

    pub(super) fn pipeline(&mut self, plan: &sgl_device::Dispatch) -> Result<Submission, String> {
        let batch = Batch::pipeline(self.layout, plan, self.weights.context, VOCAB)?;
        let bucket = match plan.graph_bucket() {
            0 => Bucket::Eager,
            n if n <= self.graphs.len() => Bucket::Decode(n),
            _ => return Err("pipeline requested an unwarmed graph".into()),
        };
        self.execute(batch, bucket)
    }

    fn execute(&mut self, batch: Batch, bucket: Bucket) -> Result<Submission, String> {
        let tokens = batch.sizes[0] / 3;
        let outputs = batch.sizes[5];
        if outputs > self.prefill.outputs {
            return Err("too many native predictions".into());
        }
        if tokens > self.prefill.capacity {
            self.prefill = Arc::new(Workspace::new(
                &self.device,
                self.layout,
                self.weights.context,
                tokens,
                self.prefill.outputs,
            )?);
        }
        let graph = match bucket {
            Bucket::Decode(n) => self.graphs.get(n - 1),
            Bucket::Verify { .. } => self
                .verify
                .iter()
                .find_map(|(key, graph)| (*key == bucket).then_some(graph)),
            Bucket::Eager => None,
        };
        let scratch = graph.map_or(&self.prefill, |captured| &captured.scratch);
        // One stream orders input upload, kernels and result copy before
        // the next batch overwrites the same device scratch. The two pinned
        // host slots are independent and held until their events complete.
        let (predictions, work) = self.device.predict(
            &self.staging,
            &scratch.input,
            &batch.bytes,
            &scratch.predictions,
            outputs,
            || match graph {
                Some(captured) => {
                    self.device.replay(&captured.graph)?;
                    Ok(captured.work)
                }
                None => self.run(scratch, &batch),
            },
        )?;
        self.stats.batches += 1;
        self.stats.replays += u64::from(graph.is_some());
        if outputs > batch.sizes[4] {
            self.stats.verify_batches += 1;
            self.stats.verify_replays += u64::from(graph.is_some());
        }
        self.stats.work.kernels += work.kernels;
        self.stats.work.gemms += work.gemms;
        Ok(Submission {
            predictions,
            _scratch: scratch.clone(),
        })
    }

    fn run(&self, s: &Workspace, batch: &Batch) -> Result<Work, String> {
        let [inputs, qo, kv, indices, rows, outputs] = batch.sizes;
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
        // Each row selects a suffix in order. Selecting every input makes
        // the gather an identity regardless of the changing page tables.
        let selected = if n == outputs {
            &s.hidden
        } else {
            let tails = column(inputs + qo + kv + indices + rows)?;
            kernel(
                "gather",
                outputs,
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
            outputs,
            HIDDEN,
            VOCAB as usize,
        )?;
        kernel(
            "greedy",
            outputs,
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
            replays,
            verify_batches,
            verify_replays,
        } = self.stats;
        // Logical calls in submitted batches, counting the captured work on
        // each replay. cuBLAS may implement a GEMM with several CUDA kernels.
        let verify_captures = self.verify.len();
        let captures = self.graphs.len() + verify_captures;
        eprintln!(
            "native receipts batches={batches} kernels={kernels} gemms={gemms} captures={captures} replays={replays} verify_batches={verify_batches} verify_captures={verify_captures} verify_replays={verify_replays}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(batch.bytes.len(), input_bytes(layout, 17, 2, 2));
    }

    fn row(page: usize, n: usize) -> Row {
        Row {
            rid: page as u64 + 1,
            ticket: page as u64 + 1,
            start: 0,
            pages: vec![page],
            tokens: vec![42; n],
        }
    }

    fn tails(batch: &Batch) -> Vec<u32> {
        batch.bytes[batch.bytes.len() - 4 * batch.sizes[5]..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| u32::from_ne_bytes(word))
            .collect()
    }

    #[test]
    fn full_width_replay_survives_shared_page_table_growth() {
        let layout = Layout {
            pages: 10,
            width: 16,
            limit: 8,
        };
        let mut rows: Vec<_> = (0..8).map(|page| row(page, 5)).collect();
        let widths = [4; 8];
        let short = pack(layout, &rows, &widths, 37).unwrap();
        for (page, row) in rows.iter_mut().enumerate() {
            row.start = 32;
            row.pages = vec![9, 8, page];
        }
        let shared = pack(layout, &rows, &widths, 37).unwrap();
        assert_eq!(short.sizes[3], 8);
        assert_eq!(shared.sizes, [120, 9, 9, 24, 8, 40]);
        assert_eq!(shared.bytes.len(), input_bytes(layout, 37, 40, 40));
        assert_eq!(tails(&shared), (0..40).collect::<Vec<_>>());
        let key = Bucket::Verify { rows: 8, width: 4 };
        assert_eq!(Bucket::select(&short, &widths), key);
        assert_eq!(Bucket::select(&shared, &widths), key);
        assert!(verify_shapes(layout, 37).any(|shape| shape == (8, 4)));
    }

    #[test]
    fn equal_dimensions_cannot_confuse_decode_mixed_or_partial_tails() {
        let layout = Layout {
            pages: 2,
            width: 16,
            limit: 2,
        };
        let bucket = |rows: &[Row], widths: &[usize]| {
            let batch = pack(layout, rows, widths, 16).unwrap();
            Bucket::select(&batch, widths)
        };
        assert_eq!(bucket(&[row(0, 1), row(1, 1)], &[0, 0]), Bucket::Decode(2));
        assert_eq!(
            bucket(&[row(0, 2)], &[1]),
            Bucket::Verify { rows: 1, width: 1 }
        );
        assert_eq!(bucket(&[row(0, 5), row(1, 1)], &[4, 0]), Bucket::Eager);
        assert_eq!(bucket(&[row(0, 2), row(1, 4)], &[1, 3]), Bucket::Eager);

        // Five predictions, like a single full draft, but six inputs. The
        // first row contributes just its last two causal predictions.
        let mixed = pack(layout, &[row(0, 3), row(1, 3)], &[1, 2], 16).unwrap();
        assert_eq!(Bucket::select(&mixed, &[1, 2]), Bucket::Eager);
        assert_eq!(tails(&mixed), [1, 2, 3, 4, 5]);
        assert_eq!(bucket(&[row(0, 6)], &[4]), Bucket::Eager);
    }

    #[test]
    fn warmup_never_requires_unavailable_pages_or_context() {
        let layout = Layout {
            pages: 3,
            width: 2,
            limit: 8,
        };
        assert_eq!(
            verify_shapes(layout, 3).collect::<Vec<_>>(),
            [(1, 1), (1, 2)]
        );
        assert_eq!(verify_shapes(layout, 16).last(), Some((1, 4)));
    }
}
