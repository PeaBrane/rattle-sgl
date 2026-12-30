//! Synthetic TP1 paged GQA and five-layer gated DeltaNet parity probe.
//! Fixture tensors arrive once. The executor owns all KV, convolution and
//! recurrent state. Only diagnostic readbacks and predictions go to the oracle.
use super::driver::{Arg, Arg::*, Buffer, Device};
use super::{SOURCE, check_pages};
use crate::pack::Batch;
use serde_json::{Value, json};
use sgl_device::{Layout, Row};
use std::collections::BTreeMap;
use std::io::{self, BufRead, Read, Write};

type Result<T> = std::result::Result<T, String>;
type Outputs = BTreeMap<String, Vec<u8>>;
const H: usize = 1024;
const FF: usize = 3584;
const CH: usize = 16 * 128;
const VOCAB: usize = 248320;
const DELTA: &str = "Qwen/Qwen3.5-0.8B";
const CONV_BYTES: usize = 3 * CH * 3 * 2;
const STATE_BYTES: usize = CH * 128 * 4;

#[derive(Clone, Copy)]
struct Geometry {
    hidden: usize,
    heads: usize,
    keys: usize,
    dim: usize,
    rotary: usize,
    theta: f32,
    eps: f32,
    per_layer: bool,
    bias: bool,
    delta: bool,
}

impl Geometry {
    fn new(name: &str) -> Result<Self> {
        let (hidden, heads, keys, rotary, theta) = match name {
            "Qwen/Qwen3-30B-A3B" => (2048, 32, 4, 128, 1e6),
            "Qwen/Qwen3-235B-A22B" => (4096, 64, 4, 128, 1e6),
            "MiniMaxAI/MiniMax-M2.5" => (3072, 48, 8, 64, 5e6),
            "zai-org/GLM-4.7" => (5120, 96, 8, 64, 1e6),
            DELTA => (H, 8, 2, 64, 1e7),
            _ => return Err("unknown synthetic attention geometry".into()),
        };
        let bias = name == "zai-org/GLM-4.7";
        Ok(Self {
            hidden,
            heads,
            keys,
            rotary,
            theta,
            dim: if name == DELTA { 256 } else { 128 },
            eps: if bias { 1e-5 } else { 1e-6 },
            per_layer: name == "MiniMaxAI/MiniMax-M2.5",
            bias,
            delta: name == DELTA,
        })
    }

    fn layout(self) -> Layout {
        Layout {
            pages: if self.delta { 40 } else { 32 },
            width: 16,
            limit: 2,
        }
    }

    fn capacity(self) -> usize {
        self.layout().pages * self.layout().width
    }

    fn vocab(self) -> usize {
        if self.delta { VOCAB } else { 512 }
    }

    fn step(self) -> usize {
        if self.delta { 2 * self.dim } else { self.dim }
    }

    fn stride(self) -> usize {
        self.heads * self.step() + 2 * self.keys * self.dim
    }
}

struct Attention {
    qkv: Buffer,
    out: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    bias: Option<Buffer>,
    cache: Buffer,
}

struct Delta {
    qkv: Buffer,
    z: Buffer,
    a: Buffer,
    b: Buffer,
    conv: Buffer,
    log_a: Buffer,
    bias: Buffer,
    gamma: Buffer,
    out: Buffer,
}

struct Layer {
    delta: Option<Delta>,
    up: Buffer,
    down: Buffer,
}

struct State {
    conv: Buffer,
    memory: Buffer,
}

struct Capture {
    rid: u64,
    tokens: Vec<u32>,
    pages: Vec<usize>,
    layers: Vec<State>,
}

impl Capture {
    // A continuation can extend the unused suffix of a physical page. Any
    // overwrite of a live slot invalidates the whole joint snapshot.
    fn overwritten(&self, rows: &[Row], width: usize) -> bool {
        rows.iter().any(|row| {
            (row.start..row.start + row.tokens.len()).any(|p| {
                let page = row.pages[p / width];
                self.pages
                    .iter()
                    .position(|&old| old == page)
                    .is_some_and(|i| i * width + p % width < self.tokens.len())
            })
        })
    }
}

struct Plan<'a> {
    rows: Vec<Row>,
    prior: Vec<Option<&'a Capture>>,
    packed: Batch,
}

fn number(value: &Value) -> Result<u64> {
    value
        .as_u64()
        .ok_or_else(|| "invalid linear probe integer".into())
}

fn list<T: TryFrom<u64>>(value: &Value) -> Result<Vec<T>> {
    value
        .as_array()
        .ok_or("invalid linear probe array")?
        .iter()
        .map(|n| {
            number(n)?
                .try_into()
                .map_err(|_| "linear probe integer overflow".into())
        })
        .collect()
}

fn plan<'a>(
    g: Geometry,
    requests: &Value,
    saved: &'a BTreeMap<u64, Capture>,
    mut last: u64,
) -> Result<Plan<'a>> {
    let mut rows: Vec<Row> = Vec::new();
    let mut prior = Vec::new();
    for req in requests.as_array().ok_or("expected linear probe rows")? {
        let row = Row {
            rid: number(&req["rid"])?,
            ticket: number(&req["ticket"])?,
            start: number(&req["start"])? as usize,
            pages: list(&req["pages"])?,
            tokens: list(&req["tokens"])?,
        };
        if row.ticket <= last
            || row.rid == 0
            || row.tokens.len() > 128
            || rows.iter().any(|other| row.rid == other.rid)
        {
            return Err("invalid or stale linear probe row".into());
        }
        last = row.ticket;
        let prefix: Vec<u32> = list(&req["prefix"])?;
        let ticket = number(&req["prior"])?;
        let capture = if row.start == 0 && prefix.is_empty() && ticket == 0 {
            None
        } else {
            let c = saved.get(&ticket).ok_or("missing joint checkpoint")?;
            if c.tokens.len() != row.start
                || c.tokens != prefix
                || !row.pages.starts_with(&c.pages)
                || (row.rid != c.rid && !row.start.is_multiple_of(g.layout().width))
                || c.layers.len() != if g.delta { 4 } else { 0 }
            {
                return Err("incompatible joint checkpoint".into());
            }
            Some(c)
        };
        prior.push(capture);
        rows.push(row);
    }
    check_pages(g.layout(), &rows, g.capacity())?;
    let packed = Batch::new(
        g.layout(),
        &rows,
        &vec![0; rows.len()],
        g.capacity(),
        g.vocab() as u32,
    )?;
    Ok(Plan {
        rows,
        prior,
        packed,
    })
}

fn header(input: &mut impl BufRead) -> Result<Option<Value>> {
    let mut line = String::new();
    if input
        .take(65536)
        .read_line(&mut line)
        .map_err(|e| e.to_string())?
        == 0
    {
        return Ok(None);
    }
    if !line.ends_with('\n') {
        return Err("truncated or oversized linear probe header".into());
    }
    serde_json::from_str(&line)
        .map(Some)
        .map_err(|e| e.to_string())
}

fn tensor(
    input: &mut impl BufRead,
    device: &Device,
    name: &str,
    shape: &[usize],
    width: usize,
) -> Result<Buffer> {
    if header(input)? != Some(json!([name, shape, width])) {
        return Err(format!(
            "expected {name} {shape:?} with {width}-byte elements"
        ));
    }
    let mut bytes = vec![0; shape.iter().product::<usize>() * width];
    input
        .read_exact(&mut bytes)
        .map_err(|e| format!("{name}: {e}"))?;
    upload(device, &bytes)
}

fn upload(device: &Device, bytes: &[u8]) -> Result<Buffer> {
    let buf = device.alloc(bytes.len())?;
    device.upload(&buf, bytes)?;
    Ok(buf)
}

struct Model {
    g: Geometry,
    device: Device,
    embedding: Buffer,
    attention: Attention,
    layers: Vec<Layer>,
}

impl Model {
    fn load(g: Geometry, input: &mut impl BufRead) -> Result<Self> {
        let device = Device::new(0, &format!("{SOURCE}\n{}", include_str!("linear.cu")))?;
        let mut load = |name: &str, shape: &[usize]| tensor(input, &device, name, shape, 2);
        let embedding = load("embedding", &[g.vocab(), g.hidden])?;
        let attention = Attention {
            qkv: load("qkv", &[g.stride(), g.hidden])?,
            out: load("out", &[g.hidden, g.heads * g.dim])?,
            q_norm: load(
                "q_norm",
                &[if g.per_layer { g.heads * g.dim } else { g.dim }],
            )?,
            k_norm: load(
                "k_norm",
                &[if g.per_layer { g.keys * g.dim } else { g.dim }],
            )?,
            bias: if g.bias {
                Some(load("bias", &[g.stride()])?)
            } else {
                None
            },
            // All-ones BF16 words poison any unexpected cache read.
            cache: upload(&device, &vec![255; 4 * g.capacity() * g.keys * g.dim])?,
        };
        let mut layers = Vec::new();
        for i in 0..if g.delta { 5 } else { 0 } {
            let mut weight = |name: &str, shape: &[usize], width| {
                tensor(input, &device, &format!("{i}.{name}"), shape, width)
            };
            let delta = if i == 3 {
                None
            } else {
                Some(Delta {
                    qkv: weight("qkv", &[3 * CH, H], 2)?,
                    z: weight("z", &[CH, H], 2)?,
                    a: weight("a", &[16, H], 2)?,
                    b: weight("b", &[16, H], 2)?,
                    conv: weight("conv", &[3 * CH, 4], 2)?,
                    log_a: weight("log_a", &[16], 4)?,
                    bias: weight("bias", &[16], 4)?,
                    gamma: weight("gamma", &[128], 2)?,
                    out: weight("out", &[H, CH], 2)?,
                })
            };
            layers.push(Layer {
                delta,
                up: weight("up", &[2 * FF, H], 2)?,
                down: weight("down", &[H, FF], 2)?,
            });
        }
        Ok(Self {
            g,
            device,
            embedding,
            attention,
            layers,
        })
    }

    fn project(
        &self,
        x: &Buffer,
        w: &Buffer,
        n: usize,
        input: usize,
        output: usize,
    ) -> Result<Buffer> {
        let y = self.device.alloc(2 * n * output)?;
        self.device.linear(x, w, &y, n, input, output)?;
        Ok(y)
    }

    fn kernel(&self, name: &str, x: usize, y: usize, block: usize, args: &[Arg]) -> Result<()> {
        // SAFETY: private launch sites match linear.cu and kernels.cu, with
        // fixed geometry, checked batch indices and stream-fenced buffers.
        unsafe {
            self.device
                .launch(name, [x as u32, y as u32, 1], [block as u32, 1, 1], args)
        }
    }

    fn record(&self, out: &mut Outputs, name: &str, b: &Buffer, bytes: usize) -> Result<()> {
        let data = out.entry(name.to_owned()).or_default();
        let start = data.len();
        data.resize(start + bytes, 0);
        self.device.download(b, &mut data[start..])
    }

    fn attention(
        &self,
        x: &Buffer,
        packed: &Batch,
        metadata: &Buffer,
        out: &mut Outputs,
    ) -> Result<Buffer> {
        let [inputs, qo, kv, ..] = packed.sizes;
        let n = inputs / 3;
        let g = self.g;
        let w = &self.attention;
        let column = |word| metadata.at(4 * word).map(Ptr);
        let qkv = self.project(x, &w.qkv, n, g.hidden, g.stride())?;
        if let Some(bias) = &w.bias {
            self.kernel(
                "linear_bias",
                n,
                1,
                256,
                &[ptr(&qkv), ptr(bias), int(g.stride())],
            )?;
        }
        for (gain, heads, offset, step) in [
            (&w.q_norm, g.heads, 0, g.step()),
            (&w.k_norm, g.keys, g.heads * g.step(), g.dim),
        ] {
            let blocks = if g.per_layer { 1 } else { heads };
            self.kernel(
                "linear_qk",
                n,
                blocks,
                256,
                &[
                    ptr(&qkv),
                    ptr(gain),
                    int(g.stride()),
                    int(offset),
                    int(heads * g.dim / blocks),
                    int(step),
                    F32(g.eps),
                ],
            )?;
        }
        self.kernel(
            "linear_rope_store",
            n,
            g.heads + g.keys,
            g.dim,
            &[
                ptr(&qkv),
                ptr(&w.cache),
                column(n)?,
                column(2 * n)?,
                int(g.stride()),
                int(g.heads),
                int(g.keys),
                int(g.dim),
                int(g.rotary),
                F32(g.theta),
                int(g.step()),
                int(g.capacity()),
            ],
        )?;
        let size = n * g.heads * g.dim * 2;
        let context = self.device.alloc(size)?;
        let gated = g.delta.then(|| self.device.alloc(size)).transpose()?;
        self.kernel(
            "linear_attention",
            n,
            g.heads,
            g.dim,
            &[
                ptr(&qkv),
                ptr(&w.cache),
                column(n)?,
                column(inputs)?,
                column(inputs + qo)?,
                column(inputs + qo + kv)?,
                ptr(&context),
                gated.as_ref().map_or(Ptr(0), ptr),
                int(g.stride()),
                int(g.heads),
                int(g.keys),
                int(g.dim),
                int(g.step()),
                int(g.capacity()),
                int(g.layout().width),
            ],
        )?;
        self.record(out, "cache", &w.cache, 4 * g.capacity() * g.keys * g.dim)?;
        self.record(out, "context", &context, size)?;
        self.project(
            gated.as_ref().unwrap_or(&context),
            &w.out,
            n,
            g.heads * g.dim,
            g.hidden,
        )
    }

    fn delta(
        &self,
        x: &Buffer,
        plan: &Plan<'_>,
        index: usize,
        w: &Delta,
        captures: &mut [Capture],
        out: &mut Outputs,
    ) -> Result<Buffer> {
        let n = plan.packed.sizes[0] / 3;
        let raw = self.project(x, &w.qkv, n, H, 3 * CH)?;
        let a = self.project(x, &w.a, n, H, 16)?;
        let b = self.project(x, &w.b, n, H, 16)?;
        let z = self.project(x, &w.z, n, H, CH)?;
        let mixed = self.device.alloc(n * 3 * CH * 2)?;
        let y = self.device.alloc(n * CH * 2)?;
        let gated = self.device.alloc(n * CH * 2)?;
        let mut start = 0;
        for ((row, prior), next) in plan.rows.iter().zip(&plan.prior).zip(captures) {
            let count = row.tokens.len();
            let state = State {
                conv: self.device.alloc(CONV_BYTES)?,
                memory: self.device.alloc(STATE_BYTES)?,
            };
            let prev = prior.map(|c| &c.layers[next.layers.len()]);
            let offset = |buf: &Buffer, width| buf.at(2 * start * width).map(Ptr);
            self.kernel(
                "delta_conv",
                3 * CH / 256,
                1,
                256,
                &[
                    offset(&raw, 3 * CH)?,
                    ptr(&w.conv),
                    prev.map_or(Ptr(0), |s| ptr(&s.conv)),
                    ptr(&state.conv),
                    offset(&mixed, 3 * CH)?,
                    int(count),
                ],
            )?;
            self.kernel(
                "delta_rule",
                16,
                1,
                128,
                &[
                    offset(&mixed, 3 * CH)?,
                    offset(&a, 16)?,
                    offset(&b, 16)?,
                    ptr(&w.log_a),
                    ptr(&w.bias),
                    prev.map_or(Ptr(0), |s| ptr(&s.memory)),
                    ptr(&state.memory),
                    offset(&y, CH)?,
                    int(count),
                ],
            )?;
            self.record(out, &format!("{index}.conv"), &state.conv, CONV_BYTES)?;
            self.record(out, &format!("{index}.state"), &state.memory, STATE_BYTES)?;
            next.layers.push(state);
            start += count;
        }
        self.kernel(
            "delta_gate",
            n * 16,
            1,
            128,
            &[ptr(&y), ptr(&z), ptr(&w.gamma), ptr(&gated)],
        )?;
        self.record(out, &format!("{index}.delta"), &y, 2 * n * CH)?;
        self.record(out, &format!("{index}.gated"), &gated, 2 * n * CH)?;
        self.project(&gated, &w.out, n, CH, H)
    }

    fn run(
        &self,
        plan: &Plan<'_>,
        captures: &mut [Capture],
        out: &mut Outputs,
    ) -> Result<Vec<u32>> {
        let packed = &plan.packed;
        let n = packed.sizes[0] / 3;
        let rows = plan.rows.len();
        let metadata = upload(&self.device, &packed.bytes)?;
        let tails = Ptr(metadata.at(packed.bytes.len() - 4 * rows)?);
        let width = self.g.hidden;
        let x = self.device.alloc(n * width * 2)?;
        self.kernel(
            "linear_embed",
            n,
            1,
            256,
            &[ptr(&metadata), ptr(&self.embedding), ptr(&x), int(width)],
        )?;
        let (logits, choices, base) = if self.g.delta {
            let hidden = self.device.alloc(n * H * 2)?;
            let norm =
                |update| self.kernel("delta_norm", n, 1, 256, &[ptr(&x), update, ptr(&hidden)]);
            norm(Ptr(0))?;
            for (i, layer) in self.layers.iter().enumerate() {
                let update = match &layer.delta {
                    Some(w) => self.delta(&hidden, plan, i, w, captures, out)?,
                    None => self.attention(&hidden, packed, &metadata, out)?,
                };
                norm(ptr(&update))?;
                let up = self.project(&hidden, &layer.up, n, H, FF * 2)?;
                let active = self.device.alloc(2 * n * FF)?;
                self.kernel("silu_mul", n, 1, 256, &[ptr(&up), ptr(&active), int(FF)])?;
                let down = self.project(&active, &layer.down, n, FF, H)?;
                norm(ptr(&down))?;
            }
            let selected = self.device.alloc(2 * rows * H)?;
            self.kernel(
                "gather",
                rows,
                1,
                256,
                &[ptr(&hidden), tails, ptr(&selected)],
            )?;
            let logits = self.project(&selected, &self.embedding, rows, H, VOCAB)?;
            self.record(out, "logits", &logits, 2 * rows * VOCAB)?;
            (logits, VOCAB, 0)
        } else {
            let output = self.attention(&x, packed, &metadata, out)?;
            self.record(out, "output", &output, 2 * n * width)?;
            let selected = self.device.alloc(2 * rows * 256)?;
            self.kernel(
                "linear_proxy",
                rows,
                1,
                256,
                &[ptr(&output), tails, ptr(&selected), int(width)],
            )?;
            (selected, 256, 256)
        };
        let ids = self.device.alloc(4 * rows)?;
        self.kernel(
            "greedy",
            rows,
            1,
            256,
            &[ptr(&logits), ptr(&ids), int(choices)],
        )?;
        let mut bytes = vec![0; 4 * rows];
        self.device.download(&ids, &mut bytes)?;
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| {
                let id = u32::from_ne_bytes(word);
                if id as usize >= choices {
                    return Err("nonfinite linear probe prediction".into());
                }
                Ok(base + id)
            })
            .collect()
    }
}

fn int(n: usize) -> Arg {
    I32(n as i32)
}
fn ptr(buf: &Buffer) -> Arg {
    Ptr(buf.addr())
}

/// Header with a fixed geometry name, then one [name, shape, element bytes]
/// line and raw payload per weight, then a JSON row array per scheduler plan.
/// Each reply is a header with IDs and ordered diagnostic tensor byte lengths,
/// followed by those exact bytes. Closing stdin ends the bounded replay.
pub fn probe() -> Result<()> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let config = header(&mut input)?.ok_or("missing linear probe config")?;
    let g = Geometry::new(
        config["model"]
            .as_str()
            .ok_or("missing linear probe geometry")?,
    )?;
    let model = Model::load(g, &mut input)?;
    let mut saved = BTreeMap::new();
    let mut last = 0;
    while let Some(batch) = header(&mut input)? {
        let plan = plan(g, &batch, &saved, last)?;
        if saved.len() + plan.rows.len() > 32 {
            return Err("linear probe snapshot budget exceeded".into());
        }
        let mut captures: Vec<_> = plan
            .rows
            .iter()
            .zip(&plan.prior)
            .map(|(r, prev)| {
                let mut tokens = prev.map(|p| p.tokens.clone()).unwrap_or_default();
                tokens.extend_from_slice(&r.tokens);
                let pages = r.pages[..tokens.len().div_ceil(g.layout().width)].to_vec();
                Capture {
                    rid: r.rid,
                    tokens,
                    pages,
                    layers: Vec::new(),
                }
            })
            .collect();
        let mut out = Outputs::new();
        let ids = model.run(&plan, &mut captures, &mut out)?;
        let rows = plan.rows;
        saved.retain(|_, checkpoint| !checkpoint.overwritten(&rows, g.layout().width));
        for (row, capture) in rows.into_iter().zip(captures) {
            last = row.ticket;
            saved.insert(last, capture);
        }
        let sizes: Vec<_> = out.iter().map(|(name, data)| (name, data.len())).collect();
        writeln!(output, "{}", json!({"ids": ids, "tensors": sizes})).map_err(|e| e.to_string())?;
        for bytes in out.values() {
            output.write_all(bytes).map_err(|e| e.to_string())?;
        }
        output.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(ticket: u64, page: usize) -> Value {
        json!({"rid": ticket, "ticket": ticket, "prior": 1, "start":16, "prefix": vec![7u32; 16],
               "pages": [5, page], "tokens": [42]})
    }

    #[test]
    fn shared_prefix_fork_requires_exclusive_new_pages_and_complete_state() {
        let g = Geometry::new("Qwen/Qwen3-30B-A3B").unwrap();
        let saved = BTreeMap::from([(
            1,
            Capture {
                rid: 1,
                tokens: vec![7; 16],
                pages: vec![5],
                layers: vec![],
            },
        )]);
        let fork = json!([request(2, 1), request(3, 2)]);
        let accepted = plan(g, &fork, &saved, 1).unwrap();
        assert!(!saved[&1].overwritten(&accepted.rows, 16));
        let slots = accepted.packed.bytes[16..24].as_chunks::<4>().0;
        assert_eq!(slots, [16u32, 32].map(u32::to_ne_bytes));
        assert!(plan(Geometry::new(DELTA).unwrap(), &fork, &saved, 1).is_err());
        assert!(plan(g, &fork, &saved, 2).is_err());
        for (key, value) in [
            ("pages", json!([5, 1])),
            ("pages", json!([6, 2])),
            ("rid", json!(2)),
            ("prior", json!(0)),
            ("prefix", json!(vec![8; 16])),
            ("tokens", json!([512])),
        ] {
            let mut bad = fork.clone();
            bad[1][key] = value;
            assert!(plan(g, &bad, &saved, 1).is_err(), "accepted {key}");
        }
    }

    #[test]
    fn only_the_current_request_may_extend_its_partial_page() {
        let g = Geometry::new("MiniMaxAI/MiniMax-M2.5").unwrap();
        let saved = BTreeMap::from([(
            1,
            Capture {
                rid: 1,
                tokens: vec![7; 17],
                pages: vec![5, 2],
                layers: vec![],
            },
        )]);
        let mut append = json!([request(2, 2)]);
        append[0]["prefix"] = json!(vec![7; 17]);
        append[0]["start"] = json!(17);
        assert!(plan(g, &append, &saved, 1).is_err());
        append[0]["rid"] = json!(1);
        let batch = plan(g, &append, &saved, 1).unwrap();
        assert_eq!(batch.packed.bytes[8..12], 33u32.to_ne_bytes());
    }

    #[test]
    fn overwriting_an_older_prefix_invalidates_longer_snapshots() {
        let saved = Capture {
            rid: 1,
            tokens: vec![3; 20],
            pages: vec![5, 1],
            layers: vec![],
        };
        let mut row = Row {
            rid: 1,
            ticket: 2,
            start: 20,
            pages: vec![5, 1],
            tokens: vec![6],
        };
        assert!(!saved.overwritten(&[row.clone()], 16));
        row.start = 19;
        assert!(saved.overwritten(&[row.clone()], 16));
        row.start = 0;
        row.pages = vec![5];
        assert!(saved.overwritten(&[row], 16));
    }
}
