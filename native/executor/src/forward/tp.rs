//! Two local CUDA ranks for the synthetic M*EME fixture. One host permit
//! authorizes both shards of one operation and exactly one NCCL group.
use super::driver::{
    Arg::{self, F32, I32, Ptr},
    Buffer, Device,
};
use crate::rank::Team;
use sgl_device::{Layout, Row};
use std::ffi::{c_char, c_void};
use std::path::PathBuf;
use std::ptr::null_mut;

pub(crate) const SOURCE: &str = concat!(
    include_str!("nemo.cu"),
    "\n",
    include_str!("nemo_moe.cu"),
    "\n",
    include_str!("tp.cu")
);
type Result<T> = std::result::Result<T, String>;
type Handle = *mut c_void;
type Input = *const c_void;
type Group = unsafe extern "C" fn() -> i32;
type Reduce = unsafe extern "C" fn(Input, Handle, usize, i32, i32, Handle, Handle) -> i32;
type Gather = unsafe extern "C" fn(Input, Handle, usize, i32, Handle, Handle) -> i32;
type SendFn = unsafe extern "C" fn(Input, usize, i32, i32, Handle, Handle) -> i32;
type RecvFn = unsafe extern "C" fn(Handle, usize, i32, i32, Handle, Handle) -> i32;
const BF16: i32 = 9;
const UINT8: i32 = 1;

#[cfg_attr(target_os = "linux", link(name = "dl"))]
unsafe extern "C" {
    fn dlopen(name: *const c_char, mode: i32) -> Handle;
    fn dlsym(handle: Handle, name: *const c_char) -> Handle;
}

pub(super) struct Nccl {
    comm: [Handle; 2],
    start: Group,
    end: Group,
    reduce: Reduce,
    gather: Gather,
    send: SendFn,
    recv: RecvFn,
    status: unsafe extern "C" fn(Handle, *mut i32) -> i32,
    destroy: unsafe extern "C" fn(Handle) -> i32,
}

fn require(op: &str, status: i32) {
    if status != 0 {
        // A failed group may still access both allocations.
        eprintln!("unconfirmed TP2 {op} (NCCL status {status})");
        std::process::abort();
    }
}

impl Nccl {
    pub(super) fn new() -> Result<Self> {
        let lib = unsafe { dlopen(c"libnccl.so.2".as_ptr(), 2) };
        if lib.is_null() {
            return Err("TP2 requires libnccl.so.2".into());
        }
        macro_rules! symbol {
            ($name:ident, $ty:ty) => {{
                let name = concat!(stringify!($name), "\0");
                let function = unsafe { dlsym(lib, name.as_ptr().cast()) };
                if function.is_null() {
                    return Err(concat!("missing NCCL symbol ", stringify!($name)).into());
                }
                // SAFETY: signatures and enum values follow the public NCCL 2 C ABI.
                unsafe { std::mem::transmute::<Handle, $ty>(function) }
            }};
        }
        type Init = unsafe extern "C" fn(*mut Handle, i32, *const i32) -> i32;
        let init = symbol!(ncclCommInitAll, Init);
        let mut nccl = Self {
            comm: [null_mut(); 2],
            start: symbol!(ncclGroupStart, Group),
            end: symbol!(ncclGroupEnd, Group),
            reduce: symbol!(ncclAllReduce, Reduce),
            gather: symbol!(ncclAllGather, Gather),
            send: symbol!(ncclSend, SendFn),
            recv: symbol!(ncclRecv, RecvFn),
            status: symbol!(
                ncclCommGetAsyncError,
                unsafe extern "C" fn(Handle, *mut i32) -> i32
            ),
            destroy: symbol!(ncclCommDestroy, unsafe extern "C" fn(Handle) -> i32),
        };
        let status = unsafe { init(nccl.comm.as_mut_ptr(), 2, [0, 1].as_ptr()) };
        if status != 0 || nccl.comm.iter().any(|c| c.is_null()) {
            // Initialization failures leave an indeterminate communicator set.
            nccl.comm = [null_mut(); 2];
            return Err(format!("ncclCommInitAll failed (status {status})"));
        }
        Ok(nccl)
    }

    fn group(
        &self,
        devs: [&Device; 2],
        submit: impl Fn(usize, Handle, Handle),
        after_post: impl FnOnce(),
    ) -> Result<()> {
        if devs[0].ordinal() != 0 || devs[1].ordinal() != 1 {
            return Err("NCCL requires CUDA ranks 0 and 1 in order".into());
        }
        // Both calls must be grouped on this thread. Never synchronize a
        // stream before the second rank enters and GroupEnd returns.
        require("group start", unsafe { (self.start)() });
        for (rank, dev) in devs.iter().enumerate() {
            dev.context()
                .with_current(|| submit(rank, self.comm[rank], dev.stream() as Handle));
        }
        require("group end", unsafe { (self.end)() });
        after_post();
        for (rank, dev) in devs.iter().enumerate() {
            dev.sync()?;
            let mut error = 0;
            require("asynchronous status", unsafe {
                (self.status)(self.comm[rank], &mut error)
            });
            require("collective", error);
        }
        Ok(())
    }

    /// # Safety
    /// Each rank owns a writable BF16 allocation of at least count elements,
    /// exclusive through return. The callback must not access those allocations.
    pub(super) unsafe fn reduce_then(
        &self,
        devs: [&Device; 2],
        inout: [u64; 2],
        count: usize,
        after_post: impl FnOnce(),
    ) -> Result<()> {
        self.group(
            devs,
            |i, comm, stream| {
                let buf = inout[i] as Handle;
                require("all-reduce", unsafe {
                    (self.reduce)(buf, buf, count, BF16, 0, comm, stream)
                });
            },
            after_post,
        )
    }

    /// # Safety
    /// send[i] and recv[1-i] must name disjoint, live device buffers of
    /// bytes[i] bytes, exclusively owned until both devices finish.
    pub(super) unsafe fn exchange_then(
        &self,
        devs: [&Device; 2],
        send: [u64; 2],
        recv: [u64; 2],
        bytes: [usize; 2],
        after_post: impl FnOnce(),
    ) -> Result<()> {
        self.group(
            devs,
            |i, comm, stream| {
                let other = 1 - i;
                if bytes[i] > 0 {
                    require("send", unsafe {
                        (self.send)(
                            send[i] as Input,
                            bytes[i],
                            UINT8,
                            other as i32,
                            comm,
                            stream,
                        )
                    });
                }
                if bytes[other] > 0 {
                    require("receive", unsafe {
                        (self.recv)(
                            recv[i] as Handle,
                            bytes[other],
                            UINT8,
                            other as i32,
                            comm,
                            stream,
                        )
                    });
                }
            },
            after_post,
        )
    }
}

impl Drop for Nccl {
    fn drop(&mut self) {
        for &comm in &self.comm {
            if !comm.is_null() {
                require("destroy", unsafe { (self.destroy)(comm) });
            }
        }
    }
}

const H: usize = 2688;
const V: usize = 65536;
const PAGES: usize = 256;
const PAGE: usize = 16;
const ROWS: usize = 8;
const CHUNK: usize = 128;
const TOKENS: usize = ROWS * CHUNK;
const ROW_WORDS: usize = 3 + PAGES;
const LAYOUT: Layout = Layout {
    pages: PAGES,
    width: PAGE,
    limit: ROWS,
};
const LAST: u32 = 5;

struct Plan {
    rows: Vec<Row>,
    tokens: usize,
    metadata: Vec<u8>,
    next: u32,
}

impl Plan {
    fn new(rows: &[Row], valid: &[usize; PAGES]) -> Result<Self> {
        super::check_pages(LAYOUT, rows, PAGES * PAGE)?;
        let mut tokens = Vec::new();
        let mut owners = Vec::new();
        let mut tables = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            if row.tokens.len() > CHUNK || row.tokens.iter().any(|&t| t >= sgl_device::TP_VOCAB) {
                return Err("invalid TP2 chunk or token".into());
            }
            let end = row.start + row.tokens.len();
            let used = end.div_ceil(PAGE);
            let prefix = row.start.div_ceil(PAGE);
            for (j, &page) in row.pages[..prefix].iter().enumerate() {
                if valid[page] != row.start.min((j + 1) * PAGE) {
                    return Err("missing TP2 recurrent checkpoint".into());
                }
            }
            let begin = tokens.len();
            tokens.extend_from_slice(&row.tokens);
            owners.resize(tokens.len(), index as u32);
            tables.extend([begin as u32, tokens.len() as u32, row.start as u32]);
            tables.extend(row.pages[..used].iter().map(|&page| page as u32));
            tables.resize((index + 1) * ROW_WORDS, 0);
        }
        let count = tokens.len();
        tokens.extend(owners);
        tokens.extend(tables);
        Ok(Self {
            rows: rows.to_vec(),
            tokens: count,
            metadata: tokens.into_iter().flat_map(u32::to_ne_bytes).collect(),
            next: 0,
        })
    }

    fn settle(&self, valid: &mut [usize; PAGES], commit: bool) {
        if self.next == 0 {
            return;
        }
        // Abort never invalidates a borrowed, fully published prefix. A
        // partial page is private to its writer until it becomes complete.
        for row in &self.rows {
            let end = row.start + row.tokens.len();
            for j in row.start / PAGE..end.div_ceil(PAGE) {
                valid[row.pages[j]] = if commit { end.min((j + 1) * PAGE) } else { 0 };
            }
        }
    }
}

fn ptr(b: &Buffer) -> Arg {
    Ptr(b.addr())
}

fn launch(d: &Device, kernel: &str, x: usize, y: usize, threads: u32, args: &[Arg]) -> Result<()> {
    // SAFETY: private call sites below use the layouts in tp.cu and nemo*.cu.
    // Plan bounds every row and token index. Rank owns all allocations until
    // the permit fences both streams, including before release on failure.
    unsafe { d.launch(kernel, [x as u32, y as u32, 1], [threads, 1, 1], args) }
}

fn parameter(d: &Device, count: usize, seed: i32, denominator: f32) -> Result<Buffer> {
    let buf = d.alloc(2 * count)?;
    let salt = seed + 100 * d.ordinal() as i32;
    launch(
        d,
        "tp_init",
        count.div_ceil(256),
        1,
        256,
        &[
            ptr(&buf),
            I32(count as i32),
            I32(salt),
            F32(1. / denominator),
        ],
    )?;
    Ok(buf)
}

struct Mamba {
    proj: Buffer,
    conv: Buffer,
    bias: Buffer,
    out: Buffer,
    history: Buffer,
    saved: Buffer,
}

impl Mamba {
    fn new(d: &Device, seed: i32) -> Result<Self> {
        Ok(Self {
            proj: parameter(d, 5152 * H, seed, 4096.)?,
            conv: parameter(d, 3072 * 4, seed + 1, 128.)?,
            bias: parameter(d, 3072, seed + 2, 2048.)?,
            out: parameter(d, H * 2048, seed + 3, 32768.)?,
            history: d.alloc(2 * PAGES * 3 * 3072)?,
            saved: d.alloc(4 * PAGES * 2048 * 128)?,
        })
    }
}

struct Experts {
    router: Buffer,
    bias: Buffer,
    up: Buffer,
    down: Buffer,
    shared_up: Buffer,
    shared_down: Buffer,
}

impl Experts {
    fn new(d: &Device, seed: i32) -> Result<Self> {
        let router = d.alloc(4 * 128 * H)?;
        let bias = d.alloc(4 * 128)?;
        launch(
            d,
            "tp_router",
            128,
            1,
            128,
            &[ptr(&router), ptr(&bias), I32(seed)],
        )?;
        Ok(Self {
            router,
            bias,
            up: parameter(d, 128 * 928 * H, seed + 2, 4096.)?,
            down: parameter(d, 128 * H * 928, seed + 3, 65536.)?,
            shared_up: parameter(d, 1856 * H, seed + 4, 4096.)?,
            shared_down: parameter(d, H * 1856, seed + 5, 65536.)?,
        })
    }
}

struct Rank {
    device: Device,
    mamba: [Mamba; 2],
    qkv: Buffer,
    out: Buffer,
    kv: Buffer,
    experts: [Experts; 2],
    head: Buffer,
    ones: Buffer,
    meta: Buffer,
    residual: Buffer,
    hidden: Buffer,
    projection: Buffer,
    mixed: Buffer,
    context: Buffer,
    router: Buffer,
    ids: Buffer,
    mix: Buffer,
    middle: Buffer,
    routed: Buffer,
    local: Buffer,
    gathered: Buffer,
    logits: Buffer,
    predictions: Buffer,
}

impl Rank {
    fn new(ordinal: usize) -> Result<Self> {
        let device = Device::new(ordinal, SOURCE)?;
        let d = &device;
        let ones = d.alloc(2 * H)?;
        d.upload(&ones, &0x3f80u16.to_ne_bytes().repeat(H))?;
        let rank = Self {
            mamba: [Mamba::new(d, 10)?, Mamba::new(d, 40)?],
            qkv: parameter(d, 2304 * H, 20, 4096.)?,
            out: parameter(d, H * 2048, 21, 32768.)?,
            kv: d.alloc(2 * PAGE * PAGES * 256)?,
            experts: [Experts::new(d, 30)?, Experts::new(d, 50)?],
            head: parameter(d, V * H, 2, 4096.)?,
            ones,
            meta: d.alloc(4 * (2 * TOKENS + ROWS * ROW_WORDS))?,
            residual: d.alloc(2 * TOKENS * H)?,
            hidden: d.alloc(2 * TOKENS * H)?,
            projection: d.alloc(2 * TOKENS * 5152)?,
            mixed: d.alloc(2 * TOKENS * 3072)?,
            context: d.alloc(2 * TOKENS * 2048)?,
            router: d.alloc(4 * TOKENS * 128)?,
            ids: d.alloc(4 * TOKENS * 6)?,
            mix: d.alloc(4 * TOKENS * 6)?,
            middle: d.alloc(2 * TOKENS * 6 * 928)?,
            routed: d.alloc(2 * TOKENS * 6 * H)?,
            local: d.alloc(2 * ROWS * V)?,
            gathered: d.alloc(4 * ROWS * V)?,
            logits: d.alloc(4 * ROWS * V)?,
            predictions: d.alloc(4 * ROWS)?,
            device,
        };
        rank.device.sync()?;
        Ok(rank)
    }

    fn mamba(&self, m: &Mamba, n: usize, rows: usize) -> Result<()> {
        let d = &self.device;
        d.linear(&self.hidden, &m.proj, &self.projection, n, H, 5152)?;
        launch(
            d,
            "tp_conv",
            24,
            rows,
            128,
            &[
                ptr(&self.meta),
                ptr(&self.projection),
                ptr(&m.conv),
                ptr(&m.bias),
                ptr(&m.history),
                ptr(&self.mixed),
                I32(n as i32),
            ],
        )?;
        launch(
            d,
            "tp_scan",
            256,
            rows,
            256,
            &[
                ptr(&self.meta),
                ptr(&self.projection),
                ptr(&self.mixed),
                ptr(&m.saved),
                ptr(&self.context),
                I32(n as i32),
                I32(d.ordinal() as i32),
            ],
        )?;
        launch(
            d,
            "tp_norm_gate",
            4,
            n,
            256,
            &[ptr(&self.projection), ptr(&self.context)],
        )?;
        d.linear(&self.context, &m.out, &self.hidden, n, 2048, H)
    }

    fn attention(&self, n: usize) -> Result<()> {
        let d = &self.device;
        d.linear(&self.hidden, &self.qkv, &self.projection, n, H, 2304)?;
        launch(
            d,
            "tp_store",
            n,
            1,
            256,
            &[
                ptr(&self.meta),
                ptr(&self.projection),
                ptr(&self.kv),
                I32(n as i32),
            ],
        )?;
        launch(
            d,
            "tp_attention",
            n,
            16,
            32,
            &[
                ptr(&self.meta),
                ptr(&self.projection),
                ptr(&self.kv),
                ptr(&self.context),
                I32(n as i32),
            ],
        )?;
        d.linear(&self.context, &self.out, &self.hidden, n, 2048, H)
    }

    fn experts(&self, e: &Experts, n: usize) -> Result<()> {
        let d = &self.device;
        launch(
            d,
            "nemo_gate",
            128,
            n,
            128,
            &[ptr(&self.hidden), ptr(&e.router), ptr(&self.router)],
        )?;
        launch(
            d,
            "nemo_route",
            n,
            1,
            32,
            &[
                ptr(&self.router),
                ptr(&e.bias),
                ptr(&self.ids),
                ptr(&self.mix),
            ],
        )?;
        launch(
            d,
            "tp_expert",
            928 / 8,
            n * 6,
            256,
            &[
                ptr(&self.hidden),
                ptr(&e.up),
                ptr(&self.ids),
                ptr(&self.middle),
                I32(1),
            ],
        )?;
        launch(
            d,
            "tp_expert",
            H / 8,
            n * 6,
            256,
            &[
                ptr(&self.middle),
                ptr(&e.down),
                ptr(&self.ids),
                ptr(&self.routed),
                I32(0),
            ],
        )?;
        d.linear(&self.hidden, &e.shared_up, &self.projection, n, H, 1856)?;
        launch(d, "tp_relu2", n, 1, 256, &[ptr(&self.projection)])?;
        d.linear(&self.projection, &e.shared_down, &self.hidden, n, 1856, H)?;
        launch(
            d,
            "nemo_combine",
            n,
            1,
            256,
            &[
                ptr(&self.routed),
                ptr(&self.mix),
                ptr(&self.hidden),
                ptr(&self.hidden),
            ],
        )
    }

    fn step(&self, plan: &Plan) -> Result<()> {
        let d = &self.device;
        let n = plan.tokens;
        let rows = plan.rows.len();
        if plan.next == 0 {
            d.upload(&self.meta, &plan.metadata)?;
            launch(
                d,
                "tp_embed",
                n,
                1,
                128,
                &[ptr(&self.meta), ptr(&self.residual)],
            )?;
        }
        // hidden holds the preceding all-reduce on entry. Both ranks add
        // that same BF16 update before computing their next local projection.
        launch(
            d,
            "nemo_add_norm",
            n,
            1,
            128,
            &[
                ptr(&self.hidden),
                ptr(&self.residual),
                ptr(&self.ones),
                I32(i32::from(plan.next != 0)),
            ],
        )?;
        match plan.next {
            0 => self.mamba(&self.mamba[0], n, rows),
            1 => self.attention(n),
            2 => self.experts(&self.experts[0], n),
            3 => self.mamba(&self.mamba[1], n, rows),
            4 => self.experts(&self.experts[1], n),
            LAST => {
                launch(
                    d,
                    "tp_tails",
                    rows,
                    1,
                    128,
                    &[
                        ptr(&self.meta),
                        ptr(&self.hidden),
                        ptr(&self.projection),
                        I32(n as i32),
                    ],
                )?;
                d.linear(&self.projection, &self.head, &self.local, rows, H, V)
            }
            _ => Err("invalid TP2 collective ordinal".into()),
        }
    }

    fn sample(&self, rows: usize) -> Result<Vec<(u32, bool)>> {
        let d = &self.device;
        launch(
            d,
            "tp_unpack",
            rows,
            2,
            256,
            &[ptr(&self.gathered), ptr(&self.logits)],
        )?;
        launch(
            d,
            "nemo_greedy",
            rows,
            1,
            256,
            &[ptr(&self.logits), ptr(&self.predictions)],
        )?;
        let mut bytes = vec![0; 4 * rows];
        d.download(&self.predictions, &mut bytes)?;
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&word| {
                let token = u32::from_ne_bytes(word);
                if token >= sgl_device::TP_VOCAB {
                    return Err("non-finite TP2 logits".into());
                }
                Ok((token, false))
            })
            .collect()
    }
}

struct Hybrid {
    nccl: Nccl,
    ranks: [Rank; 2],
    valid: [usize; PAGES],
    pending: Option<Plan>,
    predictions: [Vec<(u32, bool)>; 2],
    receipts: Option<PathBuf>,
    snapshots: [Vec<u8>; 2],
}

pub(crate) fn rank_team(model: &str, layout: Layout) -> Result<Box<dyn Team>> {
    if model != "hybrid-slice" || layout != LAYOUT {
        return Err("native TP2 requires --model hybrid-slice and the standard layout".into());
    }
    Ok(Box::new(Hybrid {
        nccl: Nccl::new()?,
        ranks: [Rank::new(0)?, Rank::new(1)?],
        valid: [0; PAGES],
        pending: None,
        predictions: Default::default(),
        receipts: std::env::var_os("RATTLE_TP_RECEIPTS").map(PathBuf::from),
        snapshots: Default::default(),
    }))
}

impl Hybrid {
    fn run(&mut self) -> Result<()> {
        let plan = self.pending.as_ref().ok_or("no TP2 batch")?;
        let devs = self.ranks.each_ref().map(|r| &r.device);
        for rank in &self.ranks {
            rank.step(plan)?;
        }
        if plan.next < LAST {
            let ptrs = self.ranks.each_ref().map(|r| r.hidden.addr());
            // SAFETY: count is bounded by TOKENS * H. Each rank has its own
            // in-place BF16 update on the same stream as the corresponding GEMM.
            return unsafe { self.nccl.reduce_then(devs, ptrs, plan.tokens * H, || {}) };
        }
        let rows = plan.rows.len();
        self.nccl.group(
            devs,
            |i, comm, stream| {
                let r = &self.ranks[i];
                // SAFETY: distinct allocations for [rows,V] and [2,rows,V].
                require("all-gather", unsafe {
                    (self.nccl.gather)(
                        r.local.addr() as Input,
                        r.gathered.addr() as Handle,
                        rows * V,
                        BF16,
                        comm,
                        stream,
                    )
                });
            },
            || {},
        )?;
        for (out, rank) in self.predictions.iter_mut().zip(&self.ranks) {
            *out = rank.sample(rows)?;
        }
        if self.predictions[0] != self.predictions[1] {
            return Err("TP2 ranks sampled different tokens".into());
        }
        // A final DONE also fences optional diagnostic reads. Only CPU
        // snapshots can be published by a subsequent commit decision.
        if self.receipts.is_some() {
            for (bytes, rank) in self.snapshots.iter_mut().zip(&self.ranks) {
                bytes.resize(4 * V * rows, 0);
                rank.device.download(&rank.gathered, bytes)?;
            }
        }
        Ok(())
    }

    fn record(&self, plan: &Plan, commit: bool) -> Result<()> {
        let Some(dir) = &self.receipts else {
            return Ok(());
        };
        let first = plan.rows[0].ticket;
        if commit {
            for (rank, bytes) in self.snapshots.iter().enumerate() {
                let file = dir.join(format!("{first}-{rank}.bf16"));
                std::fs::write(&file, bytes).map_err(|e| format!("{}: {e}", file.display()))?;
            }
        }
        let tokens = if commit {
            self.predictions[0].iter().map(|p| p.0).collect::<Vec<_>>()
        } else {
            vec![]
        };
        let rows = &plan.rows;
        let event = serde_json::json!({
            "tickets": rows.iter().map(|r| r.ticket).collect::<Vec<_>>(),
            "rids": rows.iter().map(|r| r.rid).collect::<Vec<_>>(),
            "starts": rows.iter().map(|r| r.start).collect::<Vec<_>>(),
            "counts": rows.iter().map(|r| r.tokens.len()).collect::<Vec<_>>(),
            "reused": rows.iter().map(|r| r.start != 0 && plan.next != 0).collect::<Vec<_>>(),
            "launched": plan.next, "commit": commit, "tokens": tokens
        });
        eprintln!("tp2 receipts {event}");
        Ok(())
    }
}

impl Team for Hybrid {
    fn prepare(&mut self, rows: &[Row]) -> Result<u32> {
        if self.pending.is_some() {
            return Err("outstanding TP2 plan".into());
        }
        self.pending = Some(Plan::new(rows, &self.valid)?);
        Ok(LAST + 1)
    }

    fn permit(&mut self, ordinal: u32, rows: &[Row]) -> Result<()> {
        let plan = self.pending.as_ref().ok_or("missing TP2 plan")?;
        if ordinal != plan.next || ordinal > LAST || plan.rows != rows {
            return Err("TP2 permit disagrees with plan".into());
        }
        if let Err(error) = self.run() {
            // A rank may have enqueued its local work before its sibling failed.
            for rank in &self.ranks {
                rank.device.sync()?;
            }
            return Err(error);
        }
        self.pending.as_mut().unwrap().next += 1;
        Ok(())
    }

    fn finish(&mut self, commit: bool, rows: &[Row]) -> Result<[Vec<(u32, bool)>; 2]> {
        let plan = self.pending.take().ok_or("missing TP2 plan")?;
        if plan.rows != rows || (commit && plan.next != LAST + 1) {
            return Err("incomplete or changed TP2 plan".into());
        }
        self.record(&plan, commit)?;
        plan.settle(&mut self.valid, commit);
        let outputs = std::mem::take(&mut self.predictions);
        Ok(if commit { outputs } else { Default::default() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(start: usize, pages: &[usize], count: usize) -> Row {
        Row {
            rid: 1,
            ticket: 1,
            start,
            tokens: vec![42; count],
            pages: pages.to_vec(),
        }
    }

    #[test]
    fn recurrent_forks_can_read_parent_but_not_aborted_or_stale_tails() {
        let mut valid = [0; PAGES];
        let mut cold = Plan::new(&[row(0, &[8, 3, 17], 39)], &valid).unwrap();
        cold.next = 6;
        cold.settle(&mut valid, true);
        let fork = [row(32, &[8, 3, 14], 1), row(39, &[8, 3, 17, 11], 10)];
        let mut plan = Plan::new(&fork, &valid).unwrap();
        assert_eq!(plan.tokens, 11);
        plan.next = 2;
        plan.settle(&mut valid, false);
        assert!(Plan::new(&fork, &valid).is_err());
        assert!(Plan::new(&[row(32, &[8, 3, 11], 12)], &valid).is_ok());
        assert!(Plan::new(&[row(32, &[3, 8, 11], 12)], &valid).is_err());
        assert!(Plan::new(&[row(16, &[8, 3], 2), row(32, &[8, 3, 7], 1)], &valid).is_err());
    }

    #[test]
    fn packed_ragged_rows_use_their_own_physical_slot_tables() {
        let mut valid = [0; PAGES];
        valid[7] = 16;
        let mut rows = [row(16, &[7, 9], 2), row(0, &[42, 11], 17)];
        rows[0].tokens = vec![1009, 1010];
        let plan = Plan::new(&rows, &valid).unwrap();
        let data: Vec<_> = plan
            .metadata
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| u32::from_ne_bytes(b) as usize)
            .collect();
        // Decode the CUDA TpRow ABI independently of the packer's offsets.
        let mut slots = vec![];
        for i in 0..19 {
            let base = 38 + data[19 + i] * 259;
            let [begin, end, start] = data[base..base + 3] else {
                unreachable!()
            };
            assert!((begin..end).contains(&i));
            let pos = i - begin + start;
            slots.push(data[base + 3 + pos / 16] * 16 + pos % 16);
        }
        assert_eq!(
            slots,
            [144, 145]
                .into_iter()
                .chain(672..688)
                .chain([176])
                .collect::<Vec<_>>()
        );
        assert_eq!(&data[..3], &[1009, 1010, 42]);
    }

    #[test]
    fn abort_before_first_permit_preserves_private_checkpoint() {
        let mut valid = [0; PAGES];
        valid[42] = 5;
        let continuation = [row(5, &[42], 2)];
        let plan = Plan::new(&continuation, &valid).unwrap();
        plan.settle(&mut valid, false);
        assert!(Plan::new(&continuation, &valid).is_ok());
        assert!(Plan::new(&[row(3, &[42], 2)], &valid).is_err());
    }
}
