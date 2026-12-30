use crate::{
    Backend, CPU_PAGES, DeviceResult, Error, Error::Protocol, Layout, Mode, Row, STANDARD, VOCAB,
};
use std::io::{self, BufRead, Read, Write};
use std::sync::atomic::{AtomicBool, Ordering};

const SPEC_WIDTH: usize = 4;
const CHUNK: usize = 128;

#[derive(Clone, Copy)]
pub(super) enum Lane {
    Forward(usize),
    Copy(usize),
    Tier { restore: bool },
    Spec,
}

pub(super) struct Config {
    pub magic: u32,
    pub mode: Mode,
}

impl Mode {
    pub(super) fn lanes(self) -> &'static [Lane] {
        use Lane::*;
        match self {
            Self::Compute => &[Forward(0)],
            Self::Pd => &[Forward(0), Forward(1), Copy(0), Copy(1)],
            Self::Tier => &[Forward(0), Tier { restore: false }, Tier { restore: true }],
            Self::Spec => &[Spec],
        }
    }

    pub(super) fn config(self, index: usize) -> Config {
        let base = match self {
            Self::Compute => 0x53474c32,
            Self::Pd => 0x50443101,
            Self::Tier => 0x48433101,
            Self::Spec => 0x53504331,
        };
        Config {
            magic: base + index as u32,
            mode: self,
        }
    }
}

impl Config {
    pub(super) fn read(self, r: &mut impl Read) -> DeviceResult<Layout> {
        if word(r)? != self.magic {
            return Err(Protocol("invalid device lane magic"));
        }
        let layout = Layout {
            pages: word(r)? as usize,
            width: word(r)? as usize,
            limit: word(r)? as usize,
        };
        if !layout.valid() || (matches!(self.mode, Mode::Tier | Mode::Spec) && layout != STANDARD) {
            return Err(Protocol("invalid device layout"));
        }
        if self.mode == Mode::Tier && word(r)? as usize != CPU_PAGES {
            return Err(Protocol("invalid host tier capacity"));
        }
        Ok(layout)
    }
}

pub(super) fn exact<const N: usize>(r: &mut impl Read) -> DeviceResult<[u8; N]> {
    let mut bytes = [0; N];
    match r.read_exact(&mut bytes) {
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
            Err(Protocol("truncated device frame"))
        }
        Err(e) => Err(e.into()),
        Ok(()) => Ok(bytes),
    }
}

pub(super) fn word(r: &mut impl Read) -> DeviceResult<u32> {
    Ok(u32::from_le_bytes(exact(r)?))
}

pub(super) fn id(r: &mut impl Read) -> DeviceResult<u64> {
    Ok(u64::from_le_bytes(exact(r)?))
}

#[derive(Default)]
struct Identities(Vec<(u64, u64)>);

impl Identities {
    fn read(&mut self, r: &mut impl Read) -> DeviceResult<(u64, u64)> {
        let (rid, ticket) = (id(r)?, id(r)?);
        if rid == 0 || ticket == 0 || self.0.iter().any(|&(a, b)| rid == a || ticket == b) {
            return Err(Protocol("invalid or duplicate row identity"));
        }
        self.0.push((rid, ticket));
        Ok((rid, ticket))
    }
}

#[derive(Clone, Default)]
struct Page {
    seen_in: u8,
    read: bool,
    written: bool,
}

fn read_rows(
    r: &mut impl Read,
    layout: Layout,
    count: usize,
    mut slots: Option<&mut Vec<u32>>,
) -> DeviceResult<Vec<Row>> {
    let mut rows = Vec::with_capacity(count);
    let mut ids = Identities::default();
    let mut access = vec![Page::default(); layout.pages];
    for i in 1..=count {
        let (rid, ticket) = ids.read(r)?;
        let start = word(r)? as usize;
        let npages = word(r)? as usize;
        let ntokens = word(r)? as usize;
        let end = start
            .checked_add(ntokens)
            .ok_or(Protocol("row span overflow"))?;
        let used = end.div_ceil(layout.width);
        if ntokens == 0 || !(used..=layout.pages).contains(&npages) {
            return Err(Protocol("invalid device row span"));
        }
        let mut pages = Vec::with_capacity(npages);
        for j in 0..npages {
            let page = word(r)? as usize;
            let usage = access.get_mut(page).ok_or(Protocol("invalid page table"))?;
            if usage.seen_in as usize == i {
                return Err(Protocol("duplicate page"));
            }
            usage.seen_in = i as u8;
            pages.push(page);
            // Reservations beyond this launch don't constitute a read.
            if j >= used {
                continue;
            }
            let write = j >= start / layout.width;
            if usage.written || (write && usage.read) {
                return Err(Protocol("aliased device write page"));
            }
            usage.read = true;
            usage.written = write;
        }
        let mut tokens = Vec::with_capacity(ntokens);
        for _ in 0..ntokens {
            let token = word(r)?;
            if token >= VOCAB {
                return Err(Protocol("token outside device vocabulary"));
            }
            tokens.push(token);
        }
        let row = Row {
            rid,
            ticket,
            start,
            pages,
            tokens,
        };
        if let Some(slots) = slots.as_deref_mut() {
            for pos in start..end {
                let slot = word(r)?;
                if slot as usize != row.slot(layout.width, pos) {
                    return Err(Protocol("incorrect physical input slot"));
                }
                slots.push(slot);
            }
        }
        rows.push(row);
    }
    Ok(rows)
}

/// TP2 uses ordinary rows with the host's fixed layout and a smaller vocabulary.
pub fn read_rows_for_rank(r: &mut impl Read, count: usize) -> Result<Vec<Row>, String> {
    if !(1..=STANDARD.limit).contains(&count) {
        return Err("invalid TP2 batch size".into());
    }
    let rows = read_rows(r, STANDARD, count, None).map_err(|e| e.to_string())?;
    if rows
        .iter()
        .any(|row| row.tokens.len() > CHUNK || row.tokens.iter().any(|&t| t >= crate::TP_VOCAB))
    {
        return Err("invalid TP2 input tokens".into());
    }
    Ok(rows)
}

/// One SGL3 batch validated against its negotiated layout. Only the wire
/// decoder constructs this value. The host still owns cross-batch exclusion
/// and prefix validity. The backend may not retain borrowed slices.
pub struct Dispatch {
    layout: Layout,
    pub(super) rows: Vec<Row>,
    slots: Vec<u32>,
    graph_bucket: usize,
}

impl Dispatch {
    pub fn layout(&self) -> Layout {
        self.layout
    }

    pub fn rows(&self) -> &[Row] {
        &self.rows
    }

    pub fn slots(&self) -> &[u32] {
        &self.slots
    }

    pub fn graph_bucket(&self) -> usize {
        self.graph_bucket
    }
}

pub(super) fn read_dispatch(r: &mut impl Read, layout: Layout) -> DeviceResult<Dispatch> {
    let count = word(r)? as usize;
    if !(1..=layout.limit).contains(&count) {
        return Err(Protocol("invalid device batch count"));
    }
    let graph_bucket = word(r)? as usize;
    let mut slots = Vec::new();
    let rows = read_rows(r, layout, count, Some(&mut slots))?;
    let expected = if rows.iter().all(|row| row.tokens.len() == 1) {
        count
    } else {
        0
    };
    if graph_bucket != expected {
        return Err(Protocol("incorrect graph bucket"));
    }
    Ok(Dispatch {
        layout,
        rows,
        slots,
        graph_bucket,
    })
}

// Translate only the exact granted suffix of a logical span. Adjacent
// logical pages may be anywhere in the physical pool.
fn ranges(row: &Row, width: usize, mut start: usize, out: &mut Vec<(usize, usize)>) {
    let end = row.start + row.tokens.len();
    while start < end {
        let n = (width - start % width).min(end - start);
        out.push((row.slot(width, start), n));
        start += n;
    }
}

fn reply(out: &mut Vec<u8>, rid: u64, ticket: u64, token: u32, eos: bool) {
    out.extend_from_slice(&rid.to_le_bytes());
    out.extend_from_slice(&ticket.to_le_bytes());
    out.extend_from_slice(&token.to_le_bytes());
    out.extend_from_slice(&u32::from(eos).to_le_bytes());
}

fn validate_predictions(tokens: &[u32], count: usize) -> DeviceResult<()> {
    if tokens.len() != count {
        return Err(Protocol("wrong prediction count"));
    }
    if tokens.iter().any(|&t| t >= VOCAB) {
        return Err(Protocol("prediction outside device vocabulary"));
    }
    Ok(())
}

pub(super) fn forward_reply(
    out: &mut Vec<u8>,
    backend: &dyn Backend,
    rows: &[Row],
    tokens: Vec<u32>,
) -> DeviceResult<()> {
    validate_predictions(&tokens, rows.len())?;
    for (row, token) in rows.iter().zip(tokens) {
        reply(out, row.rid, row.ticket, token, backend.eos(token));
    }
    Ok(())
}

struct Pending {
    row: Row,
    draft: usize,
    cleared: Option<usize>,
}

#[derive(Default)]
struct Spec {
    serial: u64,
    pending: Vec<Pending>,
}

impl Spec {
    fn check_settled(&self) -> DeviceResult<()> {
        if self.pending.iter().any(|p| p.cleared.is_none()) {
            return Err(Protocol("missing speculative cleanup"));
        }
        Ok(())
    }

    fn forward(
        &mut self,
        backend: &dyn Backend,
        rows: Vec<Row>,
        widths: &[usize],
        out: &mut Vec<u8>,
    ) -> DeviceResult<()> {
        self.check_settled()?;
        self.pending.clear();
        for (row, &draft) in rows.iter().zip(widths) {
            if draft > SPEC_WIDTH || !(draft + 1..=draft + CHUNK).contains(&row.tokens.len()) {
                return Err(Protocol("invalid speculative extent"));
            }
            if row.ticket <= self.serial {
                return Err(Protocol("stale speculative launch"));
            }
            self.serial = row.ticket;
        }
        let tokens = backend.forward(0, &rows, widths).map_err(Error::Backend)?;
        validate_predictions(&tokens, rows.len() + widths.iter().sum::<usize>())?;
        let mut pos = 0;
        for (row, &draft) in rows.into_iter().zip(widths) {
            out.extend_from_slice(&row.rid.to_le_bytes());
            out.extend_from_slice(&row.ticket.to_le_bytes());
            out.extend_from_slice(&0u64.to_le_bytes());
            out.extend_from_slice(&((draft + 1) as u32).to_le_bytes());
            for token in &tokens[pos..=pos + draft] {
                out.extend_from_slice(&token.to_le_bytes());
            }
            out.resize(out.len() + 4 * (SPEC_WIDTH - draft), 0);
            pos += draft + 1;
            if draft > 0 {
                self.pending.push(Pending {
                    row,
                    draft,
                    cleared: None,
                });
            }
        }
        Ok(())
    }

    fn grant(
        &mut self,
        backend: &dyn Backend,
        r: &mut impl Read,
        out: &mut Vec<u8>,
    ) -> DeviceResult<()> {
        let (rid, launch, grant) = (id(r)?, id(r)?, id(r)?);
        let clear = word(r)? as usize;
        let end = word(r)? as usize;
        let p = self
            .pending
            .iter_mut()
            .find(|p| p.row.rid == rid && p.row.ticket == launch)
            .ok_or(Protocol("unknown speculative launch"))?;
        let row = &p.row;
        if grant <= self.serial {
            return Err(Protocol("stale speculative grant"));
        }
        if end != row.start + row.tokens.len()
            || (clear != row.start && !(end - p.draft..=end).contains(&clear))
        {
            return Err(Protocol("invalid speculative cleanup"));
        }
        // Only cancellation can replace a completed grant, and only by
        // expanding it to the whole staged span before the next launch.
        if let Some(first) = p.cleared
            && (clear != row.start || first == row.start)
        {
            return Err(Protocol("invalid speculative rollback"));
        }
        let mut spans = Vec::new();
        ranges(row, STANDARD.width, clear, &mut spans);
        backend.clear(&spans).map_err(Error::Backend)?;
        self.serial = grant;
        p.cleared = Some(clear);
        out.extend_from_slice(&rid.to_le_bytes());
        out.extend_from_slice(&launch.to_le_bytes());
        out.extend_from_slice(&grant.to_le_bytes());
        for word in [1, clear as u32, end as u32, 0, 0, 0] {
            out.extend_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }
}

fn read_tier(
    r: &mut impl Read,
    count: usize,
    restore: bool,
    out: &mut Vec<u8>,
) -> DeviceResult<Vec<(usize, usize)>> {
    let mut pages = Vec::with_capacity(count);
    let mut ids = Identities::default();
    for _ in 0..count {
        let (rid, ticket) = ids.read(r)?;
        let (gpu, cpu) = (word(r)? as usize, word(r)? as usize);
        if gpu >= STANDARD.pages || cpu >= CPU_PAGES {
            return Err(Protocol("invalid tier page"));
        }
        if pages
            .iter()
            .any(|&(g, c)| if restore { g == gpu } else { c == cpu })
        {
            return Err(Protocol("aliased copy destination"));
        }
        pages.push((gpu, cpu));
        reply(out, rid, ticket, 0, false);
    }
    Ok(pages)
}

impl Lane {
    pub(super) fn run(
        self,
        r: impl BufRead,
        w: impl Write,
        layout: Layout,
        backend: &dyn Backend,
        stopped: &AtomicBool,
    ) -> DeviceResult<()> {
        self.run_with_copy(r, w, layout, backend, stopped, |source, spans| {
            backend.copy(source, spans).map_err(Error::Backend)
        })
    }

    pub(super) fn run_with_copy(
        self,
        mut r: impl BufRead,
        mut w: impl Write,
        layout: Layout,
        backend: &dyn Backend,
        stopped: &AtomicBool,
        copy: impl Fn(usize, &[(usize, usize)]) -> DeviceResult<()>,
    ) -> DeviceResult<()> {
        let mut spec = Spec::default();
        let mut out = Vec::with_capacity(layout.limit * 48);
        while !stopped.load(Ordering::Acquire) && !r.fill_buf()?.is_empty() {
            let count = word(&mut r)? as usize;
            if count > layout.limit || (count == 0 && !matches!(self, Self::Spec)) {
                return Err(Protocol("invalid device batch count"));
            }
            out.clear();
            match self {
                Self::Spec if count == 0 => spec.grant(backend, &mut r, &mut out)?,
                Self::Spec => {
                    let mut widths = [0; crate::MAX_BATCH];
                    for w in &mut widths[..count] {
                        *w = word(&mut r)? as usize;
                    }
                    let rows = read_rows(&mut r, layout, count, None)?;
                    spec.forward(backend, rows, &widths[..count], &mut out)?;
                }
                Self::Tier { restore } => {
                    let pages = read_tier(&mut r, count, restore, &mut out)?;
                    if stopped.load(Ordering::Acquire) {
                        break;
                    }
                    backend.tier(restore, &pages).map_err(Error::Backend)?;
                }
                Self::Forward(device) => {
                    let rows = read_rows(&mut r, layout, count, None)?;
                    if stopped.load(Ordering::Acquire) {
                        break;
                    }
                    let widths = &[0; crate::MAX_BATCH][..count];
                    let tokens = backend
                        .forward(device, &rows, widths)
                        .map_err(Error::Backend)?;
                    forward_reply(&mut out, backend, &rows, tokens)?;
                }
                Self::Copy(source) => {
                    let mut spans = Vec::new();
                    for row in read_rows(&mut r, layout, count, None)? {
                        ranges(&row, layout.width, row.start, &mut spans);
                        reply(&mut out, row.rid, row.ticket, 0, false);
                    }
                    if stopped.load(Ordering::Acquire) {
                        break;
                    }
                    copy(source, &spans)?;
                }
            }
            if stopped.load(Ordering::Acquire) {
                break;
            }
            w.write_all(&out)?;
        }
        spec.check_settled()
    }
}
