use super::*;
use crate::pack::Batch;

const LAYOUT: Layout = Layout {
    pages: 41,
    width: 64,
    limit: 1,
};
const VOCAB: usize = 2307;
const BUDGET: usize = 2048;
const SLOTS: usize = LAYOUT.pages * LAYOUT.width;

struct Selection<'a, T> {
    model: u8,
    row: &'a Row,
    producer: usize,
    logical: T,
}

fn producer(model: u8, layer: usize) -> Result<usize> {
    if !(1..=5).contains(&model) || layer >= if model == 1 { 61 } else { 78 } {
        return Err("unknown DSA model or layer".into());
    }
    Ok(if model >= 4 && layer >= 2 {
        2 + 4 * ((layer - 2) / 4)
    } else {
        layer
    })
}

impl<T> Selection<'_, T> {
    fn consume(&self, model: u8, row: &Row, layer: usize, cancelled: bool) -> Result<&T> {
        if cancelled
            || self.model != model
            || self.row != row
            || producer(model, layer)? != self.producer
        {
            return Err("stale DSA selection or wrong producer".into());
        }
        Ok(&self.logical)
    }
}

pub(super) struct Indexer {
    d: Device,
    cfg: Config,
    query: Query,
    key: Buffer,
    gain: Buffer,
    bias: Buffer,
    heads: Buffer,
    cache: Buffer,
    scales: Option<Buffer>,
}

impl Indexer {
    pub fn new(cfg: Config, a: &SafeTensors) -> Result<Self> {
        if cfg.indexer == 0 || a.len() != 8 {
            return Err("invalid indexer profile or weights".into());
        }
        let d = Device::new(0, SOURCE)?;
        let fp8 = cfg.indexer == 1;
        let poison = if fp8 { 127 } else { 255 };
        Ok(Self {
            cfg,
            query: Query::load(&d, cfg, a, VOCAB)?,
            key: upload(&d, tensor(a, "key", &[128, cfg.hidden], Dtype::BF16)?)?,
            gain: upload(&d, tensor(a, "scale", &[128], Dtype::F32)?)?,
            bias: upload(&d, tensor(a, "bias", &[128], Dtype::F32)?)?,
            heads: upload(
                &d,
                tensor(a, "heads", &[cfg.heads, cfg.hidden], Dtype::F32)?,
            )?,
            cache: upload(&d, &vec![poison; SLOTS * if fp8 { 128 } else { 256 }])?,
            scales: if fp8 {
                Some(upload(&d, &vec![255; SLOTS * 4])?)
            } else {
                None
            },
            d,
        })
    }

    pub fn execute(&mut self, rows: &[Row], dir: &Path) -> Result<()> {
        let (d, c) = (&self.d, self.cfg);
        super::super::check_pages(LAYOUT, rows, c.context)?;
        let batch = Batch::new(LAYOUT, rows, &[0], c.context, VOCAB as u32)?;
        let row = &rows[0];
        let n = row.tokens.len();
        let end = row.start + n;
        if end > 4096 || row.pages.len() != end.div_ceil(64) {
            return Err("invalid DSA page table or sort extent".into());
        }
        let width = end.min(BUDGET);
        let phase = upload(d, &c.phases(&(row.start..end).collect::<Vec<_>>())?)?;
        let (x, q) = self.query.project(d, c, &row.tokens, &phase)?;
        let k = d.alloc(n * 128 * 2)?;
        d.linear(&x, &self.key, &k, n, c.hidden, 128)?;
        let weights = d.alloc(n * c.heads * 4)?;
        let heads = [n as u32, c.heads as u32, 1];
        let one = [n as u32, 1, 1];
        // SAFETY: per-token 128-channel key and one weight per query head.
        unsafe {
            d.launch(
                "normalize_key",
                one,
                [128, 1, 1],
                &[Ptr(k.addr()), Ptr(self.gain.addr()), Ptr(self.bias.addr())],
            )?;
            d.launch(
                "head_weights",
                heads,
                [128, 1, 1],
                &[
                    Ptr(x.addr()),
                    Ptr(self.heads.addr()),
                    Ptr(weights.addr()),
                    I32(c.hidden as i32),
                ],
            )?;
        }
        rotate(d, &k, &phase, n, 1, 128, c.indexer)?;
        let meta = upload(d, &batch.bytes)?;
        let slots = meta.at(n * 8)?;
        let pages = meta.at(batch.sizes[..3].iter().sum::<usize>() * 4)?;
        let scales = self.scales.as_ref().map_or(0, Buffer::addr);
        let fp8 = i32::from(self.scales.is_some());
        let keys = d.alloc(end * 128 * 2)?;
        let scores = d.alloc(n * end * 4)?;
        let logical = d.alloc(n * width * 4)?;
        // SAFETY: one validated row, causal scores [n,end], width <= end
        // <= 4096. The GLM branch never touches the null scale pointer.
        unsafe {
            for (input, grid, query) in [(&q, heads, 1), (&k, one, 0)] {
                d.launch(
                    "index_encode",
                    grid,
                    [128, 1, 1],
                    &[
                        Ptr(input.addr()),
                        Ptr(self.cache.addr()),
                        Ptr(scales),
                        Ptr(slots),
                        I32(query),
                        I32(fp8),
                    ],
                )?;
            }
            d.launch(
                "index_gather",
                [end as u32, 1, 1],
                [128, 1, 1],
                &[
                    Ptr(self.cache.addr()),
                    Ptr(scales),
                    Ptr(pages),
                    Ptr(keys.addr()),
                    I32(fp8),
                ],
            )?;
            d.launch(
                "index_score",
                [n as u32, end.div_ceil(8) as u32, 1],
                [256, 1, 1],
                &[
                    Ptr(q.addr()),
                    Ptr(keys.addr()),
                    Ptr(weights.addr()),
                    Ptr(scores.addr()),
                    I32(c.heads as i32),
                    I32(row.start as i32),
                    I32(end as i32),
                ],
            )?;
            d.launch(
                "index_select",
                one,
                [256, 1, 1],
                &[
                    Ptr(scores.addr()),
                    Ptr(logical.addr()),
                    I32(end as i32),
                    I32(width as i32),
                ],
            )?;
        }
        let selection = Selection {
            model: c.indexer,
            row,
            producer: 2,
            logical,
        };
        let consumer = if c.indexer >= 4 { 5 } else { 2 };
        let picks = selection.consume(c.indexer, row, consumer, false)?;
        dump(d, dir, "picks", picks, n * width * 4)?;
        dump(d, dir, "scores", &scores, n * end * 4)?;
        dump(d, dir, "query", &q, n * c.heads * 128 * 2)?;
        dump(d, dir, "keys", &keys, end * 128 * 2)?;
        dump(d, dir, "weights", &weights, n * c.heads * 4)?;
        dump(
            d,
            dir,
            "cache",
            &self.cache,
            SLOTS * if fp8 == 1 { 128 } else { 256 },
        )?;
        if let Some(scales) = &self.scales {
            dump(d, dir, "scales", scales, SLOTS * 4)?;
        }
        Ok(())
    }
}

#[test]
fn reject_stale_dsa_consumers() {
    let row = Row {
        rid: 9,
        ticket: 11,
        start: 64,
        tokens: vec![2, 3],
        pages: vec![5, 2],
    };
    let selection = Selection {
        model: 4,
        row: &row,
        producer: 2,
        logical: [4, 0, 1],
    };
    let consume = |row: &Row| selection.consume(4, row, 5, false);
    assert!(std::ptr::eq(consume(&row).unwrap(), &selection.logical));
    for invalid in [
        Row {
            rid: 8,
            ..row.clone()
        },
        Row {
            ticket: 12,
            ..row.clone()
        },
        Row {
            start: 63,
            ..row.clone()
        },
        Row {
            tokens: vec![2],
            ..row.clone()
        },
        Row {
            pages: vec![5, 3],
            ..row.clone()
        },
    ] {
        assert!(consume(&invalid).is_err());
    }
    assert!(selection.consume(5, &row, 5, false).is_err());
    assert!(selection.consume(4, &row, 6, false).is_err());
    assert!(selection.consume(4, &row, 2, true).is_err());
}

#[test]
fn indexer_reuse_groups_are_model_specific() {
    for model in 1..=5 {
        let depth = if model == 1 { 61 } else { 78 };
        let allowed: Vec<_> = (0..depth)
            .filter(|&l| producer(model, l) == Ok(2))
            .collect();
        assert_eq!(
            allowed,
            if model >= 4 {
                vec![2, 3, 4, 5]
            } else {
                vec![2]
            }
        );
        assert!(producer(model, depth).is_err());
    }
    assert_eq!(producer(5, 77), Ok(74));
    assert!(producer(0, 2).is_err());
    assert!(producer(6, 2).is_err());
}
