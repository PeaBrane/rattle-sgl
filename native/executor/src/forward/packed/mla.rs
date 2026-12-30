use super::*;
use crate::pack::Batch;

const VOCAB: usize = 512;

enum Input {
    PostRope {
        query: Vec<u8>,
        kv: Vec<u8>,
    },
    Projected {
        query: Query,
        kv: Buffer,
        gain: Buffer,
        output: Buffer,
    },
}

pub(super) struct Layer {
    pub device: Device,
    pub cache: Buffer,
    cfg: Config,
    layout: Layout,
    input: Input,
    up: Buffer,
}

impl Layer {
    pub fn new(
        ordinal: usize,
        cfg: Config,
        layout: Layout,
        a: &SafeTensors,
        post: bool,
    ) -> Result<Self> {
        if layout.width != 16
            || !(1..=256).contains(&layout.pages)
            || !(1..=8).contains(&layout.limit)
            || cfg.indexer != 0
            || a.len() != if post { 3 } else { 8 }
        {
            return Err("invalid MLA slice layout or weight set".into());
        }
        let d = Device::new(ordinal, SOURCE)?;
        let w = |key, shape: &[usize]| tensor(a, key, shape, Dtype::BF16);
        let up = upload(
            &d,
            w(
                "kv_b_proj.weight",
                &[cfg.heads * (cfg.dim + cfg.value), 512],
            )?,
        )?;
        let input = if post {
            Input::PostRope {
                query: w("query", &[VOCAB, cfg.heads, cfg.dim + 64])?.to_vec(),
                kv: w("kv", &[VOCAB, 576])?.to_vec(),
            }
        } else {
            Input::Projected {
                query: Query::load(&d, cfg, a, VOCAB)?,
                kv: upload(&d, w("kv_a_proj_with_mqa.weight", &[576, cfg.hidden])?)?,
                gain: upload(&d, w("kv_a_layernorm.weight", &[512])?)?,
                output: upload(
                    &d,
                    w("o_proj.weight", &[cfg.hidden, cfg.heads * cfg.value])?,
                )?,
            }
        };
        let cache = upload(&d, &vec![0xff; layout.pages * layout.width * SLOT_BYTES])?;
        Ok(Self {
            device: d,
            cache,
            cfg,
            layout,
            input,
            up,
        })
    }

    fn project(&self, ids: &[u32], positions: &[usize]) -> Result<(Buffer, Buffer)> {
        let (d, c) = (&self.device, self.cfg);
        let n = ids.len();
        if n == 0 || n != positions.len() {
            return Err("invalid MLA projection batch".into());
        }
        match &self.input {
            Input::PostRope { query, kv } => Ok((
                inputs(d, query, c.heads * (c.dim + 64), ids)?,
                inputs(d, kv, 576, ids)?,
            )),
            Input::Projected {
                query, kv, gain, ..
            } => {
                let phase = upload(d, &c.phases(positions)?)?;
                let (x, q) = query.project(d, c, ids, &phase)?;
                let packed = d.alloc(n * SLOT_BYTES)?;
                d.linear(&x, kv, &packed, n, c.hidden, 576)?;
                // SAFETY: normalize only the leading 512 channels in each 576-wide row.
                unsafe {
                    d.launch(
                        "rms",
                        [n as u32, 1, 1],
                        [128, 1, 1],
                        &[
                            Ptr(packed.addr()),
                            Ptr(gain.addr()),
                            I32(512),
                            I32(576),
                            F32(c.eps),
                            I32(0),
                        ],
                    )?;
                }
                rotate(d, &packed, &phase, n, 1, 576, 0)?;
                Ok((q, packed))
            }
        }
    }

    pub fn positions(&self, positions: &[usize], dir: &Path) -> Result<()> {
        let n = positions.len();
        if n > VOCAB || !matches!(self.input, Input::Projected { .. }) {
            return Err("invalid projection-only probe".into());
        }
        let (q, kv) = self.project(&(0..n as u32).collect::<Vec<_>>(), positions)?;
        dump(
            &self.device,
            dir,
            "query",
            &q,
            n * self.cfg.heads * (self.cfg.dim + 64) * 2,
        )?;
        dump(&self.device, dir, "packed", &kv, n * SLOT_BYTES)
    }

    pub fn poison(&mut self, page: usize) -> Result<()> {
        if page >= self.layout.pages {
            return Err("invalid poison page".into());
        }
        let width = self.layout.width;
        let mut cache = read(
            &self.device,
            &self.cache,
            self.layout.pages * width * SLOT_BYTES,
        )?;
        cache[page * width * SLOT_BYTES..(page + 1) * width * SLOT_BYTES].fill(0xff);
        self.device.upload(&self.cache, &cache)
    }

    // The transfer host may grant unrelated pages concurrently. Snapshot
    // only this row's initialized slots, including a partial final page.
    fn snapshot(&self, row: &Row, dir: &Path) -> Result<()> {
        let width = self.layout.width;
        let end = row.start + row.tokens.len();
        let slots: Vec<_> = (0..end)
            .flat_map(|p| ((row.pages[p / width] * width + p % width) as u32).to_ne_bytes())
            .collect();
        let slots = upload(&self.device, &slots)?;
        let packed = self.device.alloc(end * SLOT_BYTES)?;
        // SAFETY: execute validated the entire live prefix through check_pages.
        unsafe {
            self.device.launch(
                "packed_copy",
                [end as u32, 1, 1],
                [128, 1, 1],
                &[
                    Ptr(self.cache.addr()),
                    Ptr(packed.addr()),
                    Ptr(slots.addr()),
                    I32(1),
                ],
            )?;
        }
        dump(&self.device, dir, "cache", &packed, end * SLOT_BYTES)
    }

    pub fn execute(&mut self, rows: &[Row], dir: &Path, transfer: bool) -> Result<Vec<u32>> {
        let (d, c) = (&self.device, self.cfg);
        super::super::check_pages(self.layout, rows, c.context)?;
        let batch = Batch::new(
            self.layout,
            rows,
            &vec![0; rows.len()],
            c.context,
            VOCAB as u32,
        )?;
        let meta = upload(d, &batch.bytes)?;
        let ids: Vec<_> = rows.iter().flat_map(|r| r.tokens.iter().copied()).collect();
        let n = ids.len();
        let positions: Vec<_> = rows
            .iter()
            .flat_map(|r| r.start..r.start + r.tokens.len())
            .collect();
        let (q, packed) = self.project(&ids, &positions)?;
        let latent = d.alloc(n * c.heads * 512 * 2)?;
        let values = d.alloc(n * c.heads * c.value * 2)?;
        let grid = [n as u32, c.heads as u32, 1];
        // SAFETY: metadata has n token/position/slot entries and the two
        // row offset tables. The host pins every page through stream drain.
        unsafe {
            d.launch(
                "packed_copy",
                [n as u32, 1, 1],
                [128, 1, 1],
                &[
                    Ptr(packed.addr()),
                    Ptr(self.cache.addr()),
                    Ptr(meta.at(8 * n)?),
                    I32(0),
                ],
            )?;
            d.launch(
                "mla",
                grid,
                [128, 1, 1],
                &[
                    Ptr(q.addr()),
                    Ptr(self.up.addr()),
                    Ptr(self.cache.addr()),
                    Ptr(meta.addr()),
                    Ptr(latent.addr()),
                    I32(rows.len() as i32),
                    I32(c.dim as i32),
                    I32(c.value as i32),
                    I32(self.layout.width as i32),
                    F32(c.scale()),
                ],
            )?;
            d.launch(
                "expand_value",
                grid,
                [256, 1, 1],
                &[
                    Ptr(latent.addr()),
                    Ptr(self.up.addr()),
                    Ptr(values.addr()),
                    I32(c.dim as i32),
                    I32(c.value as i32),
                ],
            )?;
        }
        if !transfer {
            dump(
                d,
                dir,
                "cache",
                &self.cache,
                self.layout.pages * self.layout.width * SLOT_BYTES,
            )?;
        }
        // There is no language model head in this slice. Use a deterministic
        // proxy from the last position for both standalone and transfer plans.
        let (y, width, candidates, file) = match &self.input {
            Input::Projected { output, .. } => {
                let y = d.alloc(n * c.hidden * 2)?;
                d.linear(&values, output, &y, n, c.heads * c.value, c.hidden)?;
                (y, c.hidden, 256, "output")
            }
            Input::PostRope { .. } => {
                dump(d, dir, "latent", &latent, n * c.heads * 512 * 2)?;
                (values, c.heads * c.value, c.value, "values")
            }
        };
        let data = read(d, &y, n * width * 2)?;
        if !transfer {
            fs::write(dir.join(file), &data).map_err(|e| e.to_string())?;
        }
        let mut offset = 0;
        let mut proxies = Vec::new();
        for row in rows {
            let stop = offset + row.tokens.len() * width * 2;
            if transfer {
                let dir = dir.join(row.ticket.to_string());
                fs::create_dir(&dir).map_err(|e| e.to_string())?;
                self.snapshot(row, &dir)?;
                fs::write(dir.join(file), &data[offset..stop]).map_err(|e| e.to_string())?;
            }
            let tail = &data[stop - width * 2..][..candidates * 2];
            let mut best = f32::NEG_INFINITY;
            let mut token = 0;
            for (i, &bytes) in tail.as_chunks::<2>().0.iter().enumerate() {
                let x = f32::from_bits((u16::from_ne_bytes(bytes) as u32) << 16);
                if !x.is_finite() {
                    return Err("nonfinite packed attention output".into());
                }
                if x > best {
                    best = x;
                    token = i as u32;
                }
            }
            proxies.push(256 + token);
            offset = stop;
        }
        Ok(proxies)
    }
}
