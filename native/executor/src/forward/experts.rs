//! TP2 partitions the inner dimension. EP2 partitions whole experts.
mod device;
mod probe;

pub use probe::probe;

type Result<T> = std::result::Result<T, String>;

pub(crate) fn source() -> String {
    format!(
        "{}\n{}",
        super::nemo::SOURCE,
        include_str!("experts/kernels.cu")
    )
}

#[derive(Clone, Copy)]
struct Layout {
    width: usize,
    inner: usize,
    experts: usize,
    topk: usize,
    relu2: bool,
    sigmoid: bool,
    groups: usize,
    keep: usize,
    correction: bool,
    renorm: bool,
    scale: f32,
    shared: usize,
    shared_gate: bool,
}

impl Layout {
    // Closed layouts bound the sizes of allocations and kernel indices.
    fn named(name: &str) -> Result<Self> {
        let base = Self {
            width: 2048,
            inner: 768,
            experts: 128,
            topk: 8,
            relu2: false,
            sigmoid: false,
            groups: 1,
            keep: 1,
            correction: false,
            renorm: true,
            scale: 1.,
            shared: 0,
            shared_gate: false,
        };
        Ok(match name {
            "qwen3" => base,
            "qwen3_next" => Self {
                inner: 512,
                experts: 512,
                topk: 10,
                shared: 512,
                shared_gate: true,
                ..base
            },
            "nemotron" => Self {
                width: 2688,
                inner: 1856,
                topk: 6,
                relu2: true,
                sigmoid: true,
                correction: true,
                scale: 2.5,
                shared: 3712,
                ..base
            },
            "v3_dense_bf16" => Self {
                width: 7168,
                inner: 18432,
                experts: 0,
                topk: 0,
                ..base
            },
            "v3_moe_bf16" => Self {
                width: 7168,
                inner: 2048,
                experts: 256,
                sigmoid: true,
                groups: 8,
                keep: 4,
                correction: true,
                scale: 2.5,
                shared: 2048,
                ..base
            },
            "policy_probe" => Self {
                groups: 4,
                keep: 2,
                renorm: false,
                scale: 1.5,
                ..base
            },
            _ => return Err("unknown expert layout".into()),
        })
    }
}

fn widen(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

fn narrow(x: f32) -> u16 {
    let bits = x.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

#[derive(Debug)]
struct Route {
    ids: Vec<usize>,
    weights: Vec<f32>,
}

fn route(cfg: Layout, logits: &[f32], bias: &[f32]) -> Result<Route> {
    if logits.len() != cfg.experts
        || bias.len() != usize::from(cfg.correction) * cfg.experts
        || !logits.iter().chain(bias).all(|v| v.is_finite())
    {
        return Err("invalid router scores".into());
    }
    if cfg.experts == 0 {
        return Ok(Route {
            ids: vec![],
            weights: vec![],
        });
    }
    let scores: Vec<f32> = if cfg.sigmoid {
        logits.iter().map(|v| 1. / (1. + (-v).exp())).collect()
    } else {
        let peak = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut scores: Vec<_> = logits.iter().map(|v| (v - peak).exp()).collect();
        let total = scores.iter().sum::<f32>();
        for v in &mut scores {
            *v /= total;
        }
        scores
    };

    // Correction affects group pruning and selection but never the mixture.
    let choice = |i: usize| scores[i] + bias.get(i).copied().unwrap_or_default();
    let descending = |a: &usize, b: &usize| choice(*b).total_cmp(&choice(*a)).then(a.cmp(b));
    let span = cfg.experts / cfg.groups;
    let mut ids: Vec<_> = (0..cfg.experts).collect();
    if cfg.keep < cfg.groups {
        let mut groups: Vec<_> = ids
            .chunks_mut(span)
            .map(|group| {
                group.sort_unstable_by(descending);
                let strength =
                    choice(group[0]) + if cfg.correction { choice(group[1]) } else { 0. };
                (group[0] / span, strength)
            })
            .collect();
        groups.sort_by(|a, b| b.1.total_cmp(&a.1));
        ids.retain(|i| {
            groups[..cfg.keep]
                .iter()
                .any(|(group, _)| *group == *i / span)
        });
    }
    ids.sort_unstable_by(descending);
    ids.truncate(cfg.topk);
    let mut weights: Vec<_> = ids.iter().map(|&i| scores[i]).collect();
    let norm = if cfg.renorm { weights.iter().sum() } else { 1. };
    if norm == 0. {
        return Err("empty expert mixture".into());
    }
    for w in &mut weights {
        *w = (*w / norm) * cfg.scale;
    }
    Ok(Route { ids, weights })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Job {
    row: usize,
    slot: usize,
    expert: usize,
}

// Each wire carries token-major slots in ascending order in both directions,
// even when multiple assignments of a single row go to the same peer.
struct Placement {
    wires: [Vec<Job>; 4],
}

impl Placement {
    fn new(cfg: Layout, routes: &[Route], sources: &[usize]) -> Result<Self> {
        if sources.len() != routes.len() || sources.is_empty() || cfg.experts == 0 {
            return Err("invalid EP rows".into());
        }
        let mut wires: [Vec<Job>; 4] = Default::default();
        for (row, (&source, route)) in sources.iter().zip(routes).enumerate() {
            if source > 1 || route.ids.len() != cfg.topk || route.weights.len() != cfg.topk {
                return Err("invalid EP source or fanout".into());
            }
            for (k, &expert) in route.ids.iter().enumerate() {
                if expert >= cfg.experts || route.ids[..k].contains(&expert) {
                    return Err("invalid EP expert".into());
                }
                let owner = expert / (cfg.experts / 2);
                wires[2 * source + owner].push(Job {
                    row,
                    slot: row * cfg.topk + k,
                    expert,
                });
            }
        }
        Ok(Self { wires })
    }

    fn matrix(&self) -> [usize; 4] {
        self.wires.each_ref().map(Vec::len)
    }

    fn inbound(&self, rank: usize) -> Vec<Job> {
        [self.wires[rank].as_slice(), &self.wires[2 + rank]].concat()
    }

    fn restore(&self, cfg: Layout, returned: &[Vec<u16>; 4]) -> Result<Vec<u16>> {
        let mut slots = vec![0; self.matrix().iter().sum::<usize>() * cfg.width];
        for (jobs, rows) in self.wires.iter().zip(returned) {
            if rows.len() != jobs.len() * cfg.width {
                return Err("short EP return".into());
            }
            for (job, row) in jobs.iter().zip(rows.chunks_exact(cfg.width)) {
                let start = job.slot * cfg.width;
                slots[start..start + cfg.width].copy_from_slice(row);
            }
        }
        Ok(slots)
    }
}

fn gather(input: &[u16], width: usize, rows: impl Iterator<Item = usize>) -> Vec<u16> {
    rows.flat_map(|i| &input[i * width..(i + 1) * width])
        .copied()
        .collect()
}

fn combine(cfg: Layout, routes: &[Route], slots: &[u16], shared: &[u16]) -> Result<Vec<u16>> {
    let size = routes.len() * cfg.width;
    if slots.len() != size * cfg.topk || shared.len() != size * usize::from(cfg.shared > 0) {
        return Err("wrong expert result dimensions".into());
    }
    let mut output = Vec::with_capacity(size);
    for (row, route) in routes.iter().enumerate() {
        for col in 0..cfg.width {
            let sum: f32 = route
                .weights
                .iter()
                .enumerate()
                .map(|(k, &w)| {
                    let slot = row * cfg.topk + k;
                    w * widen(slots[slot * cfg.width + col])
                })
                .sum();
            let value =
                widen(narrow(sum)) + shared.get(row * cfg.width + col).map_or(0., |&v| widen(v));
            if !value.is_finite() {
                return Err("nonfinite expert output".into());
            }
            output.push(narrow(value));
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests;
