//! Single lane, one lifetime for attention, convolution and recurrent state.
use super::driver::{
    Arg::{self, I32, Ptr},
    Buffer, Device, Staging,
};
use super::nemo_weights::{self, Mixer, Weights};
use sgl_device::{Backend, Row};
use std::sync::Mutex;
pub(crate) const SOURCE: &str = concat!(
    include_str!("nemo.cu"),
    "\n",
    include_str!("nemo_mamba.cu"),
    "\n",
    include_str!("nemo_moe.cu")
);
const H: usize = 2688;
const V: usize = 131072;
const CHUNK: usize = 1024;
const LIMIT: usize = 1616;
type Result<T> = std::result::Result<T, String>;
enum State {
    Attention { key: Buffer, value: Buffer },
    Recurrent { history: Buffer, state: Buffer },
    Stateless,
}
struct Model {
    device: Device,
    weights: Weights,
    layers: Vec<State>,
    cursor: Option<usize>,
    staging: Staging,
    tokens: Buffer,
    prediction: Buffer,
    hidden: Buffer,
    residual: Buffer,
    proj: Buffer,
    wide: Buffer,
    xbc: Buffer,
    steps: Buffer,
    routes: Buffer,
    mix: Buffer,
    middle: Buffer,
    experts: Buffer,
    logits: Buffer,
}
/// # Safety
/// Caller retains immutable weights in GPU zero's primary context through drop.
pub(crate) unsafe fn start(weights: &serde_json::Value) -> Result<Box<dyn Backend>> {
    let d = Device::new(0, SOURCE)?;
    let weights = unsafe { nemo_weights::load(&d, weights)? };
    let mut layers = Vec::new();
    for (_, m) in &weights.layers {
        layers.push(match m {
            Mixer::Attention { .. } => State::Attention {
                key: d.alloc(LIMIT * 512)?,
                value: d.alloc(LIMIT * 512)?,
            },
            Mixer::Mamba { .. } => State::Recurrent {
                history: d.alloc(3 * 6144 * 2)?,
                state: d.alloc(4096 * 128 * 4)?,
            },
            Mixer::Experts { .. } => State::Stateless,
        });
    }
    let bf = |width| d.alloc(CHUNK * width * 2);
    Ok(Box::new(Lane(Mutex::new(Model {
        layers,
        weights,
        cursor: Some(0),
        staging: d.staging(CHUNK * 4, 1)?,
        tokens: d.alloc(CHUNK * 4)?,
        prediction: d.alloc(4)?,
        hidden: bf(H)?,
        residual: bf(H)?,
        proj: bf(10304)?,
        wide: bf(4096)?,
        xbc: bf(6144)?,
        steps: d.alloc(CHUNK * 128 * 4)?,
        routes: d.alloc(CHUNK * 6 * 4)?,
        mix: d.alloc(CHUNK * 6 * 4)?,
        middle: bf(6 * 1856)?,
        experts: bf(6 * H)?,
        logits: d.alloc(V * 2)?,
        device: d,
    }))))
}
fn p(buffer: &Buffer) -> Arg {
    Ptr(buffer.addr())
}
impl Model {
    fn run(&self, n: usize, start: usize) -> Result<()> {
        let d = &self.device;
        let h = &self.hidden;
        let proj = &self.proj;
        let wide = &self.wide;
        let t = n as u32;
        let offset = start as i32;
        // Launch dimensions match the three NVRTC units. All sublayers execute
        // on one stream, so their scratch storage can be aliased.
        let launch = |name: &str, x, y, b, args: &[Arg]| unsafe {
            d.launch(name, [x, y, 1], [b, 1, 1], args)
        };
        launch(
            "nemo_embed",
            t,
            1,
            256,
            &[p(&self.tokens), p(&self.weights.embed), p(&self.residual)],
        )?;
        let norm = |weight: &Buffer, add: bool| {
            launch(
                "nemo_add_norm",
                t,
                1,
                128,
                &[p(h), p(&self.residual), p(weight), I32(add as i32)],
            )
        };
        for (index, ((weight, mixer), state)) in
            self.weights.layers.iter().zip(&self.layers).enumerate()
        {
            norm(weight, index != 0)?;
            match (mixer, state) {
                (Mixer::Attention { q, k, v, o }, State::Attention { key, value }) => {
                    d.linear(h, q, proj, n, H, 4096)?;
                    d.project((h, 0), k, (key, start * 512), n, H, 256)?;
                    d.project((h, 0), v, (value, start * 512), n, H, 256)?;
                    launch(
                        "nemo_attention",
                        t,
                        32,
                        128,
                        &[p(proj), p(key), p(value), p(wide), I32(offset)],
                    )?;
                    d.linear(wide, o, h, n, 4096, H)?;
                }
                (
                    Mixer::Mamba {
                        input,
                        conv,
                        bias,
                        dt,
                        a,
                        d: skip,
                        norm,
                        output,
                    },
                    State::Recurrent { history, state },
                ) => {
                    d.linear(h, input, proj, n, H, 10304)?;
                    launch(
                        "nemo_conv",
                        49,
                        t,
                        128,
                        &[
                            p(proj),
                            p(conv),
                            p(bias),
                            p(dt),
                            p(a),
                            p(history),
                            p(&self.xbc),
                            p(&self.steps),
                            I32(t as i32),
                            I32(offset),
                        ],
                    )?;
                    launch(
                        "nemo_scan",
                        512,
                        1,
                        256,
                        &[
                            p(&self.xbc),
                            p(&self.steps),
                            p(skip),
                            p(state),
                            p(wide),
                            I32(t as i32),
                            I32(offset),
                        ],
                    )?;
                    launch("nemo_gate_norm", 8, t, 256, &[p(proj), p(norm), p(wide)])?;
                    d.linear(wide, output, h, n, 4096, H)?;
                }
                (
                    Mixer::Experts {
                        router,
                        correction,
                        up,
                        down,
                        shared_up,
                        shared_down,
                    },
                    State::Stateless,
                ) => {
                    let ids = &self.routes;
                    let middle = &self.middle;
                    let experts = &self.experts;
                    launch("nemo_gate", 128, t, 128, &[p(h), p(router), p(&self.steps)])?;
                    launch(
                        "nemo_route",
                        t,
                        1,
                        32,
                        &[p(&self.steps), p(correction), p(ids), p(&self.mix)],
                    )?;
                    if t < 32 {
                        launch(
                            "nemo_up",
                            232,
                            t * 6,
                            256,
                            &[p(h), p(up), p(ids), p(middle)],
                        )?;
                        launch(
                            "nemo_down",
                            336,
                            t * 6,
                            256,
                            &[p(middle), p(down), p(ids), p(experts)],
                        )?;
                    } else {
                        let tiles = 128 * t.div_ceil(128);
                        launch(
                            "nemo_up_tiled",
                            15,
                            tiles,
                            256,
                            &[p(h), p(up), p(ids), p(middle), I32(t as i32)],
                        )?;
                        launch(
                            "nemo_down_tiled",
                            21,
                            tiles,
                            256,
                            &[p(middle), p(down), p(ids), p(experts), I32(t as i32)],
                        )?;
                    }
                    d.linear(h, shared_up, wide, n, H, 3712)?;
                    launch("nemo_relu2", t, 1, 256, &[p(wide)])?;
                    d.linear(wide, shared_down, h, n, 3712, H)?;
                    launch(
                        "nemo_combine",
                        t,
                        1,
                        256,
                        &[p(experts), p(&self.mix), p(h), p(h)],
                    )?;
                }
                _ => return Err("inconsistent hybrid layer state".into()),
            }
        }
        norm(&self.weights.norm, true)?;
        d.project(
            (h, (n - 1) * H * 2),
            &self.weights.head,
            (&self.logits, 0),
            1,
            H,
            V,
        )?;
        launch(
            "nemo_greedy",
            1,
            1,
            256,
            &[p(&self.logits), p(&self.prediction)],
        )
    }

    fn step(&mut self, row: &Row) -> Result<Vec<u32>> {
        let n = row.tokens.len();
        if self.cursor.take() != Some(row.start)
            || n == 0
            || n > CHUNK
            || (row.start != 0 && n != 1)
            || row.start > LIMIT - n
            || row.tokens.iter().any(|&x| x >= V as u32)
        {
            return Err("invalid hybrid forward boundary".into());
        }
        let bytes: Vec<_> = row.tokens.iter().flat_map(|x| x.to_ne_bytes()).collect();
        let (pending, ()) = self.device.predict(
            &self.staging,
            &self.tokens,
            &bytes,
            &self.prediction,
            1,
            || self.run(n, row.start),
        )?;
        let tokens = pending.wait();
        if !matches!(tokens.as_slice(),[x] if *x<V as u32) {
            return Err("invalid or nonfinite Nemotron logits".into());
        }
        self.cursor = Some(row.start + n);
        Ok(tokens)
    }
}

struct Lane(Mutex<Model>);
impl Backend for Lane {
    fn forward(&self, device: usize, rows: &[Row], widths: &[usize]) -> Result<Vec<u32>> {
        if device != 0 || rows.len() != 1 || widths != [0] {
            return Err("Nemotron requires one non-speculative lane".into());
        }
        self.0
            .lock()
            .map_err(|_| "hybrid session poisoned")?
            .step(&rows[0])
    }
    fn copy(&self, _: usize, _: &[(usize, usize)]) -> Result<()> {
        Err("cannot transfer partial hybrid state".into())
    }
    fn tier(&self, _: bool, _: &[(usize, usize)]) -> Result<()> {
        Err("cannot tier partial hybrid state".into())
    }
    fn clear(&self, _: &[(usize, usize)]) -> Result<()> {
        Err("cannot scrub partial hybrid state".into())
    }
    fn eos(&self, id: u32) -> bool {
        matches!(id, 2 | 11)
    }
}
