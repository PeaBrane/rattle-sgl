//! A single-use device process. No request policy lives in the model plugin.
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(any(feature = "gpu", test))]
mod pack;

use sgl_device::{Backend, Mock, Mode};
use std::process::ExitCode;

const USAGE: &str =
    "usage: sgl-executor --model mock|DIRECTORY [--mode compute|tier|spec|pd] [--port PORT]";

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut mode = Mode::Compute;
    let mut port = 0;
    let mut model = None;
    while let Some(flag) = args.next() {
        let value = args.next().ok_or(USAGE)?;
        match flag.as_str() {
            "--model" if !value.is_empty() => model = Some(value),
            "--port" => port = value.parse().map_err(|_| USAGE)?,
            "--mode" => {
                mode = match value.as_str() {
                    "compute" => Mode::Compute,
                    "tier" => Mode::Tier,
                    "spec" => Mode::Spec,
                    "pd" => Mode::Pd,
                    _ => return Err(USAGE.into()),
                }
            }
            _ => return Err(USAGE.into()),
        }
    }
    let model = model.ok_or(USAGE)?;
    if model != "mock" {
        #[cfg(not(feature = "gpu"))]
        return Err("build with --features gpu to load a model".into());
        #[cfg(all(feature = "gpu", not(feature = "nixl")))]
        if mode == Mode::Pd {
            return Err("PD requires --features nixl".into());
        }
    }
    sgl_device::serve(mode, port, |layout| -> Result<Box<dyn Backend>, String> {
        if model == "mock" {
            return Ok(Box::new(Mock::new(layout)));
        }
        #[cfg(feature = "gpu")]
        {
            // A panic can interrupt the plugin between submission and its
            // fence. No unwinding may release live buffers on another lane.
            let report = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                report(info);
                std::process::abort();
            }));
            gpu::start(&model, mode, layout)
        }
        #[cfg(not(feature = "gpu"))]
        unreachable!()
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("sgl-executor: {reason}");
            ExitCode::FAILURE
        }
    }
}
