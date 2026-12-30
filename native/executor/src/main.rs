use std::process::ExitCode;

fn main() -> ExitCode {
    match sgl_executor::run(std::env::args().skip(1)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reason) => {
            eprintln!("sgl-executor: {reason}");
            ExitCode::FAILURE
        }
    }
}
