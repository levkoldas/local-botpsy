use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::process::ExitCode;

use botpsy::{Checkpoint, Model};
use clap::{Parser, Subcommand};

type Result = std::result::Result<(), Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    name = "inspect",
    about = "Check a BotPsy checkpoint or inspect backend hardware"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Check the pinned checkpoint's size and SHA-256 without starting a backend
    Checkpoint {
        #[arg(value_name = "PATH")]
        path: PathBuf,
    },
    /// List compatible Vulkan devices without opening a checkpoint
    Devices,
    /// Preview CPU worker selection without opening a checkpoint or starting a pool
    CpuWorkers {
        /// Validate a specific worker count instead of selecting automatically
        #[arg(long, value_name = "N")]
        threads: Option<NonZeroUsize>,
    },
}

fn list_devices() -> Result {
    let devices = Model::vulkan_devices()?;
    let mut output = io::stdout().lock();
    for device in devices {
        writeln!(
            output,
            "{}\t{}\t{}\t{}",
            device.uuid, device.class, device.device_local_bytes, device.name
        )?;
    }
    output.flush()?;
    Ok(())
}

fn list_cpu_workers(threads: Option<NonZeroUsize>) -> Result {
    let workers = Model::cpu_workers(threads)?;
    let mut output = io::stdout().lock();
    writeln!(output, "{}\t{}", workers.threads, workers.logical_cpus)?;
    output.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match Cli::parse().command {
        Command::Checkpoint { path } => report(Checkpoint::verify(&path)),
        Command::Devices => report(list_devices()),
        Command::CpuWorkers { threads } => report(list_cpu_workers(threads)),
    }
}

fn report(result: std::result::Result<(), impl std::fmt::Display>) -> ExitCode {
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("inspect: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;

    use super::*;

    #[test]
    fn checkpoint_preserves_non_utf8_paths_without_inference_flags() {
        let path = OsString::from_vec(vec![b'x', 0xff]);
        let args = ["inspect".into(), "checkpoint".into(), path.clone()];
        let Command::Checkpoint { path: parsed } =
            Cli::try_parse_from(args.clone()).unwrap().command
        else {
            panic!("expected checkpoint command");
        };
        assert_eq!(parsed.as_os_str(), path);
        assert!(Cli::try_parse_from(["inspect", "checkpoint"]).is_err());
        assert!(Cli::try_parse_from(args.into_iter().chain(["--quick".into()])).is_err());
        assert!(Cli::try_parse_from(["inspect", "devices", "unused.gguf"]).is_err());
    }
}
