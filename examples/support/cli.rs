use std::fmt::Display;
use std::num::NonZeroUsize;

use botpsy::{Backend, VulkanDeviceId};
use clap::{Args, CommandFactory, ValueEnum, error::ErrorKind};

#[derive(Clone, Copy, ValueEnum)]
enum BackendName {
    Cpu,
    Vulkan,
}

#[derive(Args)]
pub struct BackendArgs {
    /// Execution backend
    #[arg(long, value_enum)]
    backend: BackendName,
    /// CPU workers (default: up to eight physical cores, respecting detected CPU limits)
    #[arg(long, value_name = "N")]
    threads: Option<NonZeroUsize>,
    /// Vulkan device UUID (32 hexadecimal digits)
    #[arg(long, value_name = "HEX")]
    device_uuid: Option<VulkanDeviceId>,
}

impl BackendArgs {
    pub fn resolve(&self) -> Result<Backend, &'static str> {
        match self.backend {
            BackendName::Cpu if self.device_uuid.is_none() => Ok(Backend::Cpu {
                threads: self.threads,
            }),
            BackendName::Vulkan if self.threads.is_none() => Ok(Backend::Vulkan {
                device_uuid: self.device_uuid,
            }),
            BackendName::Cpu => Err("--device-uuid requires --backend vulkan"),
            BackendName::Vulkan => Err("--threads requires --backend cpu"),
        }
    }
}

pub fn usage_error<C: CommandFactory>(message: impl Display) -> clap::Error {
    C::command().error(ErrorKind::ValueValidation, message)
}
