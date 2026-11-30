use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use crate::artifact;
use crate::cpu::{self, Cpu, CpuSession, CpuWarm};
use crate::model::Rope;
use crate::session::Logical;
use crate::text::Tokenizer;
#[cfg(all(feature = "vulkan", feature = "lab"))]
use crate::vulkan::VulkanLoadOptions;
#[cfg(feature = "vulkan")]
use crate::vulkan::{Device, PreparedVulkan, Vulkan, VulkanSession, VulkanWarm};
use crate::{
    Backend, BackendInfo, CheckpointError, CpuWorkers, Error, Generation, SessionOptions,
    VulkanDevice,
};

#[derive(Clone)]
pub(crate) enum Engine {
    Cpu(Arc<Cpu>),
    #[cfg(feature = "vulkan")]
    Vulkan(Arc<Vulkan>),
}

/// Immutable weights, tokenizer, and shared execution resources for BotPsy.
/// Cloning a model shares those resources without creating a new backend.
#[derive(Clone)]
pub struct Model {
    tokenizer: Tokenizer,
    pub(crate) engine: Engine,
}

/// Verified host weights and tokenizer, reusable to build multiple models.
///
/// Clones share the checkpoint without reading, hashing, or copying it again.
/// Drop any unused handles after creating a Vulkan model to release its host
/// weights, unless a CPU model still uses them.
#[derive(Clone)]
pub struct Checkpoint {
    weights: Arc<artifact::Weights>,
    tokenizer: Tokenizer,
}

impl Checkpoint {
    /// Verify the size and SHA-256 of the pinned GGUF without retaining file contents.
    ///
    /// Checks the header before streaming tensor bytes, using at most 128 KiB of
    /// reusable input storage. Does not parse metadata or initialize a backend.
    /// Returns a [`CheckpointError`] with the caller's path on failure.
    pub fn verify(path: &Path) -> Result<(), CheckpointError> {
        artifact::verify(path).map_err(|failure| CheckpointError::at_path(path, failure))
    }

    /// Read and verify the pinned GGUF without initializing CPU workers or Vulkan.
    /// File, integrity, and metadata failures return a [`CheckpointError`].
    pub fn open(path: &Path) -> Result<Self, CheckpointError> {
        let at_path = |failure| CheckpointError::at_path(path, failure);
        let artifact::Artifact { weights, text } = artifact::load(path).map_err(at_path)?;
        let tokenizer = Tokenizer::from_metadata(text).map_err(at_path)?;
        Ok(Self {
            weights: Arc::new(weights),
            tokenizer,
        })
    }

    /// Borrow or clone the tokenizer independently of the weights.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Initialize the requested backend from this snapshot. Clone the checkpoint first to reuse it.
    pub fn into_model(self, backend: Backend) -> Result<Model, Error> {
        PreparedBackend::resolve(
            backend,
            #[cfg(all(feature = "vulkan", feature = "lab"))]
            VulkanLoadOptions::default(),
        )?
        .attach(self)
    }
}

pub(crate) enum PreparedBackend {
    Cpu(CpuWorkers),
    #[cfg(feature = "vulkan")]
    Vulkan(PreparedVulkan),
}

impl PreparedBackend {
    pub(crate) fn resolve(
        backend: Backend,
        #[cfg(all(feature = "vulkan", feature = "lab"))] options: VulkanLoadOptions,
    ) -> Result<Self, Error> {
        match backend {
            Backend::Cpu { threads } => Model::cpu_workers(threads).map(Self::Cpu),
            #[cfg(feature = "vulkan")]
            Backend::Vulkan { device_uuid } => PreparedVulkan::new(
                device_uuid,
                #[cfg(feature = "lab")]
                options,
            )
            .map(Self::Vulkan),
            #[cfg(not(feature = "vulkan"))]
            Backend::Vulkan { .. } => Err(Error::VulkanDisabled),
        }
    }

    pub(crate) fn load(self, path: &Path) -> Result<Model, Error> {
        self.attach(Checkpoint::open(path)?)
    }

    pub(crate) fn attach(self, checkpoint: Checkpoint) -> Result<Model, Error> {
        let Checkpoint { weights, tokenizer } = checkpoint;
        let engine = match self {
            Self::Cpu(workers) => {
                Engine::Cpu(Arc::new(Cpu::new(weights, Rope::shared()?, workers)?))
            }
            #[cfg(feature = "vulkan")]
            Self::Vulkan(prepared) => Engine::Vulkan(Arc::new(prepared.load(weights)?)),
        };
        Ok(Model { tokenizer, engine })
    }
}

impl Model {
    /// Prepare the requested backend, then verify and load the pinned publisher GGUF at `path`.
    ///
    /// The caller supplies a local checkpoint file. This function never downloads it.
    ///
    /// Before opening the checkpoint, this validates the CPU worker count or
    /// queries the Vulkan buffer requirements for direct mapping or staged upload.
    /// Vulkan creates the selected buffers and allocates memory after verification.
    /// Checkpoint failures are reported as [`Error::Checkpoint`].
    pub fn load(path: &Path, backend: Backend) -> Result<Self, Error> {
        PreparedBackend::resolve(
            backend,
            #[cfg(all(feature = "vulkan", feature = "lab"))]
            VulkanLoadOptions::default(),
        )?
        .load(path)
    }

    /// Select CPU workers without opening a checkpoint or starting a pool.
    ///
    /// `None` runs the automatic selection used by [`Backend::Cpu`]. An
    /// explicit request is checked against the calling thread's affinity
    /// without probing core topology. The result is a snapshot, not a
    /// reservation; loading checks the calling thread again.
    ///
    /// ```
    /// let selected = botpsy::Model::cpu_workers(None)?;
    /// assert!(selected.threads <= selected.logical_cpus);
    /// # Ok::<(), botpsy::Error>(())
    /// ```
    pub fn cpu_workers(requested: Option<NonZeroUsize>) -> Result<CpuWorkers, Error> {
        cpu::workers(requested)
    }

    /// List hardware devices meeting the Vulkan backend's static requirements, in selection order.
    /// This does not create a logical device, probe optional kernel features,
    /// or check free memory or a session's context size.
    /// A loadable runtime with no compatible driver or device returns an empty list.
    /// A build without Vulkan support returns [`Error::VulkanDisabled`].
    pub fn vulkan_devices() -> Result<Vec<VulkanDevice>, Error> {
        #[cfg(feature = "vulkan")]
        return Device::discover();
        #[cfg(not(feature = "vulkan"))]
        return Err(Error::VulkanDisabled);
    }

    /// Report the actual CPU worker count or borrow the selected Vulkan device.
    ///
    /// ```
    /// use botpsy::{BackendInfo, Model};
    ///
    /// fn describe(model: &Model) {
    ///     match model.backend() {
    ///         BackendInfo::Cpu { threads } => println!("{threads} CPU workers"),
    ///         BackendInfo::Vulkan { device } => println!("{} ({})", device.name, device.uuid),
    ///     }
    /// }
    /// ```
    pub fn backend(&self) -> BackendInfo<'_> {
        match &self.engine {
            Engine::Cpu(cpu) => BackendInfo::Cpu {
                threads: cpu.threads(),
            },
            #[cfg(feature = "vulkan")]
            Engine::Vulkan(vk) => BackendInfo::Vulkan { device: vk.info() },
        }
    }

    /// Borrow or clone this model's tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Allocate an independent empty context backed by this model.
    /// The returned session owns its backend reference and can outlive this handle.
    pub fn new_session(&self, options: SessionOptions) -> Result<Session, Error> {
        let logical = Logical::new(options.context_len)?;
        let engine = match &self.engine {
            Engine::Cpu(cpu) => Live::Cpu(CpuSession::new(Arc::clone(cpu), options)?),
            #[cfg(feature = "vulkan")]
            Engine::Vulkan(vk) => Live::Vulkan(VulkanSession::new(Arc::clone(vk), options)?),
        };
        Ok(Session { logical, engine })
    }
}

pub(crate) enum Live {
    Cpu(CpuSession),
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanSession),
}

impl Live {
    fn check_health(&self) -> Result<(), Error> {
        match self {
            Self::Cpu(_) => Ok(()),
            #[cfg(feature = "vulkan")]
            Self::Vulkan(vk) => vk.check_health(),
        }
    }
}

macro_rules! backend {
    ($session:expr, $method:ident $(, $arg:expr)*) => {
        match $session {
            Live::Cpu(cpu) => cpu.$method($($arg),*),
            #[cfg(feature = "vulkan")]
            Live::Vulkan(vk) => vk.$method($($arg),*),
        }
    };
}

/// Independent mutable text state. A backend failure poisons the session unless
/// the operation documents that the failure leaves it usable.
/// A session keeps the model's execution resources alive after the [`Model`] is dropped.
pub struct Session {
    pub(crate) logical: Logical,
    pub(crate) engine: Live,
}

impl Session {
    /// Length of the complete logical prefix, including any emitted pending token.
    pub fn len(&self) -> usize {
        self.logical.len
    }

    /// Maximum logical context length. Prompt and generated tokens share this capacity.
    pub fn capacity(&self) -> usize {
        self.logical.capacity
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear the context without reallocating it and restart sampling with the original seed.
    /// A healthy empty session needs no backend work; a poisoned session cannot be reset.
    pub fn clear(&mut self) -> Result<(), Error> {
        self.logical.clear(|| backend!(&mut self.engine, clear))
    }

    /// Save a nonempty prefix for explicit rollback, without copying the KV cache.
    ///
    /// The returned guard borrows this session exclusively. It can extend the
    /// prefix or restore it with [`SessionCheckpoint::reset`]. Capturing an
    /// empty context returns [`Error::EmptySession`]; use [`Session::clear`]
    /// to return to an empty context instead. If allocating the snapshot or
    /// recording its Vulkan copy runs out of memory or hits a Vulkan buffer
    /// or allocation limit, the session is unchanged and remains usable.
    /// Other backend failures poison the session without changing its logical prefix.
    pub fn checkpoint(&mut self) -> Result<SessionCheckpoint<'_>, Error> {
        self.logical.check()?;
        if self.is_empty() {
            return Err(Error::EmptySession);
        }
        let state = if self.len() == self.capacity() && !backend!(&self.engine, has_pending) {
            // The guard cannot clear the session, append or generate any
            // tokens, or forward a pending token through logits().
            self.logical.complete(self.engine.check_health())?;
            SavedState::Unchanged
        } else {
            match &mut self.engine {
                // CPU capture only reads live state, including on allocation failure.
                Live::Cpu(cpu) => SavedState::Cpu(cpu.capture_warm()?),
                #[cfg(feature = "vulkan")]
                Live::Vulkan(vk) => SavedState::Vulkan(self.logical.complete(vk.capture_warm())??),
            }
        };
        let len = self.logical.len;
        let eos = self.logical.eos;
        Ok(SessionCheckpoint {
            session: self,
            state,
            len,
            eos,
        })
    }

    /// Append the complete token slice, or reject it before mutating the context.
    ///
    /// If the slice will not fit, returns [`Error::ContextFull`] without
    /// inspecting its token IDs. A slice that fits can still fail with
    /// [`Error::InvalidToken`] before any token is appended.
    pub fn append(&mut self, ids: &[u32]) -> Result<(), Error> {
        self.logical.check_append(ids)?;
        if !ids.is_empty() {
            self.logical
                .complete(backend!(&mut self.engine, append, ids))?;
            self.logical.appended(ids.len());
        }
        Ok(())
    }

    /// Write the raw, unpenalized full-vocabulary logits after the logical prefix.
    ///
    /// Inspection can forward a pending generated token without consuming a
    /// draw or changing the logical prefix. A later [`Self::append`] then
    /// runs without that token in its batch, so its floating-point results
    /// need not be bitwise identical to an append without inspection.
    ///
    /// The output is invalid on error. A resource or mapping failure when
    /// setting up Vulkan's first readback leaves the session usable. Other
    /// backend failures, including nonfinite scores, poison the session.
    pub fn logits(&mut self, out: &mut [f32]) -> Result<(), Error> {
        self.logical.check_logits(out.len())?;
        match &mut self.engine {
            Live::Cpu(cpu) => {
                let can_generate = !self.logical.eos && self.logical.len < self.logical.capacity;
                self.logical.complete(cpu.logits(out, can_generate))
            }
            #[cfg(feature = "vulkan")]
            Live::Vulkan(vk) => self.logical.complete(vk.logits(out))?,
        }
    }

    /// Generate until the output is full, an EOS is emitted, or capacity is reached.
    /// Only `out[..written]` is modified on success. The output is invalid on error.
    pub fn generate(&mut self, out: &mut [u32]) -> Result<Generation, Error> {
        let n = self.logical.generation_limit(out.len())?;
        let written = if n == 0 {
            0
        } else {
            self.logical
                .complete(backend!(&mut self.engine, generate, &mut out[..n]))?
        };
        Ok(self.logical.emitted(&out[..written]))
    }
}

enum SavedState {
    Unchanged,
    Cpu(CpuWarm),
    #[cfg(feature = "vulkan")]
    Vulkan(VulkanWarm),
}

/// An exclusive session borrow that supports restoring a saved prefix.
///
/// Only the mutable inference and sampling state is copied. At full capacity
/// with no pending token, there is nothing to copy. The prefix's KV entries
/// remain in the session. Dropping the guard keeps the current branch; it does
/// not roll back.
///
/// ```compile_fail,E0499
/// # fn example(session: &mut botpsy::Session) -> Result<(), botpsy::Error> {
/// let mut checkpoint = session.checkpoint()?;
/// session.clear()?; // Cannot overwrite the saved prefix while borrowed.
/// checkpoint.reset()?;
/// # Ok(())
/// # }
/// ```
pub struct SessionCheckpoint<'a> {
    session: &'a mut Session,
    state: SavedState,
    len: usize,
    eos: bool,
}

impl SessionCheckpoint<'_> {
    /// Restore the captured prefix, including pending token, EOS state,
    /// repetition history, and sampling draw index. May be called repeatedly.
    ///
    /// Does not replay the prefix or consume a draw. A poisoned session cannot
    /// be restored; a backend failure during restore also poisons the session.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.session.logical.check()?;
        let result = match (&mut self.session.engine, &self.state) {
            (engine, SavedState::Unchanged) => engine.check_health(),
            (Live::Cpu(cpu), SavedState::Cpu(saved)) => cpu.restore_warm(saved),
            #[cfg(feature = "vulkan")]
            (Live::Vulkan(vk), SavedState::Vulkan(saved)) => vk.restore_warm(saved),
            #[cfg(feature = "vulkan")]
            _ => unreachable!("the guard borrows its originating session exclusively"),
        };
        self.session.logical.complete(result)?;
        self.session.logical.len = self.len;
        self.session.logical.eos = self.eos;
        Ok(())
    }

    /// Length of the current logical prefix, not the saved prefix.
    pub fn len(&self) -> usize {
        self.session.len()
    }

    /// Whether the current logical prefix is empty.
    pub fn is_empty(&self) -> bool {
        self.session.is_empty()
    }

    /// Capacity of the underlying session.
    pub fn capacity(&self) -> usize {
        self.session.capacity()
    }

    /// Extend the current branch. See [`Session::append`].
    pub fn append(&mut self, ids: &[u32]) -> Result<(), Error> {
        self.session.append(ids)
    }

    /// Generate on the current branch. See [`Session::generate`].
    pub fn generate(&mut self, out: &mut [u32]) -> Result<Generation, Error> {
        self.session.generate(out)
    }

    /// Inspect the current branch. See [`Session::logits`].
    pub fn logits(&mut self, out: &mut [f32]) -> Result<(), Error> {
        self.session.logits(out)
    }

    /// Save the current branch as a nested checkpoint. See [`Session::checkpoint`].
    pub fn checkpoint(&mut self) -> Result<SessionCheckpoint<'_>, Error> {
        self.session.checkpoint()
    }

    #[cfg(feature = "lab")]
    #[doc(hidden)]
    pub fn force_next(&mut self, id: u32) -> Result<u32, Error> {
        crate::lab::force_next(self.session, id)
    }
}

const _: fn() = || {
    fn send_sync<T: Send + Sync>() {}
    send_sync::<Model>();
    send_sync::<Checkpoint>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn impossible_cpu_worker_request_is_rejected_before_open() {
        let threads = std::num::NonZeroUsize::new(usize::MAX);
        assert!(matches!(
            Model::cpu_workers(threads),
            Err(Error::CpuWorkerLimit { requested, available })
                if Some(requested) == threads && available < requested
        ));
        assert!(matches!(
            Model::load(Path::new(""), Backend::Cpu { threads }),
            Err(Error::CpuWorkerLimit { requested, available })
                if Some(requested) == threads && available < requested
        ));
    }

    #[test]
    fn public_loaders_report_the_original_path_and_os_error() {
        use std::error::Error as StdError;
        use std::io;
        use std::num::NonZeroUsize;
        use std::os::unix::ffi::OsStrExt;

        // A path beneath a regular file always fails before reading or hashing.
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("Cargo.toml")
            .join(std::ffi::OsStr::from_bytes(b"model-\xff.gguf"));
        let backend = Backend::Cpu {
            threads: NonZeroUsize::new(1),
        };
        let check_source = |error: &dyn StdError| {
            let failure = error.source().unwrap();
            assert!(failure.downcast_ref::<crate::CheckpointFailure>().is_some());
            let os_error = failure
                .source()
                .unwrap()
                .downcast_ref::<io::Error>()
                .unwrap();
            assert_eq!(os_error.kind(), io::ErrorKind::NotADirectory);
        };
        for checkpoint in [
            Checkpoint::verify(&path).unwrap_err(),
            Checkpoint::open(&path).err().unwrap(),
            Tokenizer::open(&path).err().unwrap(),
        ] {
            check_source(&checkpoint);
            assert_eq!(checkpoint.path, path);
        }
        let error = Model::load(&path, backend).err().unwrap();
        check_source(&error);
        let Error::Checkpoint(checkpoint) = error else {
            panic!("expected a checkpoint error");
        };
        assert_eq!(checkpoint.path, path);
    }

    #[cfg(not(feature = "vulkan"))]
    #[test]
    fn requested_vulkan_never_falls_through_to_artifact_or_cpu() {
        let err = Model::load(Path::new(""), Backend::Vulkan { device_uuid: None })
            .err()
            .unwrap();
        assert!(matches!(err, Error::VulkanDisabled));
        assert!(matches!(
            Model::vulkan_devices(),
            Err(Error::VulkanDisabled)
        ));
    }
}
