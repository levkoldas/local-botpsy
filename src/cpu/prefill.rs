use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::mem::MaybeUninit;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::sync::Arc;

use half::{f16, slice::HalfFloatSliceExt};
use rayon::join;
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice, ParallelSliceMut};

use super::exact::ExactProducts;
use super::execute::{
    BATCH, BatchPack, CacheElement, Columns, Cpu, Execution, Math, Projection, Q_PER_KV, SplitKv,
    StateRow, Write, attend, gdn_beta, gdn_gate,
};
#[cfg(target_arch = "x86_64")]
use super::execute::{IntegerPlan, QUALIFIED_INT8_CONTEXT};
#[cfg(any(test, feature = "lab"))]
use super::execute::{QUERY_TILE, attend_query_tile};
#[cfg(feature = "lab")]
use super::quant::Dot;
#[cfg(any(target_arch = "x86_64", test))]
use crate::Sampler;
use crate::artifact::{Attention, Gdn, Mixer};
use crate::model::{
    CONV, FFN, G_DIM, G_HEADS, HEAD, HIDDEN, KV_HEADS, LAYERS, LINEAR, Q_HEADS, ROTARY_PAIRS,
    SIGMOID_TAIL_THRESHOLD, filled, reserved, silu, silu_regular,
};
use crate::sampling::{
    History, HistoryWindow, TOP, WideSampler, copy_validated_logits, validate_logits,
};
use crate::session::{SamplingPlan, SamplingRoute, is_eos};
use crate::{Error, MAX_CONTEXT, SamplingOptions, SessionOptions, VOCAB_SIZE};

#[cfg(test)]
const ATTENTION_LAYERS: usize = LAYERS / 4;
const QUERY: usize = Q_HEADS * 2 * HEAD;
const KV: usize = KV_HEADS * HEAD;
const QUERY_GROUP: usize = Q_PER_KV * 2 * HEAD;
const OUTPUT_GROUP: usize = Q_PER_KV * HEAD;
const TAPS: usize = 4;

pub(crate) struct CpuSession {
    cpu: Arc<Cpu>,
    live: SessionState,
    #[cfg(feature = "lab")]
    oracle: Option<Dot>,
    #[cfg(target_arch = "x86_64")]
    integer: IntegerPlan,
}

struct SessionState {
    state: State,
    sampling: CpuSampling,
    pending: Option<u32>,
    generated: u64,
    seed: u64,
}

enum CpuSampling {
    Native {
        width: usize,
        history: Option<History>,
        settings: SamplingOptions,
        // A raw readout also computes the next choice at the current draw
        // index. Only generation or teacher forcing commits it.
        readout_choice: Option<u32>,
    },
    Wide {
        logits: Vec<f32>,
        // A validated row for the forwarded prefix, not its pending token.
        valid: bool,
        sampler: WideSampler,
    },
    #[cfg(feature = "lab")]
    ReadoutOnly,
}

impl CpuSampling {
    fn new(plan: SamplingPlan, #[cfg(feature = "lab")] readout_only: bool) -> Result<Self, Error> {
        #[cfg(feature = "lab")]
        if readout_only {
            return Ok(Self::ReadoutOnly);
        }
        let width = match plan.route {
            SamplingRoute::Argmax => 1,
            SamplingRoute::Bounded(width) => width,
            SamplingRoute::Wide(_) => {
                return Ok(Self::Wide {
                    logits: filled("CPU wide sampling logits", VOCAB_SIZE, 0.0)?,
                    valid: false,
                    sampler: WideSampler::new(plan)?,
                });
            }
        };
        Ok(Self::Native {
            width,
            history: History::new(plan)?,
            settings: plan.settings,
            readout_choice: None,
        })
    }
}

#[derive(Clone, Copy)]
enum Forward {
    Append,
    Decode,
}

impl CpuSession {
    pub(crate) fn new(cpu: Arc<Cpu>, opts: SessionOptions) -> Result<Self, Error> {
        if !(1..=MAX_CONTEXT).contains(&opts.context_len) {
            return Err(Error::InvalidContext(opts.context_len));
        }
        Self::with_layout(
            cpu,
            opts,
            opts.context_len.min(BATCH),
            LAYERS,
            #[cfg(feature = "lab")]
            None,
            #[cfg(feature = "lab")]
            false,
        )
    }

    fn with_layout(
        cpu: Arc<Cpu>,
        opts: SessionOptions,
        batch: usize,
        layers: usize,
        #[cfg(feature = "lab")] oracle: Option<Dot>,
        #[cfg(feature = "lab")] f32_cache: bool,
    ) -> Result<Self, Error> {
        let plan = SamplingPlan::new(opts.sampler)?;
        #[cfg(target_arch = "x86_64")]
        let integer = {
            let selected =
                opts.sampler == Sampler::default() && opts.context_len <= QUALIFIED_INT8_CONTEXT;
            #[cfg(feature = "lab")]
            let selected = selected && oracle.is_none();
            if selected {
                cpu.sampled_integer
            } else {
                IntegerPlan::default()
            }
        };
        Ok(Self {
            cpu,
            live: SessionState {
                state: State::new(
                    opts.context_len,
                    batch,
                    layers,
                    #[cfg(feature = "lab")]
                    f32_cache,
                )?,
                sampling: CpuSampling::new(
                    plan,
                    #[cfg(feature = "lab")]
                    oracle.is_some(),
                )?,
                pending: None,
                generated: 0,
                seed: opts.seed,
            },
            #[cfg(feature = "lab")]
            oracle,
            #[cfg(target_arch = "x86_64")]
            integer,
        })
    }

    pub(crate) fn clear(&mut self) -> Result<(), Error> {
        self.live.clear();
        Ok(())
    }

    pub(crate) fn has_pending(&self) -> bool {
        self.live.pending.is_some()
    }

    pub(crate) fn append(&mut self, ids: &[u32]) -> Result<(), Error> {
        if !ids.is_empty() {
            self.install(Forward::Append, |live, exec| live.append(exec, ids));
        }
        Ok(())
    }

    pub(crate) fn logits(&mut self, out: &mut [f32], can_generate: bool) -> Result<(), Error> {
        if out.is_empty() {
            return Ok(());
        }
        if self.live.pending.is_none()
            && let CpuSampling::Wide {
                logits,
                valid: true,
                ..
            } = &self.live.sampling
        {
            out.copy_from_slice(logits);
            return Ok(());
        }
        self.install(Forward::Decode, |live, exec| {
            live.consume_pending(exec);
            let hidden = &live.state.final_hidden.0;
            match &mut live.sampling {
                CpuSampling::Wide { logits, valid, .. } => {
                    project_vocab(exec, hidden, logits);
                    copy_validated_logits(out, logits)?;
                    *valid = true;
                    Ok(())
                }
                CpuSampling::Native {
                    width,
                    history,
                    settings,
                    readout_choice,
                } if can_generate && readout_choice.is_none() => {
                    let history = history.as_ref();
                    let chosen = if *width == 1 {
                        exec.rank_to::<1>(hidden, history, 1, out).greedy()?
                    } else {
                        exec.rank_to::<TOP>(hidden, history, *width, out).sample(
                            *settings,
                            *width,
                            live.seed,
                            live.generated,
                        )?
                    };
                    *readout_choice = Some(chosen);
                    Ok(())
                }
                _ => {
                    project_vocab(exec, hidden, out);
                    validate_logits(out)
                }
            }
        })
    }

    pub(crate) fn generate(&mut self, mut out: &mut [u32]) -> Result<usize, Error> {
        if out.is_empty() {
            return Ok(0);
        }
        let mut written = 0;
        if let Some(choice) = self.live.take_readout_choice() {
            out[0] = choice;
            self.live.remember(choice);
            if out.len() == 1 || is_eos(choice) {
                return Ok(1);
            }
            written = 1;
            out = &mut out[1..];
        }
        self.install(Forward::Decode, |live, exec| live.generate(exec, out))
            .map(|remaining| written + remaining)
    }

    // Projection and forwarding run in the model's pool. Committing a
    // cached next ID needs neither.
    fn install<T: Send>(
        &mut self,
        phase: Forward,
        run: impl FnOnce(&mut SessionState, Execution<'_>) -> T + Send,
    ) -> T {
        let exec = Self::execution(
            &self.cpu,
            #[cfg(feature = "lab")]
            self.oracle.as_ref(),
            #[cfg(target_arch = "x86_64")]
            self.integer,
            phase,
        );
        let live = &mut self.live;
        self.cpu.pool.install(|| run(live, exec))
    }

    fn execution<'a>(
        cpu: &'a Cpu,
        #[cfg(feature = "lab")] oracle: Option<&'a Dot>,
        #[cfg(target_arch = "x86_64")] integer: IntegerPlan,
        phase: Forward,
    ) -> Execution<'a> {
        #[cfg(feature = "lab")]
        if let Some(dot) = oracle {
            return cpu.reference(dot);
        }
        let exec = cpu.fast();
        #[cfg(target_arch = "x86_64")]
        let exec = exec.with_integer(match phase {
            Forward::Append => integer.append,
            Forward::Decode => integer.decode,
        });
        #[cfg(not(target_arch = "x86_64"))]
        let _ = phase;
        exec
    }
}

fn project_vocab(exec: Execution<'_>, hidden: &[f32; HIDDEN], out: &mut [f32]) {
    exec.project(
        hidden,
        [Projection::new(exec.cpu.weights.plan.embedding, out)],
    );
}

impl SessionState {
    fn clear(&mut self) {
        self.state.clear();
        match &mut self.sampling {
            CpuSampling::Native {
                history,
                readout_choice,
                ..
            } => {
                *readout_choice = None;
                if let Some(history) = history {
                    history.clear();
                }
            }
            CpuSampling::Wide { sampler, valid, .. } => {
                *valid = false;
                if let Some(history) = &mut sampler.history {
                    history.clear();
                }
            }
            #[cfg(feature = "lab")]
            CpuSampling::ReadoutOnly => {}
        }
        self.pending = None;
        self.generated = 0;
    }

    fn append(&mut self, exec: Execution<'_>, mut ids: &[u32]) {
        let appended = ids;
        if let Some(pending) = self.pending.take() {
            let mut chunk = [0; BATCH];
            let count = ids.len().min(BATCH - 1);
            chunk[0] = pending;
            chunk[1..=count].copy_from_slice(&ids[..count]);
            self.forward(exec, &chunk[..=count], count == ids.len());
            ids = &ids[count..];
        }
        if !ids.is_empty() {
            self.forward(exec, ids, true);
        }
        match &mut self.sampling {
            CpuSampling::Native { history, .. } => {
                if let Some(history) = history {
                    history.extend(appended);
                }
            }
            CpuSampling::Wide { sampler, .. } => {
                if let Some(history) = &mut sampler.history {
                    history.extend(appended);
                }
            }
            #[cfg(feature = "lab")]
            CpuSampling::ReadoutOnly => {}
        }
    }

    fn generate(&mut self, exec: Execution<'_>, out: &mut [u32]) -> Result<usize, Error> {
        for (i, dst) in out.iter_mut().enumerate() {
            let choice = self.select_next(exec)?;
            *dst = choice;
            self.remember(choice);
            if is_eos(choice) {
                return Ok(i + 1);
            }
        }
        Ok(out.len())
    }

    fn take_readout_choice(&mut self) -> Option<u32> {
        if let CpuSampling::Native { readout_choice, .. } = &mut self.sampling {
            debug_assert!(readout_choice.is_none() || self.pending.is_none());
            readout_choice.take()
        } else {
            None
        }
    }

    fn select_next(&mut self, exec: Execution<'_>) -> Result<u32, Error> {
        self.consume_pending(exec);
        let hidden = &self.state.final_hidden.0;
        match &mut self.sampling {
            CpuSampling::Native {
                width,
                history,
                settings,
                ..
            } => {
                let history = history.as_ref();
                if *width == 1 {
                    exec.rank::<1>(hidden, history, 1).greedy()
                } else {
                    exec.rank::<TOP>(hidden, history, *width).sample(
                        *settings,
                        *width,
                        self.seed,
                        self.generated,
                    )
                }
            }
            CpuSampling::Wide {
                logits,
                valid,
                sampler,
            } => {
                if !*valid {
                    project_vocab(exec, hidden, logits);
                }
                let token = sampler.select(logits, self.seed, self.generated)?;
                *valid = true;
                Ok(token)
            }
            #[cfg(feature = "lab")]
            CpuSampling::ReadoutOnly => Err(Error::BackendUnavailable(
                "CPU scalar references do not generate tokens".into(),
            )),
        }
    }

    fn remember(&mut self, id: u32) {
        self.pending = Some(id);
        match &mut self.sampling {
            CpuSampling::Native { history, .. } => {
                if let Some(history) = history {
                    history.push(id);
                }
            }
            CpuSampling::Wide { sampler, .. } => {
                if let Some(history) = &mut sampler.history {
                    history.push(id);
                }
            }
            #[cfg(feature = "lab")]
            CpuSampling::ReadoutOnly => unreachable!("readout-only sessions do not choose tokens"),
        }
        self.generated += 1;
    }

    fn consume_pending(&mut self, exec: Execution<'_>) {
        if let Some(id) = self.pending.take() {
            self.forward(exec, std::slice::from_ref(&id), true);
        }
    }

    fn forward(&mut self, exec: Execution<'_>, ids: &[u32], read_last: bool) {
        match &mut self.sampling {
            CpuSampling::Native { readout_choice, .. } => *readout_choice = None,
            CpuSampling::Wide { valid, .. } => *valid = false,
            #[cfg(feature = "lab")]
            CpuSampling::ReadoutOnly => {}
        }
        let mut chunks = ids.chunks(self.state.scratch.capacity).peekable();
        while let Some(chunk) = chunks.next() {
            self.state
                .forward(exec, chunk, read_last && chunks.peek().is_none());
        }
    }
}

#[cfg(feature = "lab")]
#[derive(Clone)]
pub struct LayerTrace {
    pub hidden: [f32; HIDDEN],
    pub recurrent: Option<[f32; G_DIM]>,
}

#[cfg(feature = "lab")]
pub struct CpuTrace {
    pub position: usize,
    pub layers: Vec<LayerTrace>,
}

/// Decode state for a fixed prefix, whose KV entries remain in the originating session.
pub(crate) struct CpuWarm {
    position: usize,
    recurrent: Vec<StateRow>,
    conv_and_final_hidden: Vec<f32>,
    history: Option<HistoryWindow>,
    pending: Option<u32>,
    generated: u64,
    readout_choice: Option<u32>,
}

#[cfg(all(feature = "lab", target_arch = "x86_64"))]
impl CpuSession {
    pub(crate) fn use_f32(&mut self) {
        self.integer = IntegerPlan::default();
        self.live.state.scratch.pack = BatchPack::default();
    }

    pub(crate) fn use_integer(&mut self, vnni: bool) -> Result<(), Error> {
        use super::quant::int8::IntegerDot;
        debug_assert!(self.oracle.is_none());
        let dot = if vnni {
            IntegerDot::vnni()
        } else {
            IntegerDot::avx2()
        }
        .ok_or_else(|| {
            Error::BackendUnavailable("requested integer dot ISA is not available".into())
        })?;
        self.integer = IntegerPlan {
            append: Some(dot),
            decode: Some(dot),
        };
        Ok(())
    }

    pub(crate) fn use_vnni_decode_only(&mut self) -> Result<(), Error> {
        use super::quant::int8::IntegerDot;
        debug_assert!(self.oracle.is_none());
        self.integer.decode = Some(IntegerDot::vnni().ok_or_else(|| {
            Error::BackendUnavailable("decode-only integer dot requires AVX-VNNI".into())
        })?);
        Ok(())
    }

    pub(crate) fn use_integer_prefill(&mut self) -> Result<(), Error> {
        debug_assert!(self.oracle.is_none());
        let scratch = &mut self.live.state.scratch;
        scratch.pack.enable(scratch.capacity)
    }
}

#[cfg(feature = "lab")]
impl CpuSession {
    pub(crate) fn use_tiled_attention(&mut self) {
        debug_assert!(self.oracle.is_none());
        match &mut self.live.state.cache {
            Cache::Half(cache) => cache.tiled = true,
            Cache::Single(cache) => cache.tiled = true,
        }
    }
}

fn copy_checkpoint_rows<D: Send>(
    pool: &rayon::ThreadPool,
    dst: &mut [D],
    src: &[StateRow],
    copy: impl Fn(&mut [D], &[StateRow]) + Send + Sync,
) {
    assert_eq!(dst.len(), src.len());
    // One recurrent layer is one MiB. Split the independent layers across
    // the model's existing workers without zeroing the snapshot first.
    if src.len() > LINEAR && pool.current_num_threads() >= 4 {
        pool.install(|| {
            dst.par_chunks_mut(LINEAR)
                .zip(src.par_chunks(LINEAR))
                .for_each(|(dst, src)| copy(dst, src));
        });
    } else {
        copy(dst, src);
    }
}

impl CpuSession {
    pub(crate) fn capture_warm(&self) -> Result<CpuWarm, Error> {
        let live = &self.live;
        let state = &live.state;
        // At least one token must already have been forwarded to initialize
        // the final hidden row; a pending token is kept separate.
        if state.position == 0 {
            return Err(Error::EmptySession);
        }
        let mut recurrent = reserved("CPU checkpoint recurrent state", state.recurrent.len())?;
        let mut conv_and_final_hidden = reserved(
            "CPU checkpoint convolution and readout",
            state.history.len() + HIDDEN,
        )?;
        let rows = &*state.recurrent;
        copy_checkpoint_rows(
            &self.cpu.pool,
            &mut recurrent.spare_capacity_mut()[..rows.len()],
            rows,
            |dst, src| {
                dst.write_copy_of_slice(src);
            },
        );
        // SAFETY: The copy completed for every row in this exact prefix.
        unsafe { recurrent.set_len(rows.len()) };
        conv_and_final_hidden.extend_from_slice(&state.history);
        conv_and_final_hidden.extend_from_slice(&state.final_hidden.0);
        let (history, readout_choice) = match &live.sampling {
            CpuSampling::Native {
                history,
                readout_choice,
                ..
            } => (history.as_ref().map(History::capture), *readout_choice),
            CpuSampling::Wide { sampler, .. } => (sampler.history, None),
            #[cfg(feature = "lab")]
            CpuSampling::ReadoutOnly => (None, None),
        };
        Ok(CpuWarm {
            position: state.position,
            recurrent,
            conv_and_final_hidden,
            pending: live.pending,
            history,
            generated: live.generated,
            readout_choice,
        })
    }

    /// Only restore to the session that captured this prefix, without clearing it in between.
    pub(crate) fn restore_warm(&mut self, warm: &CpuWarm) -> Result<(), Error> {
        let live = &mut self.live;
        let state = &mut live.state;
        if state.position < warm.position {
            return Err(Error::BackendFailure(
                "CPU checkpoint prefix is no longer available".into(),
            ));
        }
        let forwarded = state.position != warm.position;
        // With no forward at this position, only the pending token and
        // sampling state can have changed.
        if !forwarded && live.pending == warm.pending {
            debug_assert_eq!(live.generated, warm.generated);
            return Ok(());
        }
        match (&mut live.sampling, &warm.history) {
            (
                CpuSampling::Native {
                    history,
                    readout_choice,
                    ..
                },
                saved,
            ) if history.is_some() == saved.is_some() => {
                if let (Some(history), Some(saved)) = (history, saved) {
                    history.restore(saved);
                }
                *readout_choice = warm.readout_choice;
            }
            #[cfg(feature = "lab")]
            (CpuSampling::ReadoutOnly, None) => {}
            (CpuSampling::Wide { sampler, valid, .. }, saved)
                if sampler.history.is_some() == saved.is_some() =>
            {
                sampler.history = *saved;
                *valid &= !forwarded;
            }
            _ => {
                return Err(Error::BackendFailure(
                    "CPU checkpoint has a different sampler".into(),
                ));
            }
        }
        if forwarded {
            copy_checkpoint_rows(
                &self.cpu.pool,
                &mut state.recurrent,
                &warm.recurrent,
                |dst, src| dst.copy_from_slice(src),
            );
            let (conv, final_hidden) = warm.conv_and_final_hidden.split_at(state.history.len());
            state.history.copy_from_slice(conv);
            state.final_hidden.0.copy_from_slice(final_hidden);
            // The saved absolute position also identifies the next convolution slot.
            state.position = warm.position;
            #[cfg(feature = "lab")]
            if let Some(trace) = &mut state.trace {
                trace.position = usize::MAX;
            }
        }
        live.pending = warm.pending;
        live.generated = warm.generated;
        Ok(())
    }
}

#[cfg(feature = "lab")]
impl CpuSession {
    pub(crate) fn new_reference(
        cpu: Arc<Cpu>,
        opts: SessionOptions,
        layer_limit: usize,
        f32_cache: bool,
    ) -> Result<Self, Error> {
        if !(1..=MAX_CONTEXT).contains(&opts.context_len) {
            return Err(Error::InvalidContext(opts.context_len));
        }
        if !(1..=LAYERS).contains(&layer_limit) {
            return Err(Error::BackendFailure(
                "reference layer limit is outside the model".into(),
            ));
        }
        Self::with_layout(cpu, opts, 1, layer_limit, Some(Dot::reference()), f32_cache)
    }

    pub(crate) fn enable_trace(&mut self) -> Result<(), Error> {
        if self.live.state.trace.is_some() {
            return Ok(());
        }
        self.live.state.trace = Some(CpuTrace {
            position: usize::MAX,
            layers: filled(
                "CPU layer trace",
                self.live.state.layers,
                LayerTrace {
                    hidden: [0.0; HIDDEN],
                    recurrent: None,
                },
            )?,
        });
        Ok(())
    }

    pub(crate) fn trace(&self) -> Option<&CpuTrace> {
        self.live
            .state
            .trace
            .as_ref()
            .filter(|trace| trace.position < self.live.state.position)
    }

    pub(crate) fn readout(
        &mut self,
        hidden: &mut [f32; HIDDEN],
        logits: &mut [f32],
    ) -> Result<(), Error> {
        self.install(Forward::Decode, |live, exec| {
            live.consume_pending(exec);
            let state = &live.state;
            hidden.copy_from_slice(state.scratch.hidden_at(state.last_base));
            if logits.is_empty() {
                Ok(())
            } else {
                project_vocab(exec, &state.final_hidden.0, logits);
                validate_logits(logits)
            }
        })
    }

    /// The lab session validates the ID, prefix and capacity before dispatch.
    pub(crate) fn force_next(&mut self, id: u32) -> Result<u32, Error> {
        if let Some(sampled) = self.live.take_readout_choice() {
            self.live.remember(id);
            return Ok(sampled);
        }
        self.install(Forward::Decode, |live, exec| {
            let sampled = live.select_next(exec)?;
            live.remember(id);
            Ok(sampled)
        })
    }
}

struct State {
    position: usize,
    #[cfg(feature = "lab")]
    layers: usize,
    cache: Cache,
    recurrent: ZeroedSlice<StateRow>,
    history: ZeroedSlice<f32>,
    scratch: Scratch,
    final_hidden: FinalHidden,
    #[cfg(feature = "lab")]
    trace: Option<CpuTrace>,
    #[cfg(feature = "lab")]
    last_base: usize,
}

#[repr(align(64))]
struct FinalHidden([f32; HIDDEN]);

impl State {
    fn new(
        context: usize,
        batch: usize,
        layers: usize,
        #[cfg(feature = "lab")] f32_cache: bool,
    ) -> Result<Self, Error> {
        let attention = layers / 4;
        let recurrent = layers - attention;
        let cache = Cache::new(
            context,
            attention,
            #[cfg(feature = "lab")]
            f32_cache,
        )?;
        Ok(Self {
            position: 0,
            #[cfg(feature = "lab")]
            layers,
            cache,
            recurrent: ZeroedSlice::new(recurrent * LINEAR, 64, "recurrent state")?,
            history: ZeroedSlice::new(recurrent * CONV * (TAPS - 1), 64, "convolution history")?,
            scratch: Scratch::new(batch)?,
            final_hidden: FinalHidden([0.0; HIDDEN]),
            #[cfg(feature = "lab")]
            trace: None,
            #[cfg(feature = "lab")]
            last_base: 0,
        })
    }

    fn clear(&mut self) {
        self.position = 0;
        #[cfg(feature = "lab")]
        if let Some(trace) = &mut self.trace {
            trace.position = usize::MAX;
        }
    }

    fn forward(&mut self, exec: Execution<'_>, ids: &[u32], read_last: bool) {
        #[cfg(feature = "lab")]
        let layers = self.layers;
        #[cfg(not(feature = "lab"))]
        let layers = LAYERS;
        let count = ids.len();
        let mut scratch = self.scratch.batch(count);
        for (i, &id) in ids.iter().enumerate() {
            exec.embed(id, &mut scratch.hidden[i * HIDDEN..][..HIDDEN]);
        }
        if layers >= 4 {
            for (i, dst) in scratch.phase.iter_mut().enumerate() {
                *dst = phase(exec, self.position + i);
            }
        }
        let (mut gdn_index, mut kv_index) = (0, 0);
        for (layer_index, layer) in exec.cpu.weights.plan.layers[..layers].iter().enumerate() {
            // Every layer must advance its causal state, but the last layer
            // has no downstream consumer for rows omitted from the readout.
            let first_live = if layer_index + 1 == layers
                && (!read_last || matches!(layer.mixer, Mixer::Attention(_)))
            {
                count - usize::from(read_last)
            } else {
                0
            };
            for (x, y) in scratch
                .hidden
                .chunks_exact(HIDDEN)
                .zip(scratch.normalized.chunks_exact_mut(HIDDEN))
            {
                exec.norm(layer.input_norm, x, y);
            }
            match layer.mixer {
                Mixer::Gdn(weights) => {
                    let state = &mut self.recurrent[gdn_index * LINEAR..][..LINEAR];
                    let conv =
                        &mut self.history[gdn_index * CONV * (TAPS - 1)..][..CONV * (TAPS - 1)];
                    scratch.gdn(
                        exec,
                        weights,
                        state,
                        conv,
                        self.position,
                        first_live < count,
                    );
                    gdn_index += 1;
                }
                Mixer::Attention(weights) => {
                    scratch.attention(
                        exec,
                        weights,
                        &mut self.cache,
                        kv_index,
                        self.position,
                        first_live,
                    );
                    kv_index += 1;
                }
            }
            let live = count - first_live;
            if live == 0 {
                continue;
            }
            let hidden = &mut scratch.hidden[first_live * HIDDEN..count * HIDDEN];
            let normed = &mut scratch.normalized[..live * HIDDEN];
            for (x, y) in hidden
                .chunks_exact(HIDDEN)
                .zip(normed.chunks_exact_mut(HIDDEN))
            {
                exec.norm(layer.post_norm, x, y);
            }
            let ffn = &mut scratch.big[..live * FFN];
            exec.project_batch(
                scratch.pack.prepare(normed, HIDDEN),
                [Projection {
                    weight: layer.gate,
                    out: ffn,
                    write: Write::Gated(layer.up),
                }],
            );
            exec.project_batch(
                scratch.pack.prepare(ffn, FFN),
                [Projection {
                    weight: layer.down,
                    out: hidden,
                    write: Write::Residual,
                }],
            );

            #[cfg(feature = "lab")]
            if read_last && let Some(trace) = &mut self.trace {
                let sample = &mut trace.layers[layer_index];
                sample
                    .hidden
                    .copy_from_slice(&hidden[(live - 1) * HIDDEN..]);
                if matches!(layer.mixer, Mixer::Gdn(_)) {
                    sample.recurrent = Some(self.recurrent[(gdn_index - 1) * LINEAR].0);
                }
            }
        }
        self.position += count;
        if read_last {
            let last = (count - 1) * HIDDEN;
            exec.norm(
                exec.cpu.weights.plan.final_norm,
                &scratch.hidden[last..][..HIDDEN],
                &mut self.final_hidden.0,
            );
            #[cfg(feature = "lab")]
            {
                self.last_base = last;
                if let Some(trace) = &mut self.trace {
                    trace.position = self.position - 1;
                }
            }
        }
    }
}

/// # Safety
/// The all-zero bit pattern must be a valid value of this type.
unsafe trait ZeroBits: Copy {}

// SAFETY: zero bits encode +0 in each of these floating-point formats.
unsafe impl ZeroBits for f32 {}
unsafe impl ZeroBits for f16 {}
// SAFETY: each component of a StateRow is an f32.
unsafe impl ZeroBits for StateRow {}

struct ZeroedSlice<T> {
    data: NonNull<T>,
    len: usize,
    allocation: Option<(NonNull<u8>, Layout)>,
}

// SAFETY: this is the sole owner of the allocation. It exposes the data only
// as a shared slice or through an exclusive borrow of the owner.
unsafe impl<T: ZeroBits + Send> Send for ZeroedSlice<T> {}
unsafe impl<T: ZeroBits + Sync> Sync for ZeroedSlice<T> {}

impl<T: ZeroBits> ZeroedSlice<T> {
    fn new(len: usize, align: usize, buffer: &'static str) -> Result<Self, Error> {
        let overflow = || Error::CpuBufferSizeOverflow { buffer };
        let data = Layout::array::<T>(len)
            .and_then(|layout| layout.align_to(align))
            .map_err(|_| overflow())?;
        if data.size() == 0 {
            return Ok(Self {
                data: NonNull::dangling(),
                len,
                allocation: None,
            });
        }

        // System's over-aligned zeroed allocation uses a userspace fill on
        // Linux. Request ordinary zeroed bytes and align within that block so
        // the allocator can instead use demand-zero pages.
        let mask = data.align() - 1;
        let bytes = data.size().checked_add(mask).ok_or_else(overflow)?;
        let layout = Layout::array::<u8>(bytes).map_err(|_| overflow())?;
        // SAFETY: layout is valid and nonempty. Keep it for deallocation.
        let base = NonNull::new(unsafe { alloc_zeroed(layout) })
            .ok_or(Error::CpuBufferAllocation { buffer, bytes })?;
        let offset = base.as_ptr().addr().wrapping_neg() & mask;
        // SAFETY: offset is at most mask, leaving room for every T. The
        // address is aligned to data.align(), which also satisfies T.
        let data = unsafe { base.add(offset).cast() };
        Ok(Self {
            data,
            len,
            allocation: Some((base, layout)),
        })
    }
}

impl<T: ZeroBits> Deref for ZeroedSlice<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: data is aligned and points to len initialized values.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr(), self.len) }
    }
}

impl<T: ZeroBits> DerefMut for ZeroedSlice<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: as above, with exclusive access to the allocation.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_ptr(), self.len) }
    }
}

impl<T> Drop for ZeroedSlice<T> {
    fn drop(&mut self) {
        if let Some((base, layout)) = self.allocation {
            // SAFETY: use the original pointer and layout, not the aligned interior.
            unsafe { dealloc(base.as_ptr(), layout) };
        }
    }
}

struct Scratch {
    storage: ZeroedSlice<f32>,
    capacity: usize,
    pack: BatchPack,
}

impl Scratch {
    const FLOATS_PER_ROW: usize = 2 * HIDDEN + CONV + 2 * LINEAR + 2 * G_HEADS + 2 * ROTARY_PAIRS;

    fn new(capacity: usize) -> Result<Self, Error> {
        Ok(Self {
            storage: ZeroedSlice::new(capacity * Self::FLOATS_PER_ROW, 64, "prefill scratch")?,
            capacity,
            pack: BatchPack::default(),
        })
    }

    #[cfg(any(test, feature = "lab"))]
    fn hidden_at(&self, base: usize) -> &[f32] {
        // The hidden rows always start at the beginning of the allocation.
        &self.storage[base..][..HIDDEN]
    }

    fn batch(&mut self, count: usize) -> BatchScratch<'_> {
        // Partition only the active rows so a singleton uses a compact region
        // even in a session with room for a full prefill chunk.
        let storage = &mut self.storage[..count * Self::FLOATS_PER_ROW];
        let (hidden, rest) = storage.split_at_mut(count * HIDDEN);
        let (normalized, rest) = rest.split_at_mut(count * HIDDEN);
        let (big, rest) = rest.split_at_mut(count * CONV);
        let (aux, rest) = rest.split_at_mut(count * LINEAR);
        let (mixed, rest) = rest.split_at_mut(count * LINEAR);
        let (gates, phase) = rest.split_at_mut(count * 2 * G_HEADS);
        let phase = phase
            .as_chunks_mut::<2>()
            .0
            .as_chunks_mut::<ROTARY_PAIRS>()
            .0;
        BatchScratch {
            hidden,
            normalized,
            big,
            aux,
            mixed,
            gates,
            phase,
            pack: &mut self.pack,
        }
    }
}

struct BatchScratch<'a> {
    hidden: &'a mut [f32],
    normalized: &'a mut [f32],
    big: &'a mut [f32], // GDN QKV, attention Q/gate, or FFN gates
    aux: &'a mut [f32], // GDN Z or attention K and V
    mixed: &'a mut [f32],
    gates: &'a mut [f32],
    pack: &'a mut BatchPack,
    phase: &'a mut [[[f32; 2]; ROTARY_PAIRS]],
}

impl BatchScratch<'_> {
    fn gdn(
        &mut self,
        exec: Execution<'_>,
        weights: Gdn,
        recurrent: &mut [StateRow],
        history: &mut [f32],
        position: usize,
        output_needed: bool,
    ) {
        let count = self.phase.len();
        let qkv = &mut *self.big;
        let z = &mut *self.aux;
        let y = &mut *self.mixed;
        let (a, b) = self.gates.split_at_mut(count * G_HEADS);
        let input = self.pack.prepare(self.normalized, HIDDEN);
        let qkv_job = Projection::new(weights.qkv, qkv);
        let alpha = Projection::new(weights.alpha, a);
        let beta = Projection::new(weights.beta, b);
        if output_needed {
            exec.project_batch(input, [qkv_job, Projection::new(weights.z, z), alpha, beta]);
        } else {
            exec.project_batch(input, [qkv_job, alpha, beta]);
        }
        let conv = exec.f32(weights.conv);
        let workers = exec.cpu.pool.current_num_threads();
        prepare_qkv(exec.math, workers, qkv, history, position, |channel| {
            conv.group(channel)
        });
        let bias = exec.f32(weights.dt_bias);
        let decay = exec.f32(weights.a);
        for (head, (a, b)) in a.iter_mut().zip(&mut *b).enumerate() {
            let head = head % G_HEADS;
            *a = exec.math.decay(decay.at(head), *a, bias.at(head));
            *b = gdn_beta(*b);
        }
        recurrent_batch(exec.math, workers, position == 0, recurrent, qkv, [a, b], y);
        if !output_needed {
            return;
        }
        gdn_gate(exec.math, workers, exec.f32(weights.norm), y, z);
        exec.project_batch(
            self.pack.prepare(y, LINEAR),
            [Projection {
                weight: weights.out,
                out: self.hidden,
                write: Write::Residual,
            }],
        );
    }

    fn attention(
        &mut self,
        exec: Execution<'_>,
        weights: Attention,
        cache: &mut Cache,
        layer: usize,
        position: usize,
        first: usize,
    ) {
        let count = self.phase.len();
        let active = count - first;
        let input = self.pack.prepare(self.normalized, HIDDEN);
        let q = &mut self.big[..active * QUERY];
        let (k, v) = self.aux[..count * 2 * KV].split_at_mut(count * KV);
        if first == 0 {
            exec.project_batch(
                input,
                [
                    Projection::new(weights.q, q),
                    Projection::new(weights.k, k),
                    Projection::new(weights.v, v),
                ],
            );
        } else {
            exec.project_batch(
                input,
                [Projection::new(weights.k, k), Projection::new(weights.v, v)],
            );
            if active != 0 {
                exec.project_batch(input.suffix(first, HIDDEN), [Projection::new(weights.q, q)]);
            }
        }
        let k_gain = exec.f32(weights.k_norm);
        for (row, phase) in k.chunks_exact_mut(KV).zip(self.phase.iter()) {
            for head in row.as_chunks_mut::<HEAD>().0 {
                exec.math.norm_rotate(&k_gain, head, phase);
            }
        }
        let q_gain = exec.f32(weights.q_norm);
        for (row, phase) in q.chunks_exact_mut(QUERY).zip(&self.phase[first..]) {
            for head in row.as_chunks_mut::<HEAD>().0.iter_mut().step_by(2) {
                exec.math.norm_rotate(&q_gain, head, phase);
            }
        }
        let output = &mut self.mixed[..active * LINEAR];
        match cache {
            Cache::Half(kv) => kv.update(exec.math, layer, position, k, v, q, output, first),
            #[cfg(feature = "lab")]
            Cache::Single(kv) => kv.update(exec.math, layer, position, k, v, q, output, first),
        }
        if active != 0 {
            exec.project_batch(
                self.pack.prepare(output, LINEAR),
                [Projection {
                    weight: weights.out,
                    out: &mut self.hidden[first * HIDDEN..count * HIDDEN],
                    write: Write::Residual,
                }],
            );
        }
    }
}

fn prepare_qkv(
    math: Math,
    workers: usize,
    projected: &mut [f32],
    history: &mut [f32],
    position: usize,
    weights: impl Fn(usize) -> [f32; TAPS] + Sync,
) {
    let count = projected.len() / CONV;
    if count == 1 && workers >= 4 {
        // A singleton is contiguous. Split on head boundaries without a
        // multi-token Columns descriptor.
        let grain = CONV.div_ceil(workers * 2).next_multiple_of(G_DIM);
        projected
            .par_chunks_mut(grain)
            .zip(history.par_chunks_mut(grain * (TAPS - 1)))
            .enumerate()
            .for_each(|(slab, (row, history))| {
                let first = slab * grain;
                prepare_qkv_row(math, row, history, position, first, |channel| {
                    weights(first + channel)
                });
            });
    } else if count == 1 {
        prepare_qkv_row(math, projected, history, position, 0, weights);
    } else if workers == 1 {
        prepare_qkv_columns(
            math,
            projected.chunks_exact_mut(CONV),
            history,
            position,
            0,
            weights,
        );
    } else {
        let grain = CONV.div_ceil(workers * 2).next_multiple_of(G_DIM);
        prepare_qkv_slabs(
            math,
            Columns::new(projected, count),
            history,
            position,
            0,
            grain,
            &weights,
        );
    }
}

fn prepare_qkv_slabs(
    math: Math,
    mut rows: Columns<'_>,
    history: &mut [f32],
    position: usize,
    first: usize,
    grain: usize,
    weights: &(impl Fn(usize) -> [f32; TAPS] + Sync),
) {
    // Whole heads can run convolution and normalization independently.
    // Each leaf owns the same channels in all token rows and their history.
    if rows.rows() > grain {
        let mid = (rows.rows() / G_DIM / 2) * G_DIM;
        let (left, right) = rows.split(mid);
        let (lo, hi) = history.split_at_mut(mid * (TAPS - 1));
        join(
            || prepare_qkv_slabs(math, left, lo, position, first, grain, weights),
            || prepare_qkv_slabs(math, right, hi, position, first + mid, grain, weights),
        );
    } else {
        prepare_qkv_columns(
            math,
            rows.columns_mut(),
            history,
            position,
            first,
            |channel| weights(first + channel),
        );
    }
}

// Retain extra exponent range for tiny Q/K activations in the row itself.
// Even boosted, their squares stay below half a subnormal and cannot affect
// the norm. At the largest L2 multiplier (~1000), every tiny activation
// that can produce a nonzero F32 result is normal after boosting.
const CONV_BOOST: f32 = (1_u64 << 40) as f32;

struct ConvTiny {
    qk_heads: usize,
    present: u32,
    lanes: [MaybeUninit<u128>; 2 * G_HEADS],
}

impl ConvTiny {
    fn new(first: usize, channels: usize) -> Self {
        const { assert!(2 * G_HEADS <= u32::BITS as usize && G_DIM <= u128::BITS as usize) };
        Self {
            qk_heads: channels.min((2 * LINEAR).saturating_sub(first)) / G_DIM,
            present: 0,
            lanes: [MaybeUninit::uninit(); 2 * G_HEADS],
        }
    }

    #[inline]
    fn mark(&mut self, channel: usize) -> bool {
        let head = channel / G_DIM;
        if head >= self.qk_heads {
            return false; // V has no L2 scale.
        }
        let bit = 1 << head;
        let lane = 1_u128 << (channel % G_DIM);
        if self.present & bit == 0 {
            self.lanes[head].write(lane);
            self.present |= bit;
        } else {
            // SAFETY: We publish this head's bit only after initializing its mask.
            unsafe { *self.lanes[head].assume_init_mut() |= lane };
        }
        true
    }

    #[inline]
    fn mask(&self, head: usize) -> u128 {
        if self.present & (1 << head) == 0 {
            0
        } else {
            // SAFETY: A set bit identifies an initialized mask.
            unsafe { self.lanes[head].assume_init() }
        }
    }
}

#[inline]
fn normalize_qk(math: Math, row: &mut [f32], first: usize, tiny: &ConvTiny) {
    for (head, values) in row[..tiny.qk_heads * G_DIM]
        .chunks_exact_mut(G_DIM)
        .enumerate()
    {
        let mut scale = math.l2_scale(values);
        if first + head * G_DIM < LINEAR {
            scale *= 1.0 / (G_DIM as f32).sqrt();
        }
        let mask = tiny.mask(head);
        if mask == 0 {
            values.iter_mut().for_each(|x| *x *= scale);
        } else {
            scale_conv_tiny(values, scale, mask);
        }
    }
}

#[cold]
fn scale_conv_tiny(values: &mut [f32], scale: f32, mut mask: u128) {
    let tiny_scale = scale / CONV_BOOST;
    for x in values {
        *x *= if mask & 1 == 0 { scale } else { tiny_scale };
        mask >>= 1;
    }
}

#[inline]
fn prepare_qkv_row(
    math: Math,
    row: &mut [f32],
    history: &mut [f32],
    position: usize,
    first: usize,
    weights: impl Fn(usize) -> [f32; TAPS],
) {
    let mut tiny = ConvTiny::new(first, row.len());
    conv_row(math, row, history, position, &mut tiny, weights);
    normalize_qk(math, row, first, &tiny);
}

fn prepare_qkv_columns<'a>(
    math: Math,
    mut rows: impl Iterator<Item = &'a mut [f32]>,
    history: &mut [f32],
    mut position: usize,
    first: usize,
    weights: impl Fn(usize) -> [f32; TAPS],
) {
    while let Some(a) = rows.next() {
        let Some(b) = rows.next() else {
            prepare_qkv_row(math, a, history, position, first, weights);
            return;
        };
        let Some(c) = rows.next() else {
            prepare_qkv_tile(math, [a, b], history, position, first, weights);
            return;
        };
        let Some(d) = rows.next() else {
            prepare_qkv_tile(math, [a, b, c], history, position, first, weights);
            return;
        };
        prepare_qkv_tile(math, [a, b, c, d], history, position, first, &weights);
        position += 4;
    }
}

#[inline]
fn conv_slots(position: usize) -> [usize; TAPS - 1] {
    let oldest = position % (TAPS - 1);
    [oldest, (oldest + 1) % (TAPS - 1), (oldest + 2) % (TAPS - 1)]
}

fn prepare_qkv_tile<const N: usize>(
    math: Math,
    mut rows: [&mut [f32]; N],
    history: &mut [f32],
    position: usize,
    first: usize,
    weights: impl Fn(usize) -> [f32; TAPS],
) {
    let channels = rows[0].len();
    let mut tiny: [ConvTiny; N] = std::array::from_fn(|_| ConvTiny::new(first, channels));
    if position == 0 {
        conv_group_at::<N, true>(math, &mut rows, history, 0, &mut tiny, weights);
    } else {
        conv_group_at::<N, false>(math, &mut rows, history, position, &mut tiny, weights);
    }
    for (row, tiny) in rows.into_iter().zip(&tiny) {
        normalize_qk(math, row, first, tiny);
    }
}

#[inline]
fn conv_group_at<const N: usize, const COLD: bool>(
    math: Math,
    rows: &mut [&mut [f32]; N],
    history: &mut [f32],
    position: usize,
    tiny: &mut [ConvTiny; N],
    weights: impl Fn(usize) -> [f32; TAPS],
) {
    let [oldest, middle, newest] = conv_slots(position);
    let write = conv_slots(position + N);
    // Keep a channel's taps and raw history for up to four tokens. A
    // small time tile avoids streaming too many page-strided rows at once.
    for (channel, h) in history
        .as_chunks_mut::<{ TAPS - 1 }>()
        .0
        .iter_mut()
        .enumerate()
    {
        let w = weights(channel);
        let mut past = if COLD {
            [0.0; TAPS - 1]
        } else {
            [h[oldest], h[middle], h[newest]]
        };
        for (row, tiny) in rows.iter_mut().zip(tiny.iter_mut()) {
            let dst = &mut row[channel];
            let original = *dst;
            *dst = conv_silu(
                math,
                w,
                [past[0], past[1], past[2], original],
                Some((tiny, channel)),
            );
            past = [past[1], past[2], original];
        }
        // Materialize the padded slots on first use, even with one input.
        // A subsequent forward or snapshot can consume a complete ring.
        let first = if COLD {
            0
        } else {
            (TAPS - 1).saturating_sub(N)
        };
        for i in first..TAPS - 1 {
            h[write[i]] = past[i];
        }
    }
}

fn conv_row(
    math: Math,
    projected: &mut [f32],
    history: &mut [f32],
    position: usize,
    tiny: &mut ConvTiny,
    weights: impl Fn(usize) -> [f32; TAPS],
) {
    if position == 0 {
        // Pad just this channel slab before the shared singleton loop.
        // A separate zero-tap loop was slower than the fill on x86-64.
        history.fill(0.0);
    }
    // All channels share the same phase. The oldest slot is overwritten only
    // after reading the taps in chronological order.
    let [oldest, middle, newest] = conv_slots(position);
    for (channel, (x, history)) in projected
        .iter_mut()
        .zip(history.as_chunks_mut::<{ TAPS - 1 }>().0)
        .enumerate()
    {
        let w = weights(channel);
        let original = *x;
        *x = conv_silu(
            math,
            w,
            [history[oldest], history[middle], history[newest], original],
            Some((tiny, channel)),
        );
        history[oldest] = original;
    }
}

const TINY_CONV_SUM: f32 = 2.0 * f32::MIN_POSITIVE;

// Keep the ordinary dot and SiLU in the tap loop; only the rare repair
// needs to pass history-lane metadata across a call boundary.
#[inline(always)]
fn conv_silu(
    math: Math,
    w: [f32; TAPS],
    x: [f32; TAPS],
    tiny: Option<(&mut ConvTiny, usize)>,
) -> f32 {
    #[cfg(any(test, feature = "lab"))]
    if matches!(math, Math::Reference) {
        let x = super::reference::dot64(&w, &x);
        return narrow_conv_silu(x * super::reference::sigmoid64(x), tiny);
    }
    let _ = math;
    let sum = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
    // One unsigned range guard covers tiny sums, overflow, and the SiLU tail.
    let magnitude = sum.to_bits() & 0x7fff_ffff;
    const TINY: u32 = TINY_CONV_SUM.to_bits();
    const LIMIT: u32 = (-SIGMOID_TAIL_THRESHOLD).to_bits();
    if magnitude.wrapping_sub(TINY) <= LIMIT - TINY {
        silu_regular(sum)
    } else {
        conv_silu_exception(w, x, sum, tiny)
    }
}

#[inline]
fn narrow_conv_silu(value: f64, tiny: Option<(&mut ConvTiny, usize)>) -> f32 {
    let magnitude = value.abs();
    if magnitude < f64::from(f32::MIN_POSITIVE)
        && magnitude != 0.0
        && let Some((tiny, channel)) = tiny
        && tiny.mark(channel)
    {
        (value * f64::from(CONV_BOOST)) as f32
    } else {
        value as f32
    }
}

#[cold]
#[inline(never)]
fn conv_silu_exception(
    w: [f32; TAPS],
    x: [f32; TAPS],
    rounded: f32,
    tiny: Option<(&mut ConvTiny, usize)>,
) -> f32 {
    let gate = if rounded.is_finite()
        && (rounded.abs() >= TINY_CONV_SUM
            || !w.into_iter().zip(x).any(|(tap, input)| {
                // The F64 product is exact. Ignore zero padding and ordinary
                // cancellation that did not involve a tiny product.
                tap != 0.0
                    && input != 0.0
                    && (f64::from(tap) * f64::from(input)).abs() < f64::from(f32::MIN_POSITIVE)
            })) {
        rounded
    } else {
        let mut sum = ExactProducts::default();
        for (w, x) in w.into_iter().zip(x) {
            sum.add(w, x);
        }
        let recovered = sum.into_f32(0);
        if recovered == f32::NEG_INFINITY {
            // Only a finite convolution can overflow here; its SiLU is -0.
            return -0.0;
        }
        recovered
    };
    let active = if gate < SIGMOID_TAIL_THRESHOLD {
        let x = f64::from(gate);
        // The sigmoid's denominator rounds to one in this tail.
        x * x.exp()
    } else if gate.abs() < TINY_CONV_SUM {
        // Sigmoid rounds to 0.5. Retain even a half-subnormal until L2.
        0.5 * f64::from(gate)
    } else {
        return silu(gate);
    };
    narrow_conv_silu(active, tiny)
}

// 32 rows occupy 16 KiB of recurrent state, leaving room for the active
// query, key and output in L1 while this slab advances through the batch.
const RECURRENT_SLAB_ROWS: usize = 32;
const _: () = assert!(G_DIM.is_multiple_of(RECURRENT_SLAB_ROWS));

pub(super) fn recurrent_batch(
    math: Math,
    workers: usize,
    cold: bool,
    state: &mut [StateRow],
    qkv: &[f32],
    [a, b]: [&[f32]; 2],
    output: &mut [f32],
) {
    if let [token] = qkv.as_chunks::<CONV>().0 {
        // A singleton's output is contiguous. Avoid splitting a full Columns
        // descriptor at every Rayon join when there is only one live column.
        let update = |(slab, (rows, out)): (usize, (&mut [StateRow], &mut [f32]))| {
            let first = slab * RECURRENT_SLAB_ROWS;
            let head = first / G_DIM;
            recurrent_token(math, first, rows, token, [a[head], b[head]], out, cold);
        };
        if workers == 1 {
            state
                .chunks_exact_mut(RECURRENT_SLAB_ROWS)
                .zip(output.chunks_exact_mut(RECURRENT_SLAB_ROWS))
                .enumerate()
                .for_each(update);
        } else {
            state
                .par_chunks_exact_mut(RECURRENT_SLAB_ROWS)
                .zip(output.par_chunks_exact_mut(RECURRENT_SLAB_ROWS))
                .enumerate()
                .for_each(update);
        }
    } else if workers == 1 {
        for (slab, rows) in state.chunks_exact_mut(RECURRENT_SLAB_ROWS).enumerate() {
            let first = slab * RECURRENT_SLAB_ROWS;
            let columns = output
                .chunks_exact_mut(LINEAR)
                .map(|y| &mut y[first..][..RECURRENT_SLAB_ROWS]);
            recurrent_slab(math, first, rows, qkv, [a, b], columns, cold);
        }
    } else {
        recurrent_slabs(
            math,
            0,
            state,
            qkv,
            [a, b],
            Columns::new(output, qkv.len() / CONV),
            cold,
        );
    }
}

fn recurrent_slabs(
    math: Math,
    first: usize,
    state: &mut [StateRow],
    qkv: &[f32],
    gates: [&[f32]; 2],
    mut output: Columns<'_>,
    cold: bool,
) {
    if state.len() > RECURRENT_SLAB_ROWS {
        let mid = state.len() / 2;
        let (sa, sb) = state.split_at_mut(mid);
        let (ya, yb) = output.split(mid);
        join(
            || recurrent_slabs(math, first, sa, qkv, gates, ya, cold),
            || recurrent_slabs(math, first + mid, sb, qkv, gates, yb, cold),
        );
    } else {
        recurrent_slab(math, first, state, qkv, gates, output.columns_mut(), cold);
    }
}

#[inline]
fn recurrent_slab<'a>(
    math: Math,
    first: usize,
    state: &mut [StateRow],
    qkv: &[f32],
    [a, b]: [&[f32]; 2],
    output: impl Iterator<Item = &'a mut [f32]>,
    cold: bool,
) {
    // Rows are independent; only the token order within each row matters.
    // Reuse the token's query, key and gates across the whole slab.
    let head = first / G_DIM;
    let tokens = qkv.as_chunks::<CONV>().0;
    for (column, (token, out)) in tokens.iter().zip(output).enumerate() {
        let gate = column * G_HEADS + head;
        recurrent_token(
            math,
            first,
            state,
            token,
            [a[gate], b[gate]],
            out,
            cold && column == 0,
        );
    }
}

#[inline]
fn recurrent_token(
    math: Math,
    first: usize,
    state: &mut [StateRow],
    token: &[f32; CONV],
    [decay, beta]: [f32; 2],
    out: &mut [f32],
    cold: bool,
) {
    let start = first / G_DIM * G_DIM;
    let q = token[start..][..G_DIM].try_into().unwrap();
    let k = token[LINEAR + start..][..G_DIM].try_into().unwrap();
    let values = &token[2 * LINEAR + first..][..state.len()];
    if cold {
        math.gdn_rows::<true>(state, [q, k], values, decay, beta, out);
    } else {
        math.gdn_rows::<false>(state, [q, k], values, decay, beta, out);
    }
}

fn phase(exec: Execution<'_>, pos: usize) -> [[f32; 2]; ROTARY_PAIRS] {
    #[cfg(feature = "lab")]
    if matches!(exec.math, Math::Reference) {
        return super::reference::phase(pos);
    }
    exec.cpu.rope.at(pos)
}

enum Cache {
    Half(KeysValues<f16>),
    #[cfg(feature = "lab")]
    Single(KeysValues<f32>),
}

impl Cache {
    fn new(
        context: usize,
        attention_layers: usize,
        #[cfg(feature = "lab")] f32_cache: bool,
    ) -> Result<Self, Error> {
        #[cfg(feature = "lab")]
        if f32_cache {
            return Ok(Self::Single(KeysValues::new(context, attention_layers)?));
        }
        Ok(Self::Half(KeysValues::new(context, attention_layers)?))
    }
}

struct KeysValues<T> {
    // One allocation: the complete key plane followed by the value plane.
    storage: ZeroedSlice<T>,
    stride: usize,
    #[cfg(feature = "lab")]
    tiled: bool,
}

trait CacheStore: CacheElement + ZeroBits {
    fn store(dst: &mut [Self], src: &[f32]);
}

impl CacheStore for f16 {
    fn store(dst: &mut [Self], src: &[f32]) {
        dst.convert_from_f32_slice(src);
    }
}

#[cfg(feature = "lab")]
impl CacheStore for f32 {
    fn store(dst: &mut [Self], src: &[f32]) {
        dst.copy_from_slice(src);
    }
}

impl<T: CacheStore> KeysValues<T> {
    fn new(context: usize, attention_layers: usize) -> Result<Self, Error> {
        const BUFFER: &str = "KV cache";
        let overflow = || Error::CpuBufferSizeOverflow { buffer: BUFFER };
        let stride = context.checked_mul(HEAD).ok_or_else(overflow)?;
        let len = stride
            .checked_mul(2 * KV_HEADS * attention_layers)
            .ok_or_else(overflow)?;
        let storage = ZeroedSlice::new(len, align_of::<T>(), BUFFER)?;
        Ok(Self {
            storage,
            stride,
            #[cfg(feature = "lab")]
            tiled: false,
        })
    }

    fn update(
        &mut self,
        math: Math,
        layer: usize,
        position: usize,
        key: &[f32],
        value: &[f32],
        query: &[f32],
        out: &mut [f32],
        first: usize,
    ) {
        let half_len = self.storage.len() / 2;
        let (keys, values) = self.storage.split_at_mut(half_len);
        let layer_len = KV_HEADS * self.stride;
        let base = layer * layer_len;
        let key_cache = &mut keys[base..][..layer_len];
        let val_cache = &mut values[base..][..layer_len];
        let (key, key_tail) = key.as_chunks::<KV>();
        let (value, value_tail) = value.as_chunks::<KV>();
        debug_assert!(key_tail.is_empty() && value_tail.is_empty() && key.len() == value.len());
        let capacity = self.stride / HEAD;
        assert!(
            position <= capacity && key.len() <= capacity - position,
            "CPU KV write exceeds the head's context capacity"
        );
        let span = position * HEAD..(position + key.len()) * HEAD;
        let key_heads = key_cache.chunks_exact_mut(self.stride);
        let value_heads = val_cache.chunks_exact_mut(self.stride);
        for (head, (keys, values)) in key_heads.zip(value_heads).enumerate() {
            let key_slots = keys[span.clone()].chunks_exact_mut(HEAD);
            let value_slots = values[span.clone()].chunks_exact_mut(HEAD);
            let source = key.iter().zip(value);
            for ((dst_k, dst_v), (src_k, src_v)) in key_slots.zip(value_slots).zip(source) {
                T::store(dst_k, &src_k[head * HEAD..][..HEAD]);
                T::store(dst_v, &src_v[head * HEAD..][..HEAD]);
            }
        }
        if !query.is_empty() {
            #[cfg(feature = "lab")]
            if self.tiled && query.len() > QUERY {
                batch_attention_tiled(
                    math,
                    query,
                    key_cache,
                    val_cache,
                    self.stride,
                    position + first,
                    out,
                );
                return;
            }
            batch_attention(
                math,
                query,
                key_cache,
                val_cache,
                self.stride,
                position + first,
                out,
                query.len() == QUERY,
            );
        }
    }
}

pub(super) fn batch_attention<T: CacheElement>(
    math: Math,
    q: &[f32],
    key: &[T],
    value: &[T],
    stride: usize,
    position: usize,
    out: &mut [f32],
    split_context: bool,
) {
    if q.len() == QUERY {
        attention_position(math, q, key, value, stride, position, out, split_context);
        return;
    }

    let workers = rayon::current_num_threads();
    let count = q.len() / QUERY;
    if workers == 1 {
        for (i, (q, out)) in q
            .chunks_exact(QUERY)
            .zip(out.chunks_exact_mut(LINEAR))
            .enumerate()
        {
            attention_position(math, q, key, value, stride, position + i, out, false);
        }
    } else if workers >= count * KV_HEADS
        && ((count == 2 && position < 8_192) || (count == 3 && position < 1_024))
    {
        // Position-only scheduling leaves workers idle on tiny appends.
        // Beyond these measured ranges, keep both groups on the same task:
        // a slower hybrid core can dominate a wider set of head jobs.
        out.par_chunks_exact_mut(OUTPUT_GROUP)
            .enumerate()
            .for_each(|(i, out)| {
                let (token, head) = (i / KV_HEADS, i % KV_HEADS);
                let start = head * stride;
                let stop = start + (position + token + 1) * HEAD;
                attend(
                    math,
                    &q[i * QUERY_GROUP..][..QUERY_GROUP],
                    &key[start..stop],
                    &value[start..stop],
                    out,
                    SplitKv::Off,
                );
            });
    } else {
        batch_attention_parallel(math, q, key, value, stride, position, out);
    }
}

fn batch_attention_parallel<T: CacheElement>(
    math: Math,
    q: &[f32],
    key: &[T],
    value: &[T],
    stride: usize,
    position: usize,
    out: &mut [f32],
) {
    if q.len() == QUERY {
        attention_position(math, q, key, value, stride, position, out, false);
    } else {
        let mid = q.len() / QUERY / 2;
        let (qa, qb) = q.split_at(mid * QUERY);
        let (ya, yb) = out.split_at_mut(mid * LINEAR);
        join(
            || batch_attention_parallel(math, qa, key, value, stride, position, ya),
            || batch_attention_parallel(math, qb, key, value, stride, position + mid, yb),
        );
    }
}

fn attention_position<T: CacheElement>(
    math: Math,
    q: &[f32],
    key: &[T],
    value: &[T],
    stride: usize,
    position: usize,
    out: &mut [f32],
    split_context: bool,
) {
    let stop = (position + 1) * HEAD;
    let (a, b) = out.split_at_mut(OUTPUT_GROUP);
    let split = if !split_context {
        SplitKv::Off
    } else if rayon::current_num_threads() > 1 {
        SplitKv::Parallel
    } else {
        SplitKv::Serial
    };
    let run = |head: usize, out: &mut [f32]| {
        let start = head * stride;
        attend(
            math,
            &q[head * QUERY_GROUP..][..QUERY_GROUP],
            &key[start..][..stop],
            &value[start..][..stop],
            out,
            split,
        );
    };
    if matches!(split, SplitKv::Parallel) {
        join(|| run(0, a), || run(1, b));
    } else {
        run(0, a);
        run(1, b);
    }
}

#[cfg(any(test, feature = "lab"))]
pub(super) fn batch_attention_tiled<T: CacheElement>(
    math: Math,
    q: &[f32],
    key: &[T],
    value: &[T],
    stride: usize,
    position: usize,
    out: &mut [f32],
) {
    let count = q.len() / QUERY;
    if count > QUERY_TILE {
        // Keep full tiles on each side; arbitrary midpoints lose reuse.
        let mid = count.div_ceil(QUERY_TILE) / 2 * QUERY_TILE;
        let (qa, qb) = q.split_at(mid * QUERY);
        let (ya, yb) = out.split_at_mut(mid * LINEAR);
        join(
            || batch_attention_tiled(math, qa, key, value, stride, position, ya),
            || batch_attention_tiled(math, qb, key, value, stride, position + mid, yb),
        );
    } else if count == 1 {
        batch_attention(math, q, key, value, stride, position, out, false);
    } else {
        debug_assert!((2..=QUERY_TILE).contains(&count));
        let mut groups = [const { [const { None }; QUERY_TILE] }; KV_HEADS];
        for (token, row) in out.chunks_exact_mut(LINEAR).enumerate() {
            for (group, slice) in groups.iter_mut().zip(row.chunks_exact_mut(OUTPUT_GROUP)) {
                group[token] = Some(slice);
            }
        }
        let [left, right] = groups;
        let stop = (position + count) * HEAD;
        let run = |head: usize, out| {
            let start = head * stride;
            attend_query_tile(
                math,
                q,
                &key[start..][..stop],
                &value[start..][..stop],
                position,
                head,
                out,
            );
        };
        join(|| run(0, left), || run(1, right));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_projection_scratch_belongs_only_to_wide_sampling() {
        let sampling = |sampler| {
            CpuSampling::new(
                SamplingPlan::new(sampler).unwrap(),
                #[cfg(feature = "lab")]
                false,
            )
            .unwrap()
        };
        assert!(matches!(
            sampling(Sampler::Greedy),
            CpuSampling::Native {
                width: 1,
                history: None,
                ..
            }
        ));
        assert!(matches!(
            sampling(Sampler::default()),
            CpuSampling::Native {
                width: TOP,
                history: Some(_),
                ..
            }
        ));

        let settings = SamplingOptions {
            top_k: None,
            ..SamplingOptions::default()
        };
        let CpuSampling::Wide {
            logits, sampler, ..
        } = sampling(Sampler::Sample(settings))
        else {
            panic!("unbounded sampling requires the full projection row");
        };
        assert_eq!(size_of_val(logits.as_slice()), 993_280);
        assert!(sampler.history.is_some());
        #[cfg(feature = "lab")]
        assert!(matches!(
            CpuSampling::new(SamplingPlan::new(Sampler::Sample(settings)).unwrap(), true).unwrap(),
            CpuSampling::ReadoutOnly
        ));
    }

    fn same_bits(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(b).all(|(a, b)| a.to_bits() == b.to_bits()));
    }

    #[test]
    fn fresh_cpu_state_is_zeroed_and_cache_line_aligned() {
        let mut state = State::new(
            1,
            1,
            LAYERS,
            #[cfg(feature = "lab")]
            false,
        )
        .unwrap();
        for row in [
            state.recurrent.first().unwrap(),
            state.recurrent.last().unwrap(),
        ] {
            assert_eq!((row as *const StateRow).addr() % 64, 0);
            assert!(row.0.iter().all(|&value| value.to_bits() == 0));
        }
        for values in [&mut state.history, &mut state.scratch.storage] {
            assert_eq!(values.as_ptr().addr() % 64, 0);
            assert_eq!(values[0].to_bits(), 0);
            let last = values.last_mut().unwrap();
            assert_eq!(last.to_bits(), 0);
            *last = 17.0;
            assert_eq!(values.last(), Some(&17.0));
        }
    }

    #[test]
    fn clear_restarts_causal_state_without_touching_kv() {
        let mut state = State::new(
            1,
            1,
            LAYERS,
            #[cfg(feature = "lab")]
            false,
        )
        .unwrap();
        let canary = f16::from_f32(-9.0);
        match &mut state.cache {
            Cache::Half(kv) => kv.storage.fill(canary),
            #[cfg(feature = "lab")]
            Cache::Single(_) => panic!("expected f16 cache"),
        }
        const BATCH: usize = 3;
        let qkv: [f32; BATCH * CONV] = std::array::from_fn(|i| ((i % 17) as f32 - 8.0) / 16.0);
        let a = [0.8; BATCH * G_HEADS];
        let b = [0.25; BATCH * G_HEADS];

        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for math in [Math::Scalar, Math::Reference, Math::detected()] {
                for count in [1, BATCH] {
                    state.position = 1;
                    state.recurrent[..LINEAR].fill(StateRow([f32::NAN; G_DIM]));
                    state.clear();
                    assert_eq!(state.position, 0);
                    let cold = state.position == 0;
                    let mut fresh = vec![StateRow([0.0; G_DIM]); LINEAR];
                    let stale = &mut state.recurrent[..LINEAR];
                    let mut expected = vec![f32::NAN; count * LINEAR];
                    let mut actual = expected.clone();
                    let qkv = &qkv[..count * CONV];
                    let gates = [&a[..count * G_HEADS], &b[..count * G_HEADS]];
                    recurrent_batch(math, 1, false, &mut fresh, qkv, gates, &mut expected);
                    pool.install(|| {
                        recurrent_batch(math, workers, cold, stale, qkv, gates, &mut actual);
                    });
                    same_bits(&actual, &expected);
                    for (actual, expected) in stale.iter().zip(&fresh) {
                        same_bits(&actual.0, &expected.0);
                    }
                }
            }
            assert!(matches!(
                &state.cache,
                Cache::Half(kv) if kv.storage.iter().all(|&value| value == canary)
            ));
        }
    }

    #[test]
    fn convolution_recovers_overflow_before_silu() {
        let max = f32::MAX;
        let factor = 1.0 + 2.0_f32.powi(-12);
        let midpoint_low = 1.0 + 2.0_f32.powi(-11);
        for (weights, input, expected) in [
            // Even an ordinary F64 sum loses the first unit between the large terms.
            ([2.0, 1.0, 2.0, 1.0], [max, 1.0, -max, 1.0], silu(2.0)),
            // The small final tap moves a midpoint toward the upper F32.
            // Rounding the compensated F64 sum first loses that bit.
            (
                [2.0, factor, 2.0, 1.0],
                [max, factor, -max, f32::from_bits(1)],
                silu(midpoint_low.next_up()),
            ),
            // Each product is finite; the first partial sum is not.
            ([1.0; TAPS], [max, max, -max, 1.0], max),
            // A genuinely oversized negative preactivation still has a finite SiLU.
            ([2.0; TAPS], [-max; TAPS], -0.0),
            ([2.0; TAPS], [max; TAPS], f32::INFINITY),
            // A finite ordinary sum still rounds in F32 and in tap order.
            ([1.0; TAPS], [16_777_216.0, 1.0, -16_777_216.0, 0.0], 0.0),
        ] {
            assert_eq!(
                conv_silu(Math::Scalar, weights, input, None).to_bits(),
                expected.to_bits()
            );
        }
        for invalid in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN] {
            assert!(!conv_silu(Math::Scalar, [1.0; TAPS], [invalid; TAPS], None).is_finite());
        }
    }

    #[test]
    fn convolution_keeps_products_that_only_survive_when_summed() {
        let unit = f32::from_bits(1);
        for sign in [1.0_f32, -1.0] {
            // Each product is half the smallest subnormal and rounds to
            // zero alone. Their convolution followed by SiLU yields ±1 unit.
            for math in [Math::Scalar, Math::detected(), Math::Reference] {
                let result = conv_silu(math, [0.5; TAPS], [sign * unit; TAPS], None);
                assert_eq!(result.to_bits(), (sign * unit).to_bits());
            }
            // A plain F64 sum would lose the half unit between the large
            // cancelling taps too. The exact sum is 1.5 units, which rounds to 2.
            let exact = conv_silu(
                Math::Scalar,
                [1.0, 0.5, 1.0, 1.0],
                [f32::MAX, unit * sign, -f32::MAX, unit * sign],
                None,
            );
            assert_eq!(exact.to_bits(), (sign * unit).to_bits());
        }
    }

    #[test]
    fn qk_normalization_recovers_tiny_silu_values_without_changing_v() {
        let smallest = f32::from_bits(1);
        let act = |x: f32| {
            let x = f64::from(x);
            x / (1.0 + (-x).exp())
        };
        let taps = |_| [0.0, 0.0, 0.0, 1.0];
        for workers in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for math in [Math::Scalar, Math::detected(), Math::Reference] {
                // Exercise the singleton, four-token tile, and remainder
                // with nonzero history phases and tiny lanes at slab boundaries.
                let mut history = vec![f32::NAN; CONV * (TAPS - 1)];
                let mut position = 0;
                for count in [1, 6] {
                    let mut projected = vec![0.0; count * CONV];
                    for (t, row) in projected.chunks_exact_mut(CONV).enumerate() {
                        let sign = if t % 2 == 0 { 1.0 } else { -1.0 };
                        for part in row.chunks_exact_mut(LINEAR) {
                            part[1] = sign * smallest;
                            part[2] = -112.0;
                            part[3] = f32::from_bits(0x8001);
                            part[G_DIM - 1] = 0.0005;
                            part[LINEAR - 1] = -112.0;
                        }
                    }
                    let raw = projected.clone();
                    pool.install(|| {
                        prepare_qkv(math, workers, &mut projected, &mut history, position, taps);
                    });
                    for (actual, raw) in projected.chunks_exact(CONV).zip(raw.chunks_exact(CONV)) {
                        for (head, (actual, raw)) in actual
                            .chunks_exact(G_DIM)
                            .zip(raw.chunks_exact(G_DIM))
                            .enumerate()
                        {
                            let mut scale = 1.0;
                            if head < 2 * G_HEADS {
                                let sum = raw.iter().map(|&x| act(x).powi(2)).sum::<f64>();
                                scale = (sum + f64::from(crate::model::EPS)).sqrt().recip();
                                if head < G_HEADS {
                                    scale /= (G_DIM as f64).sqrt();
                                }
                            }
                            for (lane, (&value, &x)) in actual.iter().zip(raw).enumerate() {
                                let expected = (act(x) * scale) as f32;
                                if head >= 2 * G_HEADS && expected.abs() < f32::MIN_POSITIVE {
                                    assert_eq!(
                                        value.to_bits(),
                                        expected.to_bits(),
                                        "V lane {lane}"
                                    );
                                }
                                assert!(
                                    expected == 0.0 || value != 0.0,
                                    "head {head}, lane {lane}"
                                );
                                assert_eq!(value.is_sign_negative(), expected.is_sign_negative());
                                assert!(
                                    value.to_bits().abs_diff(expected.to_bits()) <= 2,
                                    "head {head}, lane {lane}, {x:e}: {value:e} != {expected:e}"
                                );
                            }
                        }
                    }
                    position += count;
                }
            }
        }
    }

    #[test]
    fn convolution_ring_matches_shifting_history_across_chunks_and_restore() {
        const CHANNELS: usize = 3;
        const WEIGHTS: [[f32; TAPS]; CHANNELS] = [
            [0.125, -0.25, 0.5, -0.75],
            [-0.75, 0.5, -0.25, 0.125],
            [-0.0, -1.0, -2.0, -3.0],
        ];
        let inputs: [[f32; CHANNELS]; 13] =
            std::array::from_fn(|i| [i as f32 - 3.0, 5.0 - (i * i) as f32 / 8.0, -0.0]);
        let bits = |row: [f32; CHANNELS]| row.map(f32::to_bits);
        for math in [Math::Scalar, Math::Reference] {
            let mut shifted = [[0.0; TAPS - 1]; CHANNELS];
            let expected = inputs.map(|input| {
                std::array::from_fn(|channel| {
                    let [a, b, c] = shifted[channel];
                    let x = input[channel];
                    shifted[channel] = [b, c, x];
                    conv_silu(math, WEIGHTS[channel], [a, b, c, x], None)
                })
            });
            let forward = |ring: &mut [f32], position: &mut usize, rows: &mut [[f32; CHANNELS]]| {
                for row in rows {
                    conv_row(
                        math,
                        row,
                        ring,
                        *position,
                        &mut ConvTiny::new(0, 0),
                        |channel| WEIGHTS[channel],
                    );
                    *position += 1;
                }
            };
            // Resume from checkpoints at each of the three ring phases, with
            // different chunk boundaries on the first pass and the replay.
            for prefix in 1..=6 {
                let mut actual = inputs;
                let mut ring = [f32::NAN; CHANNELS * (TAPS - 1)];
                let mut position = 0;
                forward(&mut ring, &mut position, &mut actual[..1]);
                forward(&mut ring, &mut position, &mut actual[1..prefix]);
                let warm = (ring, position);
                forward(&mut ring, &mut position, &mut actual[prefix..]);
                assert_eq!(actual.map(bits), expected.map(bits));

                (ring, position) = warm;
                let mut replay = inputs;
                forward(&mut ring, &mut position, &mut replay[prefix..=prefix]);
                forward(&mut ring, &mut position, &mut replay[prefix + 1..]);
                assert_eq!(&replay.map(bits)[prefix..], &expected.map(bits)[prefix..]);
            }
        }
    }

    #[test]
    fn convolution_and_l2_match_token_order_across_chunks_and_worker_counts() {
        let signal = |i: usize| ((i % 251) as f32 - 125.0) / 128.0;
        let weights = |channel| std::array::from_fn(|tap| signal(channel * TAPS + tap));
        let inputs: Vec<_> = (0..22 * CONV).map(signal).collect();
        let history = vec![f32::NAN; CONV * (TAPS - 1)];
        for workers in [1, 3, 4, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            for math in [Math::Scalar, Math::Reference, Math::detected()] {
                let (mut expected, mut expected_history) = (inputs.clone(), history.clone());
                let (mut actual, mut actual_history) = (inputs.clone(), history.clone());
                for (start, end) in [(0, 4), (4, 5), (5, 8), (8, 10), (10, 15), (15, 22)] {
                    let range = start * CONV..end * CONV;
                    for (i, row) in expected[range.clone()].chunks_exact_mut(CONV).enumerate() {
                        conv_row(
                            math,
                            row,
                            &mut expected_history,
                            start + i,
                            &mut ConvTiny::new(0, 0),
                            weights,
                        );
                        let (q, k) = row[..2 * LINEAR].split_at_mut(LINEAR);
                        for (q, k) in q.chunks_exact_mut(G_DIM).zip(k.chunks_exact_mut(G_DIM)) {
                            let qs = math.l2_scale(q) * (1.0 / (G_DIM as f32).sqrt());
                            let ks = math.l2_scale(k);
                            q.iter_mut().for_each(|x| *x *= qs);
                            k.iter_mut().for_each(|x| *x *= ks);
                        }
                    }
                    pool.install(|| {
                        prepare_qkv(
                            math,
                            workers,
                            &mut actual[range.clone()],
                            &mut actual_history,
                            start,
                            weights,
                        );
                    });
                    same_bits(&actual[range.clone()], &expected[range]);
                    same_bits(&actual_history, &expected_history);
                }
            }
        }
    }

    #[test]
    fn batched_recurrence_matches_token_order_across_worker_counts() {
        const COUNT: usize = 3;
        let qkv: [f32; COUNT * CONV] = std::array::from_fn(|i| ((i % 251) as f32 - 125.0) / 2048.0);
        let a: [f32; COUNT * G_HEADS] = std::array::from_fn(|i| 0.75 + (i % 31) as f32 / 256.0);
        let b: [f32; COUNT * G_HEADS] = std::array::from_fn(|i| 0.25 + (i % 23) as f32 / 128.0);
        let math = Math::detected();
        let mut expected = vec![StateRow([0.125; G_DIM]); LINEAR];
        let mut rows = [f32::NAN; COUNT * LINEAR];
        for (token, y) in rows.chunks_exact_mut(LINEAR).enumerate() {
            recurrent_batch(
                math,
                1,
                false,
                &mut expected,
                &qkv[token * CONV..][..CONV],
                [
                    &a[token * G_HEADS..][..G_HEADS],
                    &b[token * G_HEADS..][..G_HEADS],
                ],
                y,
            );
        }
        assert!(rows.iter().all(|value| value.is_finite()));
        for workers in [1, 2] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let mut state = vec![StateRow([0.125; G_DIM]); LINEAR];
            let mut output = [f32::NAN; COUNT * LINEAR];
            pool.install(|| {
                recurrent_batch(
                    math,
                    workers,
                    false,
                    &mut state,
                    &qkv,
                    [&a, &b],
                    &mut output,
                );
            });
            assert_eq!(output.map(f32::to_bits), rows.map(f32::to_bits));
            for (actual, expected) in state.iter().zip(&expected) {
                assert_eq!(actual.0.map(f32::to_bits), expected.0.map(f32::to_bits));
            }
        }
    }

    #[cfg(feature = "lab")]
    #[test]
    fn scalar_prefix_reserves_only_the_state_it_can_use() {
        let no_attention = State::new(MAX_CONTEXT, 1, 3, true).unwrap();
        let Cache::Single(keys) = &no_attention.cache else {
            panic!("reference cache should use f32");
        };
        assert!(keys.storage.allocation.is_none());

        let mut state = State::new(2, 1, 4, true).unwrap();
        assert_eq!(std::mem::size_of_val(&*state.recurrent), 3 * 1024 * 1024);
        assert_eq!(std::mem::size_of_val(&*state.history), 216 * 1024);
        let Cache::Single(keys) = &mut state.cache else {
            panic!("reference cache should use f32");
        };
        // A single full-attention layer has 4 KiB of F32 KV per position.
        assert_eq!(std::mem::size_of_val(&*keys.storage), 8 * 1024);
        let key = [1.0; KV];
        let value = [2.0; KV];
        keys.update(Math::Scalar, 0, 1, &key, &value, &[], &mut [], 0);
        assert_eq!(keys.storage.last(), Some(&2.0));
    }

    #[cfg(feature = "lab")]
    #[test]
    fn cropped_terminal_gdn_preserves_causal_state_and_next_readout() {
        use std::num::NonZeroUsize;

        use super::super::topology::CpuWorkers;
        use crate::artifact::{Kind, Layer, Plan, Tensor, Weights};
        use crate::model::Rope;

        let q4 = |k: usize, rows: usize| Tensor::new(0, k as u16, rows as u32, Kind::Q4);
        let qkv = q4(HIDDEN, CONV);
        let float_tensor = |k: usize, rows: usize| {
            Tensor::new(qkv.byte_len() as u32, k as u16, rows as u32, Kind::F32)
        };
        let conv = float_tensor(TAPS, CONV);
        let norm = float_tensor(HIDDEN, 1);
        let embedding_tensor = q4(HIDDEN, 2);
        // All matrix descriptors share the same synthetic packed values:
        // one nonzero coefficient at the start of every block.
        let mut bytes = vec![0; conv.byte_range().end];
        let (packed, floats) = bytes.split_at_mut(qkv.byte_len());
        for block in packed.chunks_exact_mut(Kind::Q4.block_bytes()) {
            block[..2].copy_from_slice(&0x2c00_u16.to_le_bytes());
            block[4] = 1;
            block[16] = 1;
        }
        for weight in floats.chunks_exact_mut(4) {
            weight.copy_from_slice(&1.0_f32.to_le_bytes());
        }
        let layer = Layer {
            input_norm: norm,
            post_norm: norm,
            gate: q4(HIDDEN, FFN),
            up: q4(HIDDEN, FFN),
            down: q4(FFN, HIDDEN),
            mixer: Mixer::Gdn(Gdn {
                qkv,
                z: q4(HIDDEN, LINEAR),
                alpha: q4(HIDDEN, G_HEADS),
                beta: q4(HIDDEN, G_HEADS),
                out: q4(LINEAR, HIDDEN),
                conv,
                dt_bias: float_tensor(G_HEADS, 1),
                a: float_tensor(G_HEADS, 1),
                norm: float_tensor(G_DIM, 1),
            }),
        };
        let cpu = Cpu::new(
            Arc::new(Weights {
                bytes,
                plan: Plan {
                    embedding: embedding_tensor,
                    final_norm: norm,
                    layers: [layer; LAYERS],
                },
            }),
            Rope::shared().unwrap(),
            CpuWorkers {
                threads: NonZeroUsize::MIN,
                logical_cpus: NonZeroUsize::MIN,
            },
        )
        .unwrap();
        let dot = Dot::reference();
        let exec = cpu.reference(&dot);
        let mut full = State::new(2, 1, 1, true).unwrap();
        let mut cropped = State::new(2, 1, 1, true).unwrap();
        let unused_phase = [[-1.0, -2.0]; ROTARY_PAIRS];
        cropped.scratch.batch(1).phase[0] = unused_phase;
        let mut input = [0.0; HIDDEN];
        dot.embedding(&cpu.weights.bytes, embedding_tensor, 0, &mut input);

        cpu.pool.install(|| {
            full.forward(exec, &[0], true);
            cropped.forward(exec, &[0], false);
            assert_eq!(cropped.scratch.batch(1).phase[0], unused_phase);
            assert_eq!(cropped.scratch.hidden_at(0), &input);
            assert_ne!(full.scratch.hidden_at(0), &input);
            assert_eq!(full.position, cropped.position);
            assert_eq!(&*full.history, &*cropped.history);
            for (a, b) in full.recurrent.iter().zip(&*cropped.recurrent) {
                assert_eq!(a.0.map(f32::to_bits), b.0.map(f32::to_bits));
            }

            full.forward(exec, &[1], true);
            cropped.forward(exec, &[1], true);
            assert!(full.final_hidden.0.iter().all(|x| x.is_finite()));
            assert_eq!(
                full.final_hidden.0.map(f32::to_bits),
                cropped.final_hidden.0.map(f32::to_bits)
            );
        });
    }

    #[test]
    fn scratch_keeps_hidden_readout_separate_from_reused_projection_space() {
        let mut scratch = Scratch::new(3).unwrap();
        for count in [1, 3, 2, 1] {
            let batch = scratch.batch(count);
            batch.hidden[(count - 1) * HIDDEN..].fill(count as f32);
            batch.normalized.fill(-1.0);
            batch.big.fill(-2.0);
            batch.aux.fill(-3.0);
            batch.mixed.fill(-4.0);
            batch.gates.fill(-5.0);
            batch.phase[count - 1].fill([-6.0, -7.0]);
            assert_eq!(
                scratch.hidden_at((count - 1) * HIDDEN),
                &[count as f32; HIDDEN]
            );
        }
    }

    #[test]
    fn chunk_writes_cropped_kv_and_reads_only_causal_prefix() {
        let mut kv = KeysValues::<f16>::new(4, 2).unwrap();
        let key = [0.0; 2 * KV];
        let mut value = [0.0; 2 * KV];
        for (t, row) in value.chunks_exact_mut(KV).enumerate() {
            row[0] = 2.0 + 2.0 * t as f32;
            row[HEAD] = 6.0 - 4.0 * t as f32;
        }
        let query = [0.0; 2 * QUERY];
        let mut out = [0.0; 2 * LINEAR];
        kv.update(Math::Scalar, 1, 0, &key, &value, &query, &mut out, 0);
        for (t, (left, right)) in [(1.0, 3.0), (1.5, 2.0)].into_iter().enumerate() {
            for (head, row) in out[t * LINEAR..][..LINEAR].chunks_exact(HEAD).enumerate() {
                assert_eq!(row[0], if head < Q_PER_KV { left } else { right });
            }
        }

        // No query requests for this chunk. Its K/V must still be visible.
        let mut skipped = [0.0; KV];
        skipped[0] = 6.0;
        skipped[HEAD] = -2.0;
        kv.update(Math::Scalar, 1, 2, &key[..KV], &skipped, &[], &mut [], 1);
        kv.update(
            Math::Scalar,
            1,
            3,
            &key[..KV],
            &value[..KV],
            &query[..QUERY],
            &mut out[..LINEAR],
            0,
        );
        for (head, row) in out[..LINEAR].chunks_exact(HEAD).enumerate() {
            assert_eq!(row[0], if head < Q_PER_KV { 1.75 } else { 1.5 });
        }
    }

    #[test]
    fn cache_keeps_layers_heads_and_key_value_planes_disjoint() {
        let cases = [
            (0, [1.0, -1.0], [2.0, 4.0]),
            (ATTENTION_LAYERS - 1, [-2.0, 2.0], [3.0, 9.0]),
        ];
        let mut kv = KeysValues::<f16>::new(2, ATTENTION_LAYERS).unwrap();
        for (layer, [ka, kb], [va, vb]) in cases {
            let mut key = [0.0; KV];
            let mut value = [0.0; KV];
            (key[0], key[HEAD]) = (ka, kb);
            (value[0], value[HEAD]) = (va, vb);
            kv.update(Math::Scalar, layer, 0, &key, &value, &[], &mut [], 0);
        }
        let zero = [0.0; KV];
        let mut query = [0.0; QUERY];
        (query[0], query[QUERY_GROUP]) = (16.0, 16.0);
        let mut out = [0.0; LINEAR];
        for (layer, keys, values) in cases {
            kv.update(Math::Scalar, layer, 1, &zero, &zero, &query, &mut out, 0);
            for ((key, value), actual) in keys
                .into_iter()
                .zip(values)
                .zip([out[0], out[OUTPUT_GROUP]])
            {
                let expected = value * crate::model::sigmoid(key) * 0.5;
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn cache_rejects_a_cross_head_write_before_touching_either_plane() {
        let mut kv = KeysValues::<f16>::new(2, 1).unwrap();
        let canary = f16::from_f32(-9.0);
        kv.storage.fill(canary);
        let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            kv.update(
                Math::Scalar,
                0,
                1,
                &[1.0; 2 * KV],
                &[2.0; 2 * KV],
                &[],
                &mut [],
                2,
            );
        }));
        assert!(failed.is_err());
        assert!(kv.storage.iter().all(|&value| value == canary));
    }

    #[test]
    fn cache_rejects_a_layout_larger_than_isize_max() {
        let bytes_per_position = 2 * ATTENTION_LAYERS * KV * size_of::<f16>();
        let too_large = isize::MAX as usize / bytes_per_position + 1;
        assert!(matches!(
            KeysValues::<f16>::new(too_large, ATTENTION_LAYERS),
            Err(Error::CpuBufferSizeOverflow { buffer: "KV cache" })
        ));
    }

    #[test]
    fn batch_attention_schedules_preserve_causal_outputs_bit_for_bit() {
        const DEEP_PREFIX: usize = 1_024;
        const TOKENS: usize = 5;
        const LIVE: usize = DEEP_PREFIX + TOKENS;
        const STRIDE: usize = (LIVE + 1) * HEAD;
        let signal = |i: usize, salt: u32| {
            let bits = (i as u32 ^ salt).wrapping_mul(0x9e37_79b9);
            ((bits >> 20) as f32 - 2048.0) / 2048.0
        };
        let cache = |salt| {
            (0..KV_HEADS * STRIDE)
                .map(|i| {
                    if i % STRIDE >= LIVE * HEAD {
                        f16::NAN
                    } else {
                        f16::from_f32(signal(i, salt))
                    }
                })
                .collect::<Vec<_>>()
        };
        let key = cache(21);
        let value = cache(311);
        let query: Vec<_> = (0..TOKENS * QUERY).map(|i| signal(i, 137)).collect();
        let math = Math::detected();
        let run = |count, prefix, workers| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(workers)
                .build()
                .unwrap();
            let mut out = vec![f32::NAN; count * LINEAR];
            pool.install(|| {
                batch_attention(
                    math,
                    &query[..count * QUERY],
                    &key,
                    &value,
                    STRIDE,
                    prefix,
                    &mut out,
                    false,
                );
            });
            out
        };
        for (count, prefix) in [(2, 30), (3, 30), (3, DEEP_PREFIX), (TOKENS, 30)] {
            let serial = run(count, prefix, 1);
            assert!(serial.iter().all(|x| x.is_finite()));
            for workers in [2, 6] {
                assert!(
                    serial
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(run(count, prefix, workers).into_iter().map(f32::to_bits))
                );
            }
        }
    }

    #[test]
    fn tiled_attention_respects_prefix_and_partial_causal_tile() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        #[derive(Clone, Copy)]
        struct Watched<'a>(f16, &'a AtomicUsize);

        impl CacheElement for Watched<'_> {
            fn read(source: &[Self], dest: &mut [f32; HEAD]) {
                source[0].1.fetch_add(1, Ordering::Relaxed);
                for (out, item) in dest.iter_mut().zip(source) {
                    *out = item.0.to_f32();
                }
            }
        }

        fn watch<'a>(cache: &[f16], reads: &'a [AtomicUsize]) -> Vec<Watched<'a>> {
            cache
                .iter()
                .enumerate()
                .map(|(i, &v)| Watched(v, &reads[i / HEAD]))
                .collect()
        }

        const PREFIX: usize = 2;
        const TOKENS: usize = QUERY_TILE + 1;
        const LIVE: usize = PREFIX + TOKENS;
        const STRIDE: usize = (LIVE + 1) * HEAD;
        let mut key = [f16::ZERO; KV_HEADS * STRIDE];
        let mut value = key;
        for head in 0..KV_HEADS {
            for p in 0..LIVE {
                let offset = head * STRIDE + p * HEAD;
                key[offset] = f16::from_f32(p as f32 - 2.0);
                value[offset] = f16::from_f32((2 * p + 2 + 3 * head) as f32);
                value[offset + 1] = f16::from_f32((7_i32 - p as i32) as f32);
            }
            key[head * STRIDE + LIVE * HEAD] = f16::NAN;
            value[head * STRIDE + LIVE * HEAD] = f16::NAN;
        }
        let mut query = [0.0; TOKENS * QUERY];
        for (token, row) in query.chunks_exact_mut(QUERY).enumerate() {
            for (h, q) in row.chunks_exact_mut(2 * HEAD).enumerate() {
                q[0] = ((token + 2 * h) as f32 % 5.0 - 2.0) * 8.0;
                q[HEAD] = if h % 2 == 0 { 0.0 } else { 1.0 };
            }
        }
        let (mut tiled, mut plain) = ([0.0; TOKENS * LINEAR], [0.0; TOKENS * LINEAR]);
        let key_reads = [const { AtomicUsize::new(0) }; KV_HEADS * (LIVE + 1)];
        let value_reads = [const { AtomicUsize::new(0) }; KV_HEADS * (LIVE + 1)];
        batch_attention_tiled(
            Math::Scalar,
            &query,
            &watch(&key, &key_reads),
            &watch(&value, &value_reads),
            STRIDE,
            PREFIX,
            &mut tiled,
        );
        batch_attention(
            Math::Scalar,
            &query,
            &key,
            &value,
            STRIDE,
            PREFIX,
            &mut plain,
            false,
        );
        assert_eq!(tiled, plain);
        for (i, (k, v)) in key_reads.iter().zip(&value_reads).enumerate() {
            let position = i % (LIVE + 1);
            let expected =
                usize::from(position < PREFIX + QUERY_TILE) + usize::from(position < LIVE);
            assert_eq!(k.load(Ordering::Relaxed), expected);
            assert_eq!(v.load(Ordering::Relaxed), expected);
        }
        for (i, (q, out)) in query
            .chunks_exact(2 * HEAD)
            .zip(tiled.chunks_exact(HEAD))
            .enumerate()
        {
            let token = i / Q_HEADS;
            let kv_head = (i % Q_HEADS) / Q_PER_KV;
            let mut denominator = 0.0;
            let mut numerator = [0.0; 2];
            for p in 0..=PREFIX + token {
                let offset = kv_head * STRIDE + p * HEAD;
                let prob = (f64::from(q[0]) * key[offset].to_f64() / 16.0).exp();
                denominator += prob;
                numerator[0] += value[offset].to_f64() * prob;
                numerator[1] += value[offset + 1].to_f64() * prob;
            }
            let gate = 1.0 / (1.0 + (-f64::from(q[HEAD])).exp());
            assert!((f64::from(out[0]) - gate * numerator[0] / denominator).abs() < 1e-5);
            assert!((f64::from(out[1]) - 0.5 * numerator[1] / denominator).abs() < 1e-5);
            assert!(out[2..].iter().all(|&x| x == 0.0));
        }
    }
}
