use super::{Recorder, Shader};
use crate::artifact::{Kind, Mixer, Plan, Tensor};
#[cfg(feature = "lab")]
use crate::lab::VulkanVariant;
use crate::model::{CONV, FFN, G_DIM, G_HEADS, HEAD, HIDDEN, KV_HEADS, LAYERS, LINEAR, Q_HEADS};
use crate::sampling::WINDOW;
use crate::session::{HistoryMode, SamplingPlan, SamplingRoute};
use crate::{Error, MAX_CONTEXT, VOCAB_SIZE};

pub(super) const CHUNK: usize = 32;
#[cfg(feature = "lab")]
pub(super) const MAX_CHUNK: usize = 64;
#[cfg(feature = "lab")]
pub(super) const GDN_TRI_WORDS: usize = G_HEADS * (2 * MAX_CHUNK * MAX_CHUNK + 2 * MAX_CHUNK);
pub(super) const PACKED_GROUP_WORDS: usize = 11;
pub(super) const ATTENTION_LAYERS: usize = LAYERS / 4;
const GDN_LAYERS: usize = LAYERS - ATTENTION_LAYERS;
const STATE_WORDS: usize = G_HEADS * G_DIM * G_DIM;
// Three rotating convolution history planes of CONV words (gdn_prepare.comp).
const CONV_WORDS: usize = 3 * CONV;
const KV_WORDS_PER_POS: usize = KV_HEADS * HEAD / 2;
const Q_PROJECTION_WIDTH: usize = 2 * Q_HEADS * HEAD;
const KV_PROJECTION_WIDTH: usize = 2 * KV_HEADS * HEAD;
const AUX_WIDTH: usize = LINEAR + 2 * G_HEADS;
const SPLIT_TILES: u32 = 8;
const LONG_SPLIT_TILES: u32 = 32;
// Keep in sync with the unconditional one-tile cutoff in attention_split.glsl.
const SINGLE_TILE_PREFIX: usize = 128;
#[cfg(feature = "lab")]
const LONG_SPLIT_START: u32 = 4096;
const TUNED_PREFILL_SPLIT_START: usize = 4096;
pub(super) const TUNED_DEEP_SPLIT_START: usize = 8192;
const PREFILL_QUERY_TILE: u32 = 4;
const PARTIAL_WORDS: usize = SPLIT_TILES as usize * Q_HEADS * (HEAD + 2);
pub(super) const EMBED_GROUPS: u32 = (HIDDEN / 256) as u32; // One Q6_K block per workgroup.
pub(super) const HEAD_GROUPS: usize = VOCAB_SIZE.div_ceil(128);
pub(super) const HEAD_FAN_IN: usize = 8;
pub(super) const ARGMAX_MERGE_FAN_IN: usize = 256; // shaders/head_merge.comp
const _: () = assert!(HEAD_GROUPS.div_ceil(ARGMAX_MERGE_FAN_IN) <= HEAD_FAN_IN);
const SAMPLE_MERGE_MAX_LISTS: u32 = 4; // shaders/sample.comp
// Narrow prefixes are cheaper with a separate parallel merge.
const SAMPLE_MERGE_MIN_WIDTH: u32 = 8;
// See shaders/history.glsl: four byte counts in each uint, no 8-bit storage feature.
pub(super) const HISTORY_COUNT_WORDS: usize = VOCAB_SIZE.div_ceil(size_of::<u32>());
const RING_WORDS: usize = 2 + WINDOW;

fn native_width(sampling: SamplingPlan) -> usize {
    match sampling.route {
        SamplingRoute::Argmax => 1,
        SamplingRoute::Bounded(width) => width,
        SamplingRoute::Wide(_) => 0,
    }
}

fn sample_list_limit(top: u32) -> u32 {
    match top {
        1 => HEAD_FAN_IN as u32,
        SAMPLE_MERGE_MIN_WIDTH.. => SAMPLE_MERGE_MAX_LISTS,
        _ => 1,
    }
}

const fn head_merge_fan_in(width: usize) -> usize {
    if width == 1 {
        ARGMAX_MERGE_FAN_IN
    } else {
        HEAD_FAN_IN
    }
}

fn candidate_bank_words(width: usize) -> [usize; 2] {
    let list_words = 2 * width;
    [
        HEAD_GROUPS * list_words,
        HEAD_GROUPS.div_ceil(head_merge_fan_in(width)) * list_words,
    ]
}

#[derive(Clone, Copy, Default)]
pub(super) struct PackedProfile {
    pub(super) tuned: bool,
}

#[derive(Clone, Copy)]
pub(super) enum AttentionPosition {
    // One past the current query, including all K/V rows this chunk writes.
    KnownPrefix(usize),
    // An intermediate full append chunk omits the final-layer query.
    PrefillBody,
    PendingReadout(AttentionGrid),
    DecodeBurst { deep: bool },
}

#[derive(Clone, Copy)]
struct HistoryLayout {
    counts: u32,
    ring: u32,
}

struct NativeSampling {
    plan: SamplingPlan,
    candidates: [u32; 2],
}

pub(super) struct Arena {
    pub(super) size: u64,
    pub(super) causal_end: u64,
    pub(super) logits: u32,
    pub(super) chunk: usize,
    pub(super) tuned: bool,
    #[cfg(feature = "lab")]
    triangular: Option<u32>,
    #[cfg(feature = "lab")]
    variant: Option<VulkanVariant>,
    #[cfg(feature = "lab")]
    pub(super) tied_block_major: bool,
    context_len: usize,
    packed: Option<u32>,
    state: [u32; GDN_LAYERS],
    conv: [u32; GDN_LAYERS],
    kv: [[u32; 2]; ATTENTION_LAYERS],
    pub(super) kv_addresses: [[u64; 2]; ATTENTION_LAYERS],
    native: Option<NativeSampling>,
    history: Option<HistoryLayout>,
    hidden: u32,
    normed: u32,
    mixer: u32,
    wide: u32,
    aux: u32,
    mixed: u32,
    partials: u32,
    final_norm: u32,
}

#[derive(Default)]
struct Layout(u32);

impl Layout {
    fn take(&mut self, words: usize) -> Result<u32, Error> {
        let start = self.0;
        self.0 = u32::try_from(words)
            .ok()
            .and_then(|words| start.checked_add(words))
            .ok_or_else(arena_overflow)?;
        Ok(start)
    }

    fn bytes(&self) -> u64 {
        u64::from(self.0) * 4
    }
}

fn arena_overflow() -> Error {
    Error::BackendFailure("Vulkan arena exceeds 32-bit word offsets".into())
}

impl Arena {
    #[cfg(test)]
    pub(super) fn new(context_len: usize) -> Result<Self, Error> {
        Self::layout(
            context_len,
            SamplingPlan::new(crate::Sampler::default())?,
            false,
            None,
            #[cfg(feature = "lab")]
            None,
        )
    }

    pub(super) fn layout(
        context_len: usize,
        sampling: SamplingPlan,
        separate_kv: bool,
        packed: Option<PackedProfile>,
        #[cfg(feature = "lab")] variant: Option<VulkanVariant>,
    ) -> Result<Self, Error> {
        if !(1..=MAX_CONTEXT).contains(&context_len) {
            return Err(Error::InvalidContext(context_len));
        }
        let tuned = packed.is_some_and(|profile| profile.tuned);
        #[cfg(feature = "lab")]
        let triangular_chunk = variant.and_then(VulkanVariant::gdn_chunk);
        #[cfg(feature = "lab")]
        let chunk = triangular_chunk.unwrap_or(CHUNK);
        #[cfg(not(feature = "lab"))]
        let chunk = CHUNK;
        let chunk = chunk.min(context_len);
        let mut layout = Layout::default();
        let mut state = [0; GDN_LAYERS];
        let mut conv = [0; GDN_LAYERS];
        // Keep causal tensors together for checkpoint copies.
        for state in &mut state {
            *state = layout.take(STATE_WORDS)?;
        }
        for conv in &mut conv {
            *conv = layout.take(CONV_WORDS)?;
        }
        let causal_end = layout.bytes();
        let width = native_width(sampling);
        let history = if width != 0 && sampling.history != HistoryMode::None {
            Some(HistoryLayout {
                counts: layout.take(HISTORY_COUNT_WORDS)?,
                ring: layout.take(RING_WORDS)?,
            })
        } else {
            None
        };
        let kv_words = context_len
            .checked_mul(KV_WORDS_PER_POS)
            .ok_or_else(arena_overflow)?;
        let mut kv = [[0; 2]; ATTENTION_LAYERS];
        if !separate_kv {
            for [k, v] in &mut kv {
                *k = layout.take(kv_words)?;
                *v = layout.take(kv_words)?;
            }
        }
        let hidden = layout.take(chunk * HIDDEN)?;
        let normed = layout.take(chunk * HIDDEN)?;
        let mixer = layout.take(chunk * HIDDEN)?;
        // GDN QKV, attention Q/gate (with K/V for singletons), FFN gate/up,
        // and the head use wide scratch at different times. Raw logits and
        // candidates are exclusive; the final norm stays live across head calls.
        let [first_words, second_words] = candidate_bank_words(width);
        let wide = layout.take(
            (chunk * CONV)
                .max(chunk * 2 * FFN)
                .max(chunk * Q_PROJECTION_WIDTH)
                .max(Q_PROJECTION_WIDTH + KV_PROJECTION_WIDTH)
                .max(first_words + second_words)
                .max(VOCAB_SIZE),
        )?;
        let native = (width != 0).then(|| NativeSampling {
            plan: sampling,
            // The bank is contained in the region just allocated by Layout::take.
            candidates: [wide, wide + first_words as u32],
        });
        let aux = layout.take(chunk * AUX_WIDTH.max(FFN).max(KV_PROJECTION_WIDTH))?;
        let mixed = layout.take(chunk * LINEAR.max(Q_HEADS * HEAD))?;
        let wide_partials = tuned && context_len >= TUNED_DEEP_SPLIT_START;
        #[cfg(feature = "lab")]
        let wide_partials = wide_partials || variant == Some(VulkanVariant::PackedLongAttention);
        let partial_words = if context_len <= SINGLE_TILE_PREFIX {
            0
        } else if wide_partials {
            LONG_SPLIT_TILES as usize * Q_HEADS * (HEAD + 2)
        } else {
            PARTIAL_WORDS
        };
        let partials = layout.take(partial_words)?;
        let final_norm = layout.take(HIDDEN)?;
        #[cfg(feature = "lab")]
        let triangular = triangular_chunk
            .map(|_| layout.take(GDN_TRI_WORDS))
            .transpose()?;
        let packed = packed
            .map(|_| layout.take(chunk * (FFN / 32) * PACKED_GROUP_WORDS))
            .transpose()?;
        let size = layout.bytes();
        // Paired attention readout adds a 32-bit byte offset to the arena address.
        if size > 1_u64 << 32 {
            return Err(Error::BackendFailure(
                "Vulkan arena exceeds 32-bit byte offsets".into(),
            ));
        }
        Ok(Self {
            size,
            causal_end,
            logits: wide,
            chunk,
            tuned,
            #[cfg(feature = "lab")]
            triangular,
            #[cfg(feature = "lab")]
            variant,
            #[cfg(feature = "lab")]
            tied_block_major: false,
            context_len,
            packed,
            state,
            conv,
            kv,
            native,
            history,
            hidden,
            normed,
            mixer,
            wide,
            aux,
            mixed,
            kv_addresses: [[0; 2]; ATTENTION_LAYERS],
            partials,
            final_norm,
        })
    }

    pub(super) fn native_sampling(&self) -> bool {
        self.native.is_some()
    }

    pub(super) fn state_and_history_bytes(&self) -> u64 {
        self.history.map_or(self.causal_end, |history| {
            (u64::from(history.ring) + RING_WORDS as u64) * 4
        })
    }

    pub(super) fn initial_history_range(&self) -> Option<std::ops::Range<u64>> {
        self.history
            .map(|history| u64::from(history.counts) * 4..self.state_and_history_bytes())
    }

    pub(super) fn kv_buffer_size(context_len: usize) -> u64 {
        // Context length has already been validated by layout().
        (context_len * KV_WORDS_PER_POS * 4) as u64
    }

    #[cfg(feature = "lab")]
    pub(super) fn cache_offsets(&self, layer: usize) -> [u32; 2] {
        self.kv[layer]
    }

    pub(super) fn final_norm(&self) -> u32 {
        self.final_norm
    }
}

fn cache_args(mut args: [u32; 26], [key, value]: [u64; 2]) -> [u32; 26] {
    args[11..15].copy_from_slice(&[
        key as u32,
        (key >> 32) as u32,
        value as u32,
        (value >> 32) as u32,
    ]);
    args
}

pub(super) fn cache_store_args(
    arena: &Arena,
    layer: usize,
    projection: u32,
    norm: u32,
    rope: u32,
    mode: u32,
    count: u32,
) -> [u32; 26] {
    let [k, v] = arena.kv[layer];
    let rows = Rows {
        mode,
        count,
        first: 0,
    };
    cache_args(
        rows.args(&[projection, k, v, norm, rope]),
        arena.kv_addresses[layer],
    )
}

pub(super) fn word(tensor: Tensor) -> u32 {
    debug_assert!(tensor.offset().is_multiple_of(4));
    (tensor.offset() / 4) as u32
}

/// Records a producer and orders later compute work, including WAR dependencies
/// where a later producer reuses the same scratch. Read-only siblings can be
/// recorded together with `Recorder::dispatch` and share this barrier.
fn stage(rec: &Recorder<'_>, shader: Shader, args: [u32; 26], groups: [u32; 3]) {
    rec.dispatch(shader, args, groups);
    rec.compute_barrier();
}

#[derive(Clone, Copy)]
struct Rows {
    mode: u32,
    count: u32,
    first: u32,
}

#[derive(Clone, Copy)]
struct ProjectInput {
    float: u32,
    packed: Option<u32>,
    skip_narrow: bool,
}

impl ProjectInput {
    fn packed_for(self, rows: Rows) -> Option<u32> {
        self.packed.filter(|_| !self.skip_narrow || rows.len() != 1)
    }
}

impl Rows {
    fn args(self, tail: &[u32]) -> [u32; 26] {
        let mut args = [0; 26];
        args[..3].copy_from_slice(&[self.mode, self.count, self.first]);
        args[3..3 + tail.len()].copy_from_slice(tail);
        args
    }

    fn len(self) -> u32 {
        self.count - self.first
    }

    fn norm(self, rec: &Recorder<'_>, src: u32, dst: u32, weights: Tensor, canonical: bool) {
        stage(
            rec,
            Shader::Norm,
            self.args(&[src, dst, HIDDEN as u32, word(weights), u32::from(canonical)]),
            [1, self.len(), 1],
        );
    }

    #[cfg(feature = "lab")]
    fn residual_norm(self, rec: &Recorder<'_>, src: u32, residual: u32, dst: u32, weights: Tensor) {
        stage(
            rec,
            Shader::ResidualNormLab,
            self.args(&[src, dst, HIDDEN as u32, word(weights), 0, residual]),
            [1, self.len(), 1],
        );
    }

    fn projection(
        self,
        src: u32,
        dst: u32,
        trailing_dst: Option<u32>,
        tensors: &[Tensor],
    ) -> (Shader, [u32; 26], [u32; 3]) {
        let mut args = self.args(&[src, tensors[0].k() as u32, 0, dst]);
        debug_assert!(tensors.len() <= 4);
        let mut rows = 0;
        for (i, &tensor) in tensors.iter().enumerate() {
            debug_assert_eq!(tensor.k(), tensors[0].k());
            let block_words = match tensor.kind {
                Kind::Q4 => 36,
                Kind::Q6 => 53,
                Kind::F32 => unreachable!("model projections are quantized"),
            };
            args[7 + 3 * i..10 + 3 * i].copy_from_slice(&[
                word(tensor),
                tensor.rows() as u32,
                block_words,
            ]);
            rows += tensor.rows() as u32;
        }
        args[5] = if let Some(trailing) = trailing_dst {
            debug_assert!(tensors.len() > 1);
            args[21] = trailing;
            tensors[0].rows() as u32
        } else {
            rows
        };
        args[19] = rows;
        if self.len() == 1 {
            (Shader::Project, args, [rows, 1, 1])
        } else {
            (
                Shader::ProjectBatch,
                args,
                [rows.div_ceil(32), self.len().div_ceil(8), 1],
            )
        }
    }

    fn project_input(self, arena: &Arena, src: u32, width: usize) -> ProjectInput {
        let packed = arena.packed;
        let skip_narrow = arena.tuned;
        #[cfg(feature = "lab")]
        let skip_narrow = skip_narrow || arena.variant == Some(VulkanVariant::PackedSkipNarrow);
        #[cfg(feature = "lab")]
        let packed = packed.filter(|_| {
            !(arena.variant == Some(VulkanVariant::PackedPrefillHead) && self.mode != 0)
        });
        ProjectInput {
            float: src,
            packed,
            skip_narrow: skip_narrow && width == HIDDEN,
        }
    }

    fn prepare(self, rec: &Recorder<'_>, arena: &Arena, src: u32, width: usize) -> ProjectInput {
        let input = self.project_input(arena, src, width);
        if let Some(dst) = input.packed_for(self) {
            self.pack(rec, src, width, dst, 0);
        }
        input
    }

    fn pack(self, rec: &Recorder<'_>, src: u32, width: usize, dst: u32, guard: u32) {
        let mut args = self.args(&[src, width as u32, dst]);
        args[19] = guard;
        activation_pack(rec, args);
    }

    fn dispatch_projection(
        self,
        rec: &Recorder<'_>,
        input: ProjectInput,
        dst: u32,
        trailing_dst: Option<u32>,
        tensors: &[Tensor],
    ) {
        let (shader, args, groups) = self.projection(input.float, dst, trailing_dst, tensors);
        let (shader, args, groups) = if let Some(offset) = input.packed_for(self) {
            let mut args = args;
            args[20] = offset;
            let (shader, groups) = if self.len() == 1 {
                (
                    Shader::ProjectPackedDot,
                    packed_matvec_groups(args[19], args[4]),
                )
            } else {
                (Shader::ProjectBatchPackedDot, groups)
            };
            (shader, args, groups)
        } else {
            (shader, args, groups)
        };
        rec.dispatch(shader, args, groups);
    }

    fn project(self, rec: &Recorder<'_>, arena: &Arena, src: u32, dst: u32, tensors: &[Tensor]) {
        self.dispatch_projection(
            rec,
            self.prepare(rec, arena, src, tensors[0].k()),
            dst,
            None,
            tensors,
        );
        rec.compute_barrier();
    }

    fn element(self, rec: &Recorder<'_>, op: u32, dst: u32, src: u32, width: usize) {
        stage(
            rec,
            Shader::Element,
            self.args(&[op, dst, src, width as u32]),
            [(width as u32).div_ceil(128), self.len(), 1],
        );
    }
}

pub(super) fn packed_matvec_groups(rows: u32, width: u32) -> [u32; 3] {
    let rows_per_group = match width {
        1024 => 4,
        2048 => 2,
        3584 => 1,
        _ => unreachable!("unsupported packed projection width"),
    };
    [rows.div_ceil(rows_per_group), 1, 1]
}

pub(super) fn activation_pack(rec: &Recorder<'_>, args: [u32; 26]) {
    stage(
        rec,
        Shader::ActivationPack,
        args,
        [args[4] / 32, args[1] - args[2], 1],
    );
}

// Workgroup X covers K/V heads; these are the remaining dispatch and split
// parameters. They also identify equivalent singleton recordings.
pub(super) type AttentionGrid = (u32, u32, u32, u32);

pub(super) fn singleton_attention_grid(arena: &Arena, prefix: usize, mode: u32) -> AttentionGrid {
    debug_assert!(matches!(mode, 0 | 2));
    attention_grid(
        Rows {
            mode,
            count: 1,
            first: 0,
        },
        arena,
        AttentionPosition::KnownPrefix(prefix),
    )
}

/// Grid and split parameters for the existing attention shaders. Only singleton
/// queries use split-KV, including the cropped last layer of a prefill chunk.
fn attention_grid(active: Rows, arena: &Arena, position: AttentionPosition) -> AttentionGrid {
    // A prerecorded burst has no fixed prefix, but a small session cannot
    // reach a split query. The shader consumes four rows per prefill group.
    let row_groups = active.len().div_ceil(PREFILL_QUERY_TILE);
    match position {
        AttentionPosition::KnownPrefix(prefix) if prefix <= SINGLE_TILE_PREFIX => {
            return (row_groups, 1, 0, 0);
        }
        AttentionPosition::DecodeBurst { .. } if arena.context_len <= SINGLE_TILE_PREFIX => {
            return (row_groups, 1, 0, 0);
        }
        _ => {}
    }

    let tiles = match position {
        AttentionPosition::PrefillBody => {
            debug_assert!(active.mode == 0 && active.len() > 1);
            return (row_groups, 1, 0, 0);
        }
        AttentionPosition::PendingReadout(grid) => {
            debug_assert!(active.mode == 2 && active.len() == 1);
            return grid;
        }
        AttentionPosition::KnownPrefix(prefix) if active.mode == 0 => {
            if !arena.tuned || active.len() != 1 || prefix < TUNED_PREFILL_SPLIT_START {
                1
            } else if prefix < TUNED_DEEP_SPLIT_START {
                SPLIT_TILES
            } else {
                LONG_SPLIT_TILES
            }
        }
        AttentionPosition::KnownPrefix(prefix) => {
            if arena.tuned && prefix >= TUNED_DEEP_SPLIT_START {
                LONG_SPLIT_TILES
            } else {
                SPLIT_TILES
            }
        }
        AttentionPosition::DecodeBurst { deep } => {
            if deep {
                LONG_SPLIT_TILES
            } else {
                SPLIT_TILES
            }
        }
    };
    #[cfg(feature = "lab")]
    match arena.variant {
        Some(VulkanVariant::PackedSplitPrefill) if active.mode == 0 && active.len() == 1 => {
            return (1, SPLIT_TILES, 0, 0);
        }
        Some(VulkanVariant::PackedAdaptiveAttention) if active.len() == 1 => {
            return (1, SPLIT_TILES, 128, 0);
        }
        Some(VulkanVariant::PackedLongAttention) if active.len() == 1 => {
            return (1, LONG_SPLIT_TILES, 0, LONG_SPLIT_START);
        }
        _ => {}
    }
    (row_groups, tiles, 0, 0)
}

pub(super) fn forward(
    rec: &Recorder<'_>,
    plan: &Plan,
    arena: &Arena,
    rope: u32,
    mode: u32,
    count: u32,
    history_skip: u32,
    readout: bool,
    position: AttentionPosition,
) {
    debug_assert!((1..=arena.chunk as u32).contains(&count));
    debug_assert!(mode <= 2 && (mode == 0 || (count == 1 && readout)));
    debug_assert!(history_skip <= count);
    debug_assert!(
        !matches!(position, AttentionPosition::PrefillBody)
            || (mode == 0
                && count == arena.chunk as u32
                && count > 1
                && history_skip == 0
                && !readout)
    );
    debug_assert_eq!(
        mode == 1,
        matches!(position, AttentionPosition::DecodeBurst { .. })
    );
    debug_assert_eq!(
        mode == 2,
        matches!(position, AttentionPosition::PendingReadout(_))
    );
    let all = Rows {
        mode,
        count,
        first: 0,
    };
    let last = Rows {
        first: count - 1,
        ..all
    };
    let embed = Shader::Embed;
    #[cfg(feature = "lab")]
    let embed = if arena.tied_block_major {
        Shader::EmbedBlockLab
    } else {
        embed
    };
    stage(
        rec,
        embed,
        all.args(&[word(plan.embedding), arena.hidden]),
        [EMBED_GROUPS, count, 1],
    );

    let mut gdn_index = 0;
    let mut attention_index = 0;
    for (i, layer) in plan.layers.iter().enumerate() {
        let final_layer = i == LAYERS - 1;
        let active = if final_layer { last } else { all };
        // Even with final-layer cropping, K/V use every input-normalized row.
        all.norm(rec, arena.hidden, arena.normed, layer.input_norm, false);
        match layer.mixer {
            Mixer::Gdn(gdn) => {
                debug_assert!(!final_layer);
                let input = all.prepare(rec, arena, arena.normed, HIDDEN);
                // All four tensors share the input. Keep QKV and the
                // auxiliary rows in their existing token-strided regions.
                all.dispatch_projection(
                    rec,
                    input,
                    arena.wide,
                    Some(arena.aux),
                    &[gdn.qkv, gdn.z, gdn.alpha, gdn.beta],
                );
                rec.compute_barrier();
                let args = all.args(&[
                    arena.wide,
                    arena.aux,
                    arena.conv[gdn_index],
                    word(gdn.conv),
                    word(gdn.a),
                    word(gdn.dt_bias),
                    arena.state[gdn_index],
                    arena.mixed,
                    word(gdn.norm),
                ]);
                gdn_recurrence(
                    rec,
                    args,
                    #[cfg(feature = "lab")]
                    arena.triangular,
                    count,
                );
                stage(rec, Shader::GdnGate, args, [G_HEADS as u32, count, 1]);
                all.project(rec, arena, arena.mixed, arena.mixer, &[gdn.out]);
                gdn_index += 1;
            }
            Mixer::Attention(attn) => {
                let [k, v] = arena.kv[attention_index];
                let addresses = arena.kv_addresses[attention_index];
                let input = all.prepare(rec, arena, arena.normed, HIDDEN);
                let project_query = !final_layer || readout;
                let kv_projection = if count == 1 && project_query {
                    // A single row can share the projection without changing
                    // the token stride seen by either preparation shader.
                    all.dispatch_projection(
                        rec,
                        input,
                        arena.wide,
                        None,
                        &[attn.q, attn.k, attn.v],
                    );
                    arena.wide + Q_PROJECTION_WIDTH as u32
                } else {
                    // With disjoint destinations, K/V can consume every token
                    // while Q is cropped to the last token in the final layer.
                    all.dispatch_projection(rec, input, arena.aux, None, &[attn.k, attn.v]);
                    if project_query {
                        active.dispatch_projection(rec, input, arena.wide, None, &[attn.q]);
                    }
                    arena.aux
                };
                let cache_args_kv = cache_store_args(
                    arena,
                    attention_index,
                    kv_projection,
                    word(attn.k_norm),
                    rope,
                    mode,
                    count,
                );
                attention_index += 1;
                rec.compute_barrier();
                rec.dispatch(Shader::AttnKv, cache_args_kv, [KV_HEADS as u32, count, 1]);
                if project_query {
                    rec.dispatch(
                        Shader::AttnQuery,
                        active.args(&[arena.wide, 0, 0, word(attn.q_norm), rope]),
                        [Q_HEADS as u32, active.len(), 1],
                    );
                }
                rec.compute_barrier();
                if !project_query {
                    break;
                }
                let (row_groups, tiles, rows_per_split, wide_split_start) =
                    attention_grid(active, arena, position);
                let args = cache_args(
                    active.args(&[
                        arena.wide,
                        k,
                        v,
                        rows_per_split,
                        wide_split_start,
                        arena.mixed,
                        arena.partials,
                        tiles,
                    ]),
                    addresses,
                );
                stage(
                    rec,
                    Shader::Attention,
                    args,
                    [KV_HEADS as u32, row_groups, tiles],
                );
                if tiles > 1 {
                    stage(rec, Shader::AttentionMerge, args, [Q_HEADS as u32, 1, 1]);
                }
                active.project(rec, arena, arena.mixed, arena.mixer, &[attn.out]);
            }
        }
        #[cfg(feature = "lab")]
        let fuse_norm = arena.variant == Some(VulkanVariant::PackedResidualNorm);
        #[cfg(not(feature = "lab"))]
        let fuse_norm = false;
        #[cfg(feature = "lab")]
        if fuse_norm {
            active.residual_norm(
                rec,
                arena.hidden,
                arena.mixer,
                arena.normed,
                layer.post_norm,
            );
        }
        if !fuse_norm {
            active.element(rec, 0, arena.hidden, arena.mixer, HIDDEN);
            active.norm(rec, arena.hidden, arena.normed, layer.post_norm, false);
        }
        active.project(
            rec,
            arena,
            arena.normed,
            arena.wide,
            &[layer.gate, layer.up],
        );
        #[cfg(feature = "lab")]
        let gated_pack = arena
            .packed
            .filter(|_| arena.variant == Some(VulkanVariant::PackedGatedPack));
        #[cfg(not(feature = "lab"))]
        let gated_pack: Option<u32> = None;
        #[cfg(feature = "lab")]
        if let Some(packed) = gated_pack {
            stage(
                rec,
                Shader::GatedActivationPackLab,
                active.args(&[arena.wide, FFN as u32, packed]),
                [(FFN / 32) as u32, active.len(), 1],
            );
            active.dispatch_projection(
                rec,
                ProjectInput {
                    float: arena.aux,
                    packed: Some(packed),
                    skip_narrow: false,
                },
                arena.mixer,
                None,
                &[layer.down],
            );
            rec.compute_barrier();
        }
        if gated_pack.is_none() {
            active.element(rec, 1, arena.aux, arena.wide, FFN);
            active.project(rec, arena, arena.aux, arena.mixer, &[layer.down]);
        }
        active.element(rec, 0, arena.hidden, arena.mixer, HIDDEN);
        #[cfg(feature = "lab")]
        if readout {
            let state = matches!(layer.mixer, Mixer::Gdn(_)).then(|| arena.state[gdn_index - 1]);
            rec.layer_trace(i, arena.hidden + (count - 1) * HIDDEN as u32, state);
        }
    }
    debug_assert_eq!(gdn_index, GDN_LAYERS);
    debug_assert_eq!(attention_index, ATTENTION_LAYERS);
    if readout {
        last.norm(rec, arena.hidden, arena.final_norm, plan.final_norm, true);
    }
    // One invocation retires the forward and records any newly appended IDs.
    // Both writes become visible through the same compute dependency.
    let history = arena.history.map(|layout| [layout.ring, layout.counts]);
    stage(
        rec,
        Shader::Control,
        advance_args(mode, count, history_skip, history),
        [1; 3],
    );
}

pub(super) fn advance_args(
    mode: u32,
    count: u32,
    history_skip: u32,
    history: Option<[u32; 2]>,
) -> [u32; 26] {
    let rows = Rows {
        mode,
        count,
        first: 0,
    };
    if mode == 0
        && history_skip < count
        && let Some([ring, counts]) = history
    {
        rows.args(&[1, ring, counts, history_skip])
    } else {
        rows.args(&[])
    }
}

pub(super) fn gdn_recurrence(
    rec: &Recorder<'_>,
    args: [u32; 26],
    #[cfg(feature = "lab")] triangular: Option<u32>,
    count: u32,
) {
    #[cfg(feature = "lab")]
    if let Some(scratch) = triangular.filter(|_| count > 1) {
        let mut args = args;
        args[12] = scratch;
        stage(rec, Shader::GdnPrepareLogLab, args, [G_HEADS as u32, 1, 1]);
        gdn_tri_solve(rec, args);
        return;
    }
    let _ = count;
    stage(rec, Shader::GdnPrepare, args, [G_HEADS as u32, 1, 1]);
    stage(
        rec,
        Shader::GdnRecur,
        args,
        [(G_HEADS * G_DIM / 8) as u32, 1, 1],
    );
}

#[cfg(feature = "lab")]
pub(super) fn gdn_tri_solve(rec: &Recorder<'_>, args: [u32; 26]) {
    stage(
        rec,
        Shader::GdnTriCoeffLab,
        args,
        [args[1], G_HEADS as u32, 1],
    );
    stage(
        rec,
        Shader::GdnTriSolveLab,
        args,
        [(G_DIM / 8) as u32, G_HEADS as u32, 1],
    );
}

fn command(tail: &[u32]) -> [u32; 26] {
    Rows {
        mode: 0,
        count: 0,
        first: 0,
    }
    .args(tail)
}

fn head(rec: &Recorder<'_>, arena: &Arena, args: [u32; 26], groups: u32) {
    if let Some(offset) = arena.packed {
        let mut args = args;
        let guard = if args[3] == 1 { 1 } else { 2 };
        Rows {
            mode: 0,
            count: 1,
            first: 0,
        }
        .pack(rec, arena.final_norm, HIDDEN, offset, guard);
        args[20] = offset;
        let shader = Shader::HeadPackedDot;
        #[cfg(feature = "lab")]
        let shader = match arena.variant {
            Some(VulkanVariant::PackedHeadBlockShuffle) => Shader::HeadPackedBlockShuffleLab,
            Some(VulkanVariant::PackedHeadShuffle) => Shader::HeadPackedShuffleLab,
            _ if arena.tied_block_major => Shader::HeadPackedBlockLab,
            _ => shader,
        };
        stage(rec, shader, args, [HEAD_GROUPS as u32, 1, 1]);
        return;
    }
    let shader = Shader::Head;
    #[cfg(feature = "lab")]
    let shader = if arena.tied_block_major {
        Shader::HeadF32BlockLab
    } else {
        shader
    };
    stage(rec, shader, args, [groups, 1, 1]);
}

pub(super) fn raw_head_args(weight: u32, norm: u32, logits: u32) -> [u32; 26] {
    command(&[1, weight, norm, logits])
}

/// Encodes the ranked head for a native sampling plan; offsets are in words.
pub(super) fn ranked_head_args(
    weight: u32,
    norm: u32,
    dst: u32,
    counts: u32,
    sampling: SamplingPlan,
) -> [u32; 26] {
    let top = native_width(sampling) as u32;
    debug_assert_ne!(top, 0);
    let penalties = sampling.settings.penalties;
    let mode = match sampling.history {
        HistoryMode::None => 0,
        HistoryMode::Presence if penalties.repeat == 1.0 => 1,
        HistoryMode::Presence | HistoryMode::Counts => 2,
    };
    command(&[
        0,
        weight,
        norm,
        dst,
        counts,
        top,
        mode,
        penalties.presence.to_bits(),
        penalties.frequency.to_bits(),
        penalties.repeat.to_bits(),
    ])
}

pub(super) fn head_merge_args(src: u32, dst: u32, lists: u32, top: u32) -> [u32; 26] {
    command(&[src, dst, lists, top])
}

fn sample_args(
    [src, lists]: [u32; 2],
    ring: u32,
    counts: u32,
    sampling: SamplingPlan,
) -> [u32; 26] {
    let top = native_width(sampling) as u32;
    debug_assert!(top != 0 && lists != 0 && lists <= sample_list_limit(top));
    command(&[
        src,
        ring,
        counts,
        top,
        u32::from(sampling.history != HistoryMode::None),
        sampling.settings.temperature.to_bits(),
        sampling.settings.top_p.to_bits(),
        sampling.settings.min_p.to_bits(),
        lists,
    ])
}

pub(super) fn raw_head(rec: &Recorder<'_>, plan: &Plan, arena: &Arena) {
    head(
        rec,
        arena,
        raw_head_args(word(plan.embedding), arena.final_norm, arena.logits),
        (VOCAB_SIZE / 8) as u32,
    );
}

/// Returns the offset and number of lists for the sampler, which finishes
/// argmax and sufficiently wide bounded merges without another dispatch.
pub(super) fn merge_candidates(
    rec: &Recorder<'_>,
    [mut src, mut dst]: [u32; 2],
    mut lists: u32,
    sampling: SamplingPlan,
) -> [u32; 2] {
    let top = native_width(sampling) as u32;
    debug_assert!(lists != 0 && top != 0);
    let limit = sample_list_limit(top);
    let fan_in = head_merge_fan_in(top as usize) as u32;
    while lists > limit {
        let next = lists.div_ceil(fan_in);
        stage(
            rec,
            Shader::HeadMerge,
            head_merge_args(src, dst, lists, top),
            [next, 1, 1],
        );
        std::mem::swap(&mut src, &mut dst);
        lists = next;
    }
    [src, lists]
}

pub(super) fn dispatch_sample(
    rec: &Recorder<'_>,
    candidates: [u32; 2],
    ring: u32,
    counts: u32,
    sampling: SamplingPlan,
) {
    stage(
        rec,
        Shader::Sample,
        sample_args(candidates, ring, counts, sampling),
        [1; 3],
    );
}

pub(super) fn rank_logits(
    rec: &Recorder<'_>,
    logits: u64,
    dst: u32,
    counts: u32,
    sampling: SamplingPlan,
    lists: u32,
) {
    debug_assert_ne!(logits, 0);
    let args = ranked_head_args(logits as u32, (logits >> 32) as u32, dst, counts, sampling);
    stage(rec, Shader::RankLogits, args, [lists, 1, 1]);
}

pub(super) fn sample(rec: &Recorder<'_>, plan: &Plan, arena: &Arena, logits: Option<u64>) {
    let native = arena.native.as_ref().expect("native sampling arena");
    let (ring, counts) = arena
        .history
        .map_or((0, 0), |history| (history.ring, history.counts));
    if let Some(logits) = logits {
        rank_logits(
            rec,
            logits,
            native.candidates[0],
            counts,
            native.plan,
            HEAD_GROUPS as u32,
        );
    } else {
        head(
            rec,
            arena,
            ranked_head_args(
                word(plan.embedding),
                arena.final_norm,
                native.candidates[0],
                counts,
                native.plan,
            ),
            HEAD_GROUPS as u32,
        );
    }
    let candidates = merge_candidates(rec, native.candidates, HEAD_GROUPS as u32, native.plan);
    dispatch_sample(rec, candidates, ring, counts, native.plan);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{RepetitionPenalties, Sampler, SamplingOptions};
    use std::num::NonZeroUsize;

    #[test]
    fn projection_crops_last_row_without_moving_token_stride() {
        let tensors = [
            Tensor::new(4, HIDDEN as u16, (KV_HEADS * HEAD) as u32, Kind::Q4),
            Tensor::new(4096, HIDDEN as u16, (KV_HEADS * HEAD) as u32, Kind::Q6),
        ];
        let all = Rows {
            mode: 0,
            count: 17,
            first: 0,
        };
        let (shader, args, groups) = all.projection(31, 63, None, &tensors);
        assert!(matches!(shader, Shader::ProjectBatch));
        assert_eq!(groups, [32, 3, 1]);
        assert_eq!(
            &args[..13],
            &[0, 17, 0, 31, 1024, 1024, 63, 1, 512, 36, 1024, 512, 53]
        );
        assert_eq!(args[19], 1024);

        let last = Rows {
            first: all.count - 1,
            ..all
        };
        let (shader, cropped, groups) = last.projection(31, 63, None, &tensors);
        assert!(matches!(shader, Shader::Project));
        assert_eq!(groups, [1024, 1, 1]);
        assert_eq!(cropped[2], 16);
        assert_eq!(&cropped[3..], &args[3..]);
    }

    #[test]
    fn tuned_plan_uses_float_for_only_singleton_1024_projections() {
        let arena = Arena::layout(
            CHUNK,
            SamplingPlan::new(Sampler::default()).unwrap(),
            false,
            Some(PackedProfile { tuned: true }),
            #[cfg(feature = "lab")]
            None,
        )
        .unwrap();
        let batch = Rows {
            mode: 0,
            count: CHUNK as u32,
            first: 0,
        };
        let crop = Rows {
            first: batch.count - 1,
            ..batch
        };
        let narrow = batch.project_input(&arena, 0, HIDDEN);
        assert!(narrow.packed_for(batch).is_some());
        assert!(narrow.packed_for(crop).is_none());
        for mode in 0..=2 {
            let singleton = Rows {
                mode,
                count: 1,
                first: 0,
            };
            for width in [HIDDEN, LINEAR, FFN] {
                let input = singleton.project_input(&arena, 0, width);
                assert_eq!(input.packed_for(singleton).is_some(), width != HIDDEN);
            }
        }
    }

    #[test]
    fn tuned_prefill_splits_only_singleton_and_cropped_queries() {
        let layout = |context, tuned| {
            Arena::layout(
                context,
                SamplingPlan::new(Sampler::default()).unwrap(),
                false,
                Some(PackedProfile { tuned }),
                #[cfg(feature = "lab")]
                None,
            )
            .unwrap()
        };
        let cutoff = TUNED_DEEP_SPLIT_START;
        let arena = layout(cutoff, true);
        let short = layout(cutoff - 1, true);
        let original = layout(cutoff, false);
        assert_eq!(
            arena.final_norm - arena.partials,
            (LONG_SPLIT_TILES as usize * Q_HEADS * (HEAD + 2)) as u32
        );
        for arena in [&short, &original] {
            assert_eq!(arena.final_norm - arena.partials, PARTIAL_WORDS as u32);
        }

        let batch = Rows {
            mode: 0,
            count: CHUNK as u32,
            first: 0,
        };
        let crop = Rows {
            first: batch.count - 1,
            ..batch
        };
        let singleton = Rows { count: 1, ..batch };
        for (prefix, expected) in [
            (TUNED_PREFILL_SPLIT_START - 1, 1),
            (TUNED_PREFILL_SPLIT_START, SPLIT_TILES),
            (cutoff - 1, SPLIT_TILES),
            (cutoff, LONG_SPLIT_TILES),
        ] {
            let position = AttentionPosition::KnownPrefix(prefix);
            assert_eq!(attention_grid(crop, &arena, position), (1, expected, 0, 0));
            assert_eq!(
                attention_grid(singleton, &arena, position),
                (1, expected, 0, 0)
            );
            assert_eq!(attention_grid(crop, &original, position), (1, 1, 0, 0));
            assert_eq!(
                attention_grid(batch, &arena, position),
                (batch.count.div_ceil(PREFILL_QUERY_TILE), 1, 0, 0)
            );
        }
        let logits = Rows {
            mode: 2,
            ..singleton
        };
        for (prefix, expected) in [(cutoff - 1, SPLIT_TILES), (cutoff, LONG_SPLIT_TILES)] {
            assert_eq!(
                attention_grid(logits, &arena, AttentionPosition::KnownPrefix(prefix)),
                (1, expected, 0, 0)
            );
        }
    }

    #[test]
    fn cached_forward_grids_match_known_prefixes_across_policy_boundaries() {
        let short = SINGLE_TILE_PREFIX;
        let deep = TUNED_DEEP_SPLIT_START;
        let mut arena = Arena::new(deep + 1).unwrap();
        let batch = Rows {
            mode: 0,
            count: arena.chunk as u32,
            first: 0,
        };
        let check_body = |arena: &Arena| {
            let grid = attention_grid(batch, arena, AttentionPosition::PrefillBody);
            for prefix in [short, short + 1, TUNED_PREFILL_SPLIT_START, deep, deep + 1] {
                assert_eq!(
                    grid,
                    attention_grid(batch, arena, AttentionPosition::KnownPrefix(prefix))
                );
            }
        };
        for tuned in [false, true] {
            arena.tuned = tuned;
            check_body(&arena);
            for (prefix, tiles) in [
                (short - 1, 1),
                (short, 1),
                (short + 1, SPLIT_TILES),
                (deep - 1, SPLIT_TILES),
                (deep, if tuned { LONG_SPLIT_TILES } else { SPLIT_TILES }),
                (deep + 1, if tuned { LONG_SPLIT_TILES } else { SPLIT_TILES }),
            ] {
                assert_eq!(
                    singleton_attention_grid(&arena, prefix, 2),
                    (1, tiles, 0, 0)
                );
            }
            let split = TUNED_PREFILL_SPLIT_START;
            for (prefix, tiles) in [
                (short, 1),
                (short + 1, 1),
                (split - 1, 1),
                (split, if tuned { SPLIT_TILES } else { 1 }),
                (deep - 1, if tuned { SPLIT_TILES } else { 1 }),
                (deep, if tuned { LONG_SPLIT_TILES } else { 1 }),
            ] {
                assert_eq!(
                    singleton_attention_grid(&arena, prefix, 0),
                    (1, tiles, 0, 0)
                );
            }
        }
        #[cfg(feature = "lab")]
        for (variant, grid) in [
            (VulkanVariant::PackedSplitPrefill, (1, SPLIT_TILES, 0, 0)),
            (
                VulkanVariant::PackedAdaptiveAttention,
                (1, SPLIT_TILES, 128, 0),
            ),
            (
                VulkanVariant::PackedLongAttention,
                (1, LONG_SPLIT_TILES, 0, LONG_SPLIT_START),
            ),
        ] {
            arena.variant = Some(variant);
            check_body(&arena);
            for mode in [0, 2] {
                assert_eq!(singleton_attention_grid(&arena, short, mode), (1, 1, 0, 0));
                assert_eq!(singleton_attention_grid(&arena, short + 1, mode), grid);
                let deep_grid = if variant == VulkanVariant::PackedSplitPrefill && mode == 2 {
                    (1, LONG_SPLIT_TILES, 0, 0)
                } else {
                    grid
                };
                assert_eq!(singleton_attention_grid(&arena, deep, mode), deep_grid);
            }
        }
    }

    #[test]
    fn short_known_attention_and_small_burst_capacity_omit_splits() {
        let arena = Arena::new(TUNED_DEEP_SPLIT_START + 1).unwrap();
        let singleton = Rows {
            mode: 2,
            count: 1,
            first: 0,
        };
        for (prefix, tiles) in [(128, 1), (129, SPLIT_TILES)] {
            assert_eq!(
                attention_grid(singleton, &arena, AttentionPosition::KnownPrefix(prefix)),
                (1, tiles, 0, 0)
            );
        }
        let prefill = Rows {
            mode: 0,
            count: 5,
            ..singleton
        };
        assert_eq!(
            attention_grid(prefill, &arena, AttentionPosition::KnownPrefix(128)),
            (2, 1, 0, 0)
        );
        let burst = Rows {
            mode: 1,
            ..singleton
        };
        for (context, tiles, words) in [
            (SINGLE_TILE_PREFIX - 1, 1, 0),
            (SINGLE_TILE_PREFIX, 1, 0),
            (SINGLE_TILE_PREFIX + 1, SPLIT_TILES, PARTIAL_WORDS),
        ] {
            let arena = Arena::new(context).unwrap();
            assert_eq!(
                attention_grid(
                    burst,
                    &arena,
                    AttentionPosition::DecodeBurst { deep: false }
                ),
                (1, tiles, 0, 0)
            );
            assert_eq!(arena.final_norm - arena.partials, words as u32);
        }
        for (deep, tiles) in [(false, SPLIT_TILES), (true, LONG_SPLIT_TILES)] {
            assert_eq!(
                attention_grid(burst, &arena, AttentionPosition::DecodeBurst { deep }),
                (1, tiles, 0, 0)
            );
        }

        #[cfg(feature = "lab")]
        {
            let mut arena = arena;
            for (variant, rows, split) in [
                (
                    VulkanVariant::PackedSplitPrefill,
                    Rows {
                        mode: 0,
                        ..singleton
                    },
                    (1, SPLIT_TILES, 0, 0),
                ),
                (
                    VulkanVariant::PackedAdaptiveAttention,
                    singleton,
                    (1, SPLIT_TILES, 128, 0),
                ),
                (
                    VulkanVariant::PackedLongAttention,
                    singleton,
                    (1, LONG_SPLIT_TILES, 0, LONG_SPLIT_START),
                ),
            ] {
                arena.variant = Some(variant);
                assert_eq!(
                    attention_grid(rows, &arena, AttentionPosition::KnownPrefix(128)),
                    (1, 1, 0, 0)
                );
                assert_eq!(
                    attention_grid(rows, &arena, AttentionPosition::KnownPrefix(129)),
                    split
                );
            }
        }
    }

    #[cfg(feature = "lab")]
    #[test]
    fn comparison_scratch_is_disjoint_from_the_largest_live_buffers() {
        let tri = Arena::layout(
            MAX_CONTEXT,
            SamplingPlan::new(Sampler::Greedy).unwrap(),
            false,
            None,
            Some(VulkanVariant::Gdn64),
        )
        .unwrap();
        assert_eq!(tri.chunk, MAX_CHUNK);
        assert!(tri.aux >= tri.wide + (MAX_CHUNK * 2 * FFN) as u32);
        assert!(tri.mixed >= tri.aux + (MAX_CHUNK * FFN) as u32);
        let scratch = tri.triangular.unwrap();
        assert_eq!(scratch, tri.final_norm + HIDDEN as u32);
        assert_eq!(tri.size, 4 * (u64::from(scratch) + GDN_TRI_WORDS as u64));

        let packed = Arena::layout(
            MAX_CONTEXT,
            SamplingPlan::new(Sampler::default()).unwrap(),
            true,
            Some(PackedProfile::default()),
            None,
        )
        .unwrap();
        let scratch = packed.packed.unwrap();
        assert_eq!(scratch, packed.final_norm + HIDDEN as u32);
        let last_group = CHUNK * (FFN / 32) - 1;
        let last_word = u64::from(scratch) + ((last_group + 1) * PACKED_GROUP_WORDS - 1) as u64;
        assert_eq!(4 * (last_word + 1), packed.size);
    }

    #[test]
    fn arena_regions_cover_max_context_without_overlap() {
        let arena = Arena::new(MAX_CONTEXT).unwrap();
        let mut end = 0u64;
        let mut region = |start: u32, words: usize| {
            assert_eq!(u64::from(start), end);
            end += words as u64;
            end
        };
        for state in arena.state {
            region(state, STATE_WORDS);
        }
        for conv in arena.conv {
            region(conv, CONV_WORDS);
        }
        assert_eq!(
            arena.causal_end,
            4 * (GDN_LAYERS * (STATE_WORDS + CONV_WORDS)) as u64
        );
        let history = arena.history.unwrap();
        assert_eq!(u64::from(history.counts) * 4, arena.causal_end);
        region(history.counts, HISTORY_COUNT_WORDS);
        assert_eq!(
            arena.state_and_history_bytes(),
            4 * region(history.ring, RING_WORDS)
        );
        assert_eq!(
            arena.initial_history_range(),
            Some(arena.causal_end..arena.state_and_history_bytes())
        );
        for [k, v] in arena.kv {
            region(k, MAX_CONTEXT * KV_WORDS_PER_POS);
            region(v, MAX_CONTEXT * KV_WORDS_PER_POS);
        }
        region(arena.hidden, CHUNK * HIDDEN);
        region(arena.normed, CHUNK * HIDDEN);
        region(arena.mixer, CHUNK * HIDDEN);
        let wide_end = region(arena.wide, VOCAB_SIZE);
        assert_eq!(arena.wide, arena.logits);
        let [first, second] = arena.native.as_ref().unwrap().candidates;
        let [first_words, second_words] = candidate_bank_words(crate::sampling::TOP);
        assert_eq!(first, arena.wide);
        assert_eq!(u64::from(second), u64::from(first) + first_words as u64);
        assert!(u64::from(second) + second_words as u64 <= wide_end);
        region(arena.aux, CHUNK * FFN);
        region(arena.mixed, CHUNK * LINEAR);
        region(arena.partials, PARTIAL_WORDS);
        assert_eq!(arena.size, 4 * region(arena.final_norm, HIDDEN));
        assert!(arena.size > 3 * (1 << 30));
        assert!(arena.size < (1u64 << 32) * 4);
    }

    #[test]
    fn short_greedy_layout_keeps_kv_and_full_logits_without_history() {
        let context = 3;
        let greedy = Arena::layout(
            context,
            SamplingPlan::new(Sampler::Greedy).unwrap(),
            false,
            None,
            #[cfg(feature = "lab")]
            None,
        )
        .unwrap();
        let sampled = Arena::new(context).unwrap();
        assert_eq!(greedy.chunk, context);
        assert_eq!(greedy.state_and_history_bytes(), greedy.causal_end);
        assert_eq!(greedy.initial_history_range(), None);
        assert_eq!(
            greedy.size + 4 * (HISTORY_COUNT_WORDS + RING_WORDS) as u64,
            sampled.size
        );
        assert_eq!(u64::from(greedy.kv[0][0]) * 4, greedy.causal_end);
        let end_kv = greedy.kv.last().unwrap()[1] + (context * KV_WORDS_PER_POS) as u32;
        assert_eq!(greedy.hidden, end_kv);
        assert_eq!(greedy.normed, greedy.hidden + (context * HIDDEN) as u32);
        assert_eq!(greedy.mixer, greedy.normed + (context * HIDDEN) as u32);
        assert_eq!(greedy.aux, greedy.logits + VOCAB_SIZE as u32);
        assert_eq!(greedy.mixed, greedy.aux + (context * FFN) as u32);
        assert_eq!(greedy.partials, greedy.mixed + (context * LINEAR) as u32);
        assert_eq!(greedy.final_norm, greedy.partials);
    }

    #[test]
    fn sampling_width_and_history_have_independent_layouts() {
        let default = SamplingOptions::default();
        let neutral = RepetitionPenalties::default();
        let penalized_argmax = Sampler::Sample(SamplingOptions {
            temperature: 0.0,
            ..default
        });
        let neutral_bounded = Sampler::Sample(SamplingOptions {
            top_k: NonZeroUsize::new(2),
            penalties: neutral,
            ..default
        });
        let wide = |k| {
            Sampler::Sample(SamplingOptions {
                top_k: k,
                ..default
            })
        };
        for (sampler, width, banks, history) in [
            (Sampler::Greedy, 1, [3_880, 16], false),
            (penalized_argmax, 1, [3_880, 16], true),
            (neutral_bounded, 2, [7_760, 972], false),
            (Sampler::default(), 20, [77_600, 9_720], true),
            (wide(NonZeroUsize::new(21)), 0, [0, 0], false),
            (wide(NonZeroUsize::new(VOCAB_SIZE)), 0, [0, 0], false),
            (wide(None), 0, [0, 0], false),
        ] {
            let sampling = SamplingPlan::new(sampler).unwrap();
            let arena = Arena::layout(
                1,
                sampling,
                false,
                None,
                #[cfg(feature = "lab")]
                None,
            )
            .unwrap();
            assert_eq!(native_width(sampling), width);
            assert_eq!(candidate_bank_words(width), banks);
            assert_eq!(arena.native_sampling(), width != 0);
            assert_eq!(arena.history.is_some(), history);
            assert_eq!(arena.wide, arena.logits);
            assert_eq!(arena.aux, arena.logits + VOCAB_SIZE as u32);
            let history_bytes = if history {
                4 * (HISTORY_COUNT_WORDS + RING_WORDS) as u64
            } else {
                0
            };
            assert_eq!(
                arena.state_and_history_bytes() - arena.causal_end,
                history_bytes
            );
            if let Some(native) = arena.native {
                let [first, second] = native.candidates;
                assert_eq!(native.plan, sampling);
                assert_eq!(first, arena.logits);
                assert_eq!(second, first + banks[0] as u32);
                assert!(second + banks[1] as u32 <= arena.aux);
                assert!(arena.aux < arena.final_norm);
            }
        }
    }

    #[test]
    fn sampling_command_words_match_shader_abi() {
        let assert_words = |args: [u32; 26], expected: &[u32]| {
            assert_eq!(&args[..3], &[0; 3]);
            assert_eq!(&args[3..3 + expected.len()], expected);
            assert!(args[3 + expected.len()..].iter().all(|&word| word == 0));
        };
        assert_words(raw_head_args(3, 5, 7), &[1, 3, 5, 7]);
        assert_words(head_merge_args(7, 11, 9, 2), &[7, 11, 9, 2]);

        let greedy = SamplingPlan::new(Sampler::Greedy).unwrap();
        assert_words(
            ranked_head_args(3, 5, 7, 13, greedy),
            &[0, 3, 5, 7, 13, 1, 0, 0, 0, 1f32.to_bits()],
        );
        assert_words(
            sample_args([7, 4], 11, 13, greedy),
            &[7, 11, 13, 1, 0, 0, 1f32.to_bits(), 0, 4],
        );

        let default = SamplingPlan::new(Sampler::default()).unwrap();
        assert_words(
            ranked_head_args(3, 5, 7, 13, default),
            &[0, 3, 5, 7, 13, 20, 1, 1.5f32.to_bits(), 0, 1f32.to_bits()],
        );
        assert_words(
            sample_args([7, 4], 11, 13, default),
            &[
                7,
                11,
                13,
                20,
                1,
                0.3f32.to_bits(),
                0.95f32.to_bits(),
                0.05f32.to_bits(),
                4,
            ],
        );

        for frequency in [0.0f32, 1.25] {
            let argmax = SamplingPlan::new(Sampler::Sample(SamplingOptions {
                temperature: 0.0,
                penalties: RepetitionPenalties {
                    presence: 0.75,
                    frequency,
                    repeat: 2.5,
                },
                ..SamplingOptions::default()
            }))
            .unwrap();
            assert_words(
                ranked_head_args(3, 5, 7, 13, argmax),
                &[
                    0,
                    3,
                    5,
                    7,
                    13,
                    1,
                    2,
                    0.75f32.to_bits(),
                    frequency.to_bits(),
                    2.5f32.to_bits(),
                ],
            );
            assert_words(
                sample_args([7, 4], 11, 13, argmax),
                &[7, 11, 13, 1, 1, 0, 0.95f32.to_bits(), 0.05f32.to_bits(), 4],
            );
        }
    }

    #[test]
    fn rejects_invalid_capacity_and_word_offset_overflow() {
        assert!(matches!(Arena::new(0), Err(Error::InvalidContext(0))));
        assert!(matches!(
            Arena::new(MAX_CONTEXT + 1),
            Err(Error::InvalidContext(_))
        ));
        let mut layout = Layout(u32::MAX - 1);
        assert!(layout.take(2).is_err());
        assert_eq!(layout.take(1).unwrap(), u32::MAX - 1);
        assert!(layout.take(1).is_err());
        assert!(Arena::new(1).is_ok());
    }
}
