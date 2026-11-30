use std::cmp::Ordering;
use std::mem::MaybeUninit;

use crate::model::{filled, reserved};
use crate::session::{HistoryMode, SamplingPlan, SamplingRoute};
use crate::{Error, RepetitionPenalties, SamplingOptions, VOCAB_SIZE};

pub(crate) const TOP: usize = 20;
pub(crate) const WINDOW: usize = 64;

#[cfg(target_arch = "x86_64")]
const AVX2_LOGIT_GROUP: usize = 128;

pub(crate) fn validate_logits(logits: &[f32]) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if logits.len() >= AVX2_LOGIT_GROUP && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available on the calling thread.
        return unsafe { validate_logits_avx2(logits) };
    }
    validate_logit_groups::<16>(logits)
}

#[inline(always)]
fn validate_logit_groups<const GROUP: usize>(logits: &[f32]) -> Result<(), Error> {
    // Do not short-circuit inside a group: LLVM can vectorize independent tests.
    let (groups, tail) = logits.as_chunks::<GROUP>();
    for group in groups {
        if !group
            .iter()
            .fold(true, |finite, score| finite & score.is_finite())
        {
            return Err(Error::NonFiniteLogits);
        }
    }
    if tail.iter().any(|score| !score.is_finite()) {
        return Err(Error::NonFiniteLogits);
    }
    Ok(())
}

pub(crate) fn copy_validated_logits(out: &mut [f32], logits: &[f32]) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if logits.len() >= AVX2_LOGIT_GROUP && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available on the calling thread.
        return unsafe { copy_validated_logits_avx2(out, logits) };
    }
    copy_validated_logit_groups::<32>(out, logits)
}

#[inline(always)]
fn copy_validated_logit_groups<const GROUP: usize>(
    out: &mut [f32],
    logits: &[f32],
) -> Result<(), Error> {
    assert_eq!(out.len(), logits.len());
    let (src, tail) = logits.as_chunks::<GROUP>();
    let (dst, out_tail) = out.as_chunks_mut::<GROUP>();
    // Fuse the two passes. The bitwise reduction lets the compiler vectorize
    // checks alongside the stores; the incomplete output is invalid on error.
    for (src, dst) in src.iter().zip(dst) {
        let mut finite = true;
        for (&score, slot) in src.iter().zip(dst) {
            *slot = score;
            finite &= score.is_finite();
        }
        if !finite {
            return Err(Error::NonFiniteLogits);
        }
    }
    validate_logit_groups::<16>(tail)?;
    out_tail.copy_from_slice(tail);
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn validate_logits_avx2(logits: &[f32]) -> Result<(), Error> {
    validate_logit_groups::<AVX2_LOGIT_GROUP>(logits)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn copy_validated_logits_avx2(out: &mut [f32], logits: &[f32]) -> Result<(), Error> {
    copy_validated_logit_groups::<AVX2_LOGIT_GROUP>(out, logits)
}

const PRESENCE_WORD_BITS: usize = u64::BITS as usize;

#[derive(Clone, Copy)]
pub(crate) struct HistoryWindow {
    ring: [u32; WINDOW],
    cursor: usize,
    len: usize,
}

impl HistoryWindow {
    fn new() -> Self {
        Self {
            ring: [0; WINDOW],
            cursor: 0,
            len: 0,
        }
    }

    fn live(&self) -> &[u32] {
        &self.ring[..self.len]
    }

    pub(crate) fn push(&mut self, id: u32) -> Option<u32> {
        let old = std::mem::replace(&mut self.ring[self.cursor], id);
        let evicted = (self.len == WINDOW).then_some(old);
        self.len += usize::from(evicted.is_none());
        self.cursor = (self.cursor + 1) % WINDOW;
        evicted
    }

    pub(crate) fn extend(&mut self, ids: &[u32]) {
        if let Some(tail) = ids.last_chunk::<WINDOW>() {
            self.ring = *tail;
            self.cursor = 0;
            self.len = WINDOW;
        } else if ids.len() < 4 {
            // Short appends are cheaper than calling a bulk copy.
            for &id in ids {
                self.push(id);
            }
        } else {
            let end = self.cursor + ids.len();
            if end <= WINDOW {
                self.ring[self.cursor..end].copy_from_slice(ids);
            } else {
                let (first, second) = ids.split_at(WINDOW - self.cursor);
                self.ring[self.cursor..].copy_from_slice(first);
                self.ring[..second.len()].copy_from_slice(second);
            }
            self.cursor = end % WINDOW;
            self.len = (self.len + ids.len()).min(WINDOW);
        }
    }

    pub(crate) fn clear(&mut self) {
        self.cursor = 0;
        self.len = 0;
    }
}

enum HistoryIndex {
    Presence(Vec<u64>),
    Counts(Vec<u8>),
}

pub(crate) struct History {
    window: HistoryWindow,
    index: HistoryIndex,
    penalties: RepetitionPenalties,
}

fn presence_slot(id: u32) -> (usize, u64) {
    let id = id as usize;
    (id / PRESENCE_WORD_BITS, 1 << (id % PRESENCE_WORD_BITS))
}

impl History {
    pub(crate) fn new(plan: SamplingPlan) -> Result<Option<Self>, Error> {
        let index = match plan.history {
            HistoryMode::None => return Ok(None),
            HistoryMode::Presence => HistoryIndex::Presence(filled(
                "sampler presence",
                VOCAB_SIZE.div_ceil(PRESENCE_WORD_BITS),
                0,
            )?),
            HistoryMode::Counts => {
                HistoryIndex::Counts(filled("sampler frequency counts", VOCAB_SIZE, 0)?)
            }
        };
        Ok(Some(Self {
            window: HistoryWindow::new(),
            index,
            penalties: plan.settings.penalties,
        }))
    }

    pub(crate) fn push(&mut self, id: u32) {
        let evicted = self.window.push(id);
        match &mut self.index {
            HistoryIndex::Presence(present) => {
                // Consult the updated window: another occurrence keeps the bit set.
                if let Some(old) = evicted
                    && old != id
                    && !self.window.ring.contains(&old)
                {
                    let (word, bit) = presence_slot(old);
                    present[word] &= !bit;
                }
                let (word, bit) = presence_slot(id);
                present[word] |= bit;
            }
            HistoryIndex::Counts(counts) => {
                if let Some(old) = evicted {
                    counts[old as usize] -= 1;
                }
                counts[id as usize] += 1;
            }
        }
    }

    pub(crate) fn extend(&mut self, ids: &[u32]) {
        if let Some(tail) = ids.last_chunk::<WINDOW>() {
            self.clear();
            self.window.extend(tail);
            for &id in tail {
                self.mark(id);
            }
            return;
        }
        if self.window.len + ids.len() >= WINDOW + WINDOW / 2
            && let HistoryIndex::Presence(present) = &mut self.index
        {
            // Rebuild once when at least half the previous window will be evicted.
            Self::replace_presence_slots(&mut self.window, present, ids);
            return;
        }
        for &id in ids {
            self.push(id);
        }
    }

    fn replace_presence_slots(window: &mut HistoryWindow, present: &mut [u64], ids: &[u32]) {
        let cursor = window.cursor;
        let (first, second) = ids.split_at(ids.len().min(WINDOW - cursor));
        let (head, tail) = window.ring.split_at_mut(cursor);
        let head = &mut head[..second.len()];
        let tail = &mut tail[..first.len()];
        window.cursor = (cursor + ids.len()) % WINDOW;
        if window.len == WINDOW && tail == first && head == second {
            return;
        }

        // Only previously live slots can have contributed to the bitset.
        let live_tail = tail.len().min(window.len.saturating_sub(cursor));
        for &id in tail[..live_tail].iter().chain(head.iter()) {
            present[id as usize / PRESENCE_WORD_BITS] = 0;
        }
        tail.copy_from_slice(first);
        head.copy_from_slice(second);
        window.len = WINDOW;
        // Clearing whole words may also remove retained IDs sharing those words.
        for &id in &window.ring {
            let (word, bit) = presence_slot(id);
            present[word] |= bit;
        }
    }

    pub(crate) fn clear(&mut self) {
        match &mut self.index {
            HistoryIndex::Presence(present) => {
                for &id in self.window.live() {
                    present[id as usize / PRESENCE_WORD_BITS] = 0;
                }
            }
            HistoryIndex::Counts(counts) => {
                for &id in self.window.live() {
                    counts[id as usize] = 0;
                }
            }
        }
        self.window.clear();
    }

    pub(crate) fn capture(&self) -> HistoryWindow {
        self.window
    }

    pub(crate) fn restore(&mut self, source: &HistoryWindow) {
        self.clear();
        self.window = *source;
        for &id in source.live() {
            self.mark(id);
        }
    }

    fn mark(&mut self, id: u32) {
        match &mut self.index {
            HistoryIndex::Presence(present) => {
                let (word, bit) = presence_slot(id);
                present[word] |= bit;
            }
            HistoryIndex::Counts(counts) => counts[id as usize] += 1,
        }
    }

    #[inline]
    fn count(&self, id: u32) -> u8 {
        match &self.index {
            HistoryIndex::Presence(present) => {
                let (word, bit) = presence_slot(id);
                u8::from(present[word] & bit != 0)
            }
            HistoryIndex::Counts(counts) => counts[id as usize],
        }
    }

    #[cfg(test)]
    fn contains(&self, id: u32) -> bool {
        self.count(id) != 0
    }
}

#[inline]
fn penalize(mut score: f32, count: u8, penalties: RepetitionPenalties) -> f32 {
    if count == 0 {
        return score;
    }
    if penalties.repeat != 1.0 {
        if score > 0.0 {
            score /= penalties.repeat;
        } else if score < 0.0 {
            score *= penalties.repeat;
        }
    }
    if penalties.presence != 0.0 {
        score -= penalties.presence;
    }
    if penalties.frequency != 0.0 {
        let count = f32::from(count);
        let frequency = penalties.frequency * count;
        score = if frequency == f32::INFINITY && score > 0.0 {
            // The product overflowed, but subtracting it may still fit.
            // Preserve separate F32 rounding whenever the product is finite.
            (-penalties.frequency).mul_add(count, score)
        } else {
            score - frequency
        };
    }
    // Only negative overflow is possible with valid settings and raw logits.
    score.max(-f32::MAX)
}

const RANK_LANES: usize = 16;
const INGEST_GROUP: usize = 32;

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub(crate) struct Candidate {
    pub(crate) id: u32,
    pub(crate) score: f32,
}

impl Candidate {
    const EMPTY: Self = Self {
        id: u32::MAX,
        score: f32::NEG_INFINITY,
    };

    #[inline]
    fn beats(self, other: Self) -> bool {
        self.score > other.score || (self.score == other.score && self.id < other.id)
    }

    #[inline]
    fn rejects_group(self, first_id: u32, scores: &[f32; RANK_LANES]) -> bool {
        // A tie can only win if it has an earlier ID.
        let upper = if first_id >= self.id {
            self.score
        } else {
            self.score.next_down()
        };
        // The upper bound rejects +Inf and NaN; the lower bound rejects -Inf.
        scores.iter().fold(true, |reject, &score| {
            reject & (score >= -f32::MAX) & (score <= upper)
        })
    }

    fn compare(a: &Self, b: &Self) -> Ordering {
        // All ranked logits are finite. Partial ordering makes signed zeros tie.
        b.score
            .partial_cmp(&a.score)
            .unwrap()
            .then_with(|| a.id.cmp(&b.id))
    }
}

pub(crate) struct Ranked<const N: usize> {
    candidates: [Candidate; N],
    nonfinite: bool,
}

impl<const N: usize> Ranked<N> {
    pub(crate) const fn new() -> Self {
        const { assert!(N > 0) };
        Self {
            candidates: [Candidate::EMPTY; N],
            nonfinite: false,
        }
    }

    #[inline]
    pub(crate) fn insert(&mut self, mut item: Candidate, history: Option<&History>, limit: usize) {
        if !item.score.is_finite() {
            self.nonfinite = true;
            return;
        }
        let cutoff = self.candidates[limit - 1];
        // A subtractive penalty cannot make a losing score (or tie) win.
        if !item.beats(cutoff) {
            return;
        }
        if let Some(history) = history {
            item.score = penalize(item.score, history.count(item.id), history.penalties);
            if !item.beats(cutoff) {
                return;
            }
        }
        let mut i = limit - 1;
        while i != 0 && item.beats(self.candidates[i - 1]) {
            self.candidates[i] = self.candidates[i - 1];
            i -= 1;
        }
        self.candidates[i] = item;
    }

    pub(crate) fn merge(self, other: Self, limit: usize) -> Self {
        let candidates = if !other.candidates[0].beats(self.candidates[limit - 1]) {
            self.candidates
        } else if limit == 1 || other.candidates[limit - 1].beats(self.candidates[0]) {
            other.candidates
        } else {
            // Neither input can be exhausted before `limit` items are taken.
            let (mut left, mut right) = (0, 0);
            let mut merged = [Candidate::EMPTY; N];
            for dst in &mut merged[..limit] {
                let a = self.candidates[left];
                let b = other.candidates[right];
                *dst = if b.beats(a) {
                    right += 1;
                    b
                } else {
                    left += 1;
                    a
                };
            }
            merged
        };
        Self {
            candidates,
            nonfinite: self.nonfinite || other.nonfinite,
        }
    }

    fn checked(&self) -> Result<&[Candidate; N], Error> {
        if self.nonfinite {
            return Err(Error::NonFiniteLogits);
        }
        if self.candidates[0].id == u32::MAX {
            return Err(Error::BackendFailure("no vocabulary candidates".into()));
        }
        Ok(&self.candidates)
    }
}

impl Ranked<1> {
    pub(crate) fn greedy(&self) -> Result<u32, Error> {
        Ok(self.checked()?[0].id)
    }
}

impl Ranked<TOP> {
    pub(crate) fn sample(
        &self,
        settings: SamplingOptions,
        limit: usize,
        seed: u64,
        index: u64,
    ) -> Result<u32, Error> {
        let candidates = &self.checked()?[..limit];
        let candidates = if candidates[limit - 1].id == u32::MAX {
            &candidates[..candidates.partition_point(|c| c.id != u32::MAX)]
        } else {
            candidates
        };
        if candidates.len() == 1 || settings.temperature == 0.0 {
            return Ok(candidates[0].id);
        }
        let cdf = bounded_cdf(candidates, settings);
        if cdf.len == 1 {
            return Ok(candidates[0].id);
        }
        Ok(candidates[cdf.rank(uniform(seed, index))].id)
    }
}

struct BoundedCdf {
    sums: [f32; TOP],
    len: usize,
    last_positive: usize,
}

impl BoundedCdf {
    fn rank(&self, draw: f32) -> usize {
        let sums = &self.sums[..self.len];
        let target = draw * sums[self.len - 1];
        // At a rounded endpoint, a trailing zero weight cannot win.
        sums.iter()
            .position(|&sum| sum > target)
            .unwrap_or(self.last_positive)
    }
}

fn bounded_cdf(candidates: &[Candidate], settings: SamplingOptions) -> BoundedCdf {
    if settings.temperature == 1.0 {
        bounded_cdf_for::<true>(candidates, settings)
    } else {
        bounded_cdf_for::<false>(candidates, settings)
    }
}

#[inline]
fn bounded_cdf_for<const UNIT_TEMP: bool>(
    candidates: &[Candidate],
    settings: SamplingOptions,
) -> BoundedCdf {
    let peak = candidates[0].score;
    let min_p = settings.min_p;
    let temperature = settings.temperature;
    let mut cdf = BoundedCdf {
        sums: [0.0; TOP],
        len: 1,
        last_positive: 0,
    };
    cdf.sums[0] = 1.0;
    let untempered = |delta: f32| if delta == 0.0 { 1.0 } else { delta.exp() };
    let mut draw_total = 1.0;
    if settings.top_p == 1.0 {
        // Without a nucleus denominator, only the eligible prefix needs work.
        for (i, candidate) in candidates.iter().enumerate().skip(1) {
            let delta = candidate.score - peak;
            let mass = if UNIT_TEMP || min_p != 0.0 {
                untempered(delta)
            } else {
                0.0
            };
            if mass < min_p {
                break;
            }
            let weight = if UNIT_TEMP {
                mass
            } else {
                bounded_tempered_mass(delta, candidate.score, peak, temperature)
            };
            draw_total += weight;
            cdf.sums[i] = draw_total;
            cdf.len = i + 1;
            if weight > 0.0 {
                cdf.last_positive = i;
            }
        }
        return cdf;
    }

    let second_mass = untempered(candidates[1].score - peak);
    if second_mass < min_p {
        // No other candidate passes min-p, regardless of the nucleus budget.
        return cdf;
    }
    cdf.sums[1] = second_mass;
    let mut top_k_mass = 1.0 + second_mass;
    for (i, candidate) in candidates.iter().enumerate().skip(2) {
        let mass = untempered(candidate.score - peak);
        cdf.sums[i] = mass;
        top_k_mass += mass;
    }
    let budget = settings.top_p * top_k_mass;
    let mut cumulative = 1.0;
    for (i, candidate) in candidates.iter().enumerate().skip(1) {
        let mass = cdf.sums[i];
        if cumulative >= budget || mass < min_p {
            break;
        }
        cumulative += mass;
        let weight = if UNIT_TEMP {
            draw_total = cumulative;
            mass
        } else {
            let weight =
                bounded_tempered_mass(candidate.score - peak, candidate.score, peak, temperature);
            draw_total += weight;
            weight
        };
        // Reuse the mass slot. Both reductions keep their original F32 order.
        cdf.sums[i] = draw_total;
        cdf.len = i + 1;
        if weight > 0.0 {
            cdf.last_positive = i;
        }
    }
    cdf
}

#[inline]
fn bounded_tempered_mass(delta: f32, score: f32, peak: f32, temperature: f32) -> f32 {
    if delta == 0.0 {
        1.0
    } else if delta == f32::NEG_INFINITY {
        (score / temperature - peak / temperature).exp()
    } else {
        (delta / temperature).exp()
    }
}

// Keep the merge buffer cache-resident. Very large ranks still partition a
// single materialized row rather than retaining a large streaming buffer.
const BUFFERED_TOP_K: usize = 4096;

fn candidate_capacity(limit: usize) -> usize {
    if limit <= BUFFERED_TOP_K {
        2 * limit
    } else {
        VOCAB_SIZE
    }
}

enum WideScratch {
    // Vulkan can ask the host to rank a small list if a frequency product may overflow.
    #[cfg(feature = "vulkan")]
    Small,
    Ranked(Vec<Candidate>),
    IdOrder(Vec<f64>),
}

pub(crate) struct WideSampler {
    scratch: WideScratch,
    pub(crate) history: Option<HistoryWindow>,
    settings: SamplingOptions,
    limit: usize,
}

impl WideSampler {
    pub(crate) fn new(plan: SamplingPlan) -> Result<Self, Error> {
        let SamplingRoute::Wide(limit) = plan.route else {
            unreachable!("wide scratch is only constructed for wide sampling");
        };
        let scratch = match limit {
            #[cfg(feature = "vulkan")]
            1..=TOP => WideScratch::Small,
            VOCAB_SIZE if plan.settings.top_p == 1.0 => WideScratch::IdOrder(reserved(
                "wide sampler block totals",
                VOCAB_SIZE.div_ceil(CDF_BLOCK),
            )?),
            _ => WideScratch::Ranked(reserved(
                "wide sampler candidates",
                candidate_capacity(limit),
            )?),
        };
        Ok(Self {
            scratch,
            history: (plan.history != HistoryMode::None).then(HistoryWindow::new),
            settings: plan.settings,
            limit,
        })
    }

    pub(crate) fn select(&mut self, scores: &[f32], seed: u64, index: u64) -> Result<u32, Error> {
        debug_assert_eq!(scores.len(), VOCAB_SIZE);
        let mut sorted = [0; WINDOW];
        let recent = sorted_recent(self.history.as_ref(), &mut sorted);
        let settings = self.settings;
        match &mut self.scratch {
            #[cfg(feature = "vulkan")]
            WideScratch::Small if self.limit == 1 => {
                sparse_rank::<1>(scores, recent, settings.penalties, 1).greedy()
            }
            #[cfg(feature = "vulkan")]
            WideScratch::Small => {
                sparse_rank::<TOP>(scores, recent, settings.penalties, self.limit)
                    .sample(settings, self.limit, seed, index)
            }
            WideScratch::Ranked(candidates) => {
                if uniform_adjusted_prefix(scores, recent, settings.penalties).1 == scores.len() {
                    // Top-k keeps the first k IDs and min-p keeps all of them.
                    // Each mass is one, so ceil is the inclusive nucleus cut
                    // and truncation selects the first prefix above the draw.
                    let retained = (f64::from(settings.top_p) * self.limit as f64).ceil();
                    return Ok((f64::from(uniform(seed, index)) * retained) as u32);
                }
                collect_rank_candidates(
                    candidates,
                    scores,
                    recent,
                    settings.penalties,
                    self.limit,
                )?;
                let (retained, peak) = filter_ranked(candidates, self.limit, settings);
                if let [only] = retained {
                    return Ok(only.id);
                }
                Ok(wide_draw(
                    retained,
                    peak,
                    f64::from(settings.temperature),
                    f64::from(uniform(seed, index)),
                ))
            }
            WideScratch::IdOrder(totals) => select_id_order(
                scores,
                recent,
                settings,
                totals,
                f64::from(uniform(seed, index)),
            ),
        }
    }
}

fn sorted_recent<'a>(history: Option<&HistoryWindow>, scratch: &'a mut [u32; WINDOW]) -> &'a [u32] {
    let Some(history) = history else {
        return &[];
    };
    let live = history.live();
    let sorted = &mut scratch[..live.len()];
    sorted.copy_from_slice(live);
    sorted.sort_unstable();
    sorted
}

// Return the common adjusted score and the length of the validated prefix.
fn uniform_adjusted_prefix(
    scores: &[f32],
    recent: &[u32],
    penalties: RepetitionPenalties,
) -> (f32, usize) {
    let mut common = scores[0];
    if !common.is_finite() {
        return (common, 0);
    }
    // Reject ordinary rows before scanning. When history is live, endpoint
    // scores can differ before adjustment even if the adjusted row is flat.
    if recent.is_empty()
        && (scores[scores.len() - 1] != common || scores[scores.len() / 2] != common)
    {
        return (common, 0);
    }
    if recent.first() == Some(&0) {
        common = penalize(
            common,
            recent.partition_point(|&id| id == 0) as u8,
            penalties,
        );
    }
    let matching_prefix = |scores: &[f32]| {
        let (groups, tail) = scores.as_chunks::<RANK_LANES>();
        // Leave the first mismatching group for the next pass.
        if let Some(group) = groups.iter().position(|group| {
            !group
                .iter()
                .fold(true, |equal, &score| equal & (score == common))
        }) {
            return group * RANK_LANES;
        }
        groups.len() * RANK_LANES
            + tail
                .iter()
                .position(|&score| score != common)
                .unwrap_or(tail.len())
    };
    let mut start = 0;
    for run in recent.chunk_by(|a, b| a == b) {
        let id = run[0] as usize;
        let raw = scores[id];
        let matched = matching_prefix(&scores[start..id]);
        if matched != id - start
            || !raw.is_finite()
            || penalize(raw, run.len() as u8, penalties) != common
        {
            return (common, start + matched);
        }
        start = id + 1;
    }
    // Equality with a finite adjusted score also validates untouched IDs.
    (common, start + matching_prefix(&scores[start..]))
}

fn fill_rank_groups(
    dst: &mut [[MaybeUninit<Candidate>; INGEST_GROUP]],
    src: &[[f32; INGEST_GROUP]],
) -> Result<(), Error> {
    #[cfg(target_arch = "x86_64")]
    if src.len() >= AVX2_LOGIT_GROUP / INGEST_GROUP && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is available on the calling thread.
        return unsafe { fill_rank_groups_avx2(dst, src) };
    }
    for (group, (dst, src)) in dst.iter_mut().zip(src).enumerate() {
        let base = (group * INGEST_GROUP) as u32;
        // Aggregate finiteness checks so the compiler can vectorize the
        // portable construction loop. Unchecked entries stay private.
        let finite =
            dst.iter_mut()
                .zip(src)
                .enumerate()
                .fold(true, |finite, (lane, (slot, &score))| {
                    slot.write(Candidate {
                        id: base + lane as u32,
                        score,
                    });
                    finite & score.is_finite()
                });
        if !finite {
            return Err(Error::NonFiniteLogits);
        }
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fill_rank_groups_avx2(
    dst: &mut [[MaybeUninit<Candidate>; INGEST_GROUP]],
    src: &[[f32; INGEST_GROUP]],
) -> Result<(), Error> {
    use std::arch::x86_64::*;

    const { assert!(size_of::<Candidate>() == size_of::<[u32; 2]>()) };
    let exponent = _mm256_set1_epi32(0x7f80_0000);
    let step = _mm256_set1_epi32(8);
    let mut ids = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (dst, src) in dst.iter_mut().zip(src) {
        let mut invalid = _mm256_setzero_si256();
        for (dst, src) in dst
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<8>().0)
        {
            // SAFETY: Each source has eight f32s. The two unaligned stores
            // fill eight repr(C) (u32, f32) candidates, without padding.
            unsafe {
                let scores = _mm256_loadu_si256(src.as_ptr().cast());
                let nonfinite = _mm256_cmpeq_epi32(_mm256_and_si256(scores, exponent), exponent);
                invalid = _mm256_or_si256(invalid, nonfinite);
                let lo = _mm256_unpacklo_epi32(ids, scores);
                let hi = _mm256_unpackhi_epi32(ids, scores);
                let dst = dst.as_mut_ptr().cast::<__m256i>();
                _mm256_storeu_si256(dst, _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_storeu_si256(dst.add(1), _mm256_permute2x128_si256::<0x31>(lo, hi));
            }
            ids = _mm256_add_epi32(ids, step);
        }
        if _mm256_movemask_epi8(invalid) != 0 {
            return Err(Error::NonFiniteLogits);
        }
    }
    Ok(())
}

fn ingest_ranked_row(
    out: &mut Vec<Candidate>,
    scores: &[f32],
    recent: &[u32],
    penalties: RepetitionPenalties,
) -> Result<(), Error> {
    out.clear();
    let len = scores.len();
    let (dst, dst_tail) = out.spare_capacity_mut()[..len].as_chunks_mut::<INGEST_GROUP>();
    let (src, src_tail) = scores.as_chunks::<INGEST_GROUP>();
    fill_rank_groups(dst, src)?;
    let base = (len - src_tail.len()) as u32;
    for (lane, (slot, &score)) in dst_tail.iter_mut().zip(src_tail).enumerate() {
        if !score.is_finite() {
            return Err(Error::NonFiniteLogits);
        }
        slot.write(Candidate {
            id: base + lane as u32,
            score,
        });
    }
    // SAFETY: Source and destination have the same length and group size.
    // The loops initialized every reserved slot without exposing partial rows.
    unsafe { out.set_len(len) };
    for run in recent.chunk_by(|a, b| a == b) {
        let id = run[0];
        let slot = &mut out[id as usize];
        slot.score = penalize(slot.score, run.len() as u8, penalties);
    }
    Ok(())
}

fn collect_rank_candidates(
    out: &mut Vec<Candidate>,
    scores: &[f32],
    recent: &[u32],
    penalties: RepetitionPenalties,
    limit: usize,
) -> Result<(), Error> {
    if limit > BUFFERED_TOP_K {
        return ingest_ranked_row(out, scores, recent, penalties);
    }
    out.clear();
    let capacity = 2 * limit;
    let len = scores.len() as u32;
    let (head, seed) = scores.split_at(scores.len() - limit);
    let tail = head.len() as u32;
    let (head_history, tail_history) = recent.split_at(recent.partition_point(|&id| id < tail));
    let mut tail_runs = tail_history.chunk_by(|a, b| a == b).rev().peekable();
    let mut cutoff = Candidate {
        id: 0,
        score: f32::INFINITY,
    };
    // Seed from the tail, so increasing rows don't trigger repeated trims.
    // Within the tail, ties at later IDs were encountered first.
    for (id, mut score) in (tail..len).rev().zip(seed.iter().rev().copied()) {
        if !score.is_finite() {
            return Err(Error::NonFiniteLogits);
        }
        if let Some(run) = tail_runs.next_if(|run| run[0] == id) {
            score = penalize(score, run.len() as u8, penalties);
        }
        let item = Candidate { id, score };
        if score < cutoff.score {
            cutoff = item;
        }
        out.push(item);
    }
    let mut runs = head_history.chunk_by(|a, b| a == b).peekable();
    let mut scan = |cutoff: &mut Candidate, base, scores: &[f32]| {
        for (id, &score) in (base..).zip(scores) {
            if !score.is_finite() {
                return Err(Error::NonFiniteLogits);
            }
            // Penalties never increase a score. Skip history lookup for a
            // raw loser, but allow an earlier ID to beat a tied tail entry.
            if score < cutoff.score || (score == cutoff.score && id >= cutoff.id) {
                continue;
            }
            let mut item = Candidate { id, score };
            while runs.peek().is_some_and(|run| run[0] < id) {
                runs.next();
            }
            if let Some(run) = runs.next_if(|run| run[0] == id) {
                item.score = penalize(score, run.len() as u8, penalties);
                if !item.beats(*cutoff) {
                    continue;
                }
            }
            out.push(item);
            if out.len() == capacity {
                *cutoff = trim_top(out, limit);
            }
        }
        Ok(())
    };
    const REGION: usize = 256;
    let beats = |id, score, cutoff| Candidate { id, score }.beats(cutoff);
    for (i, region) in head.chunks(REGION).enumerate() {
        let base = (i * REGION) as u32;
        let last = region.len() - 1;
        if beats(base, region[0], cutoff) && beats(base + last as u32, region[last], cutoff) {
            // Both endpoints are contenders. Skip the precheck on dense runs.
            scan(&mut cutoff, base, region)?;
            continue;
        }
        let (groups, tail) = region.as_chunks::<RANK_LANES>();
        for (j, group) in groups.iter().enumerate() {
            let id = base + (j * RANK_LANES) as u32;
            if cutoff.rejects_group(id, group) {
                continue;
            }
            scan(&mut cutoff, id, group)?;
        }
        scan(&mut cutoff, base + (groups.len() * RANK_LANES) as u32, tail)?;
    }
    Ok(())
}

fn trim_top(items: &mut Vec<Candidate>, limit: usize) -> Candidate {
    let (_, pivot, _) = items.select_nth_unstable_by(limit - 1, Candidate::compare);
    let cutoff = *pivot;
    items.truncate(limit);
    cutoff
}

#[cfg(feature = "vulkan")]
fn sparse_rank<const N: usize>(
    scores: &[f32],
    recent: &[u32],
    penalties: RepetitionPenalties,
    limit: usize,
) -> Ranked<N> {
    let mut ranked = Ranked::new();
    // Seed the cutoff from the tail so an increasing row needn't repeatedly
    // insert new leaders. The rank comparison still breaks ties by lowest ID.
    let tail = (scores.len() - limit) as u32;
    let (head, seed) = scores.split_at(tail as usize);
    let (head_history, tail_history) = recent.split_at(recent.partition_point(|&id| id < tail));
    let mut scan = |scores: &[f32], base, recent: &[u32]| {
        let mut start = 0;
        for run in recent.chunk_by(|a, b| a == b) {
            let id = run[0];
            let i = (id - base) as usize;
            scan_raw_rank(&mut ranked, &scores[start..i], base + start as u32, limit);
            let raw = scores[i];
            let score = if raw.is_finite() {
                penalize(raw, run.len() as u8, penalties)
            } else {
                raw
            };
            ranked.insert(Candidate { id, score }, None, limit);
            start = i + 1;
        }
        scan_raw_rank(&mut ranked, &scores[start..], base + start as u32, limit);
    };
    scan(seed, tail, tail_history);
    scan(head, 0, head_history);
    ranked
}

#[cfg(feature = "vulkan")]
fn scan_raw_rank<const N: usize>(ranked: &mut Ranked<N>, scores: &[f32], base: u32, limit: usize) {
    let (groups, tail) = scores.as_chunks::<RANK_LANES>();
    let scan = |ranked: &mut Ranked<N>, scores: &[f32], base| {
        for (id, &score) in (base..).zip(scores) {
            ranked.insert(Candidate { id, score }, None, limit);
        }
    };
    for (i, group) in groups.iter().enumerate() {
        let id = base + (i * RANK_LANES) as u32;
        if !ranked.candidates[limit - 1].rejects_group(id, group) {
            scan(ranked, group, id);
        }
    }
    scan(ranked, tail, base + (groups.len() * RANK_LANES) as u32);
}

fn min_p_log_bounds(min_p: f64) -> (f64, f64) {
    // Half and twice the threshold are far enough away to compare in log
    // space; use the rounded exponential in between.
    let reject = min_p.ln() - std::f64::consts::LN_2;
    (reject, reject + 2.0 * std::f64::consts::LN_2)
}

const CDF_BLOCK: usize = 256;

// exp(-746) is below half of the least positive F64, so it rounds to zero.
const EXP_F64_ZERO: f64 = -746.0;
// These weights are below half an ulp once the sum reaches 2^-64 or 1.
const EXP_F64_SUBUNIT: f64 = -82.0;
const EXP_F64_AT_UNIT: f64 = -38.0;

fn rounded_sum_cutoff<T>(total: f64, [zero, subunit, unit]: [T; 3]) -> T {
    if total >= 1.0 {
        unit
    } else if total >= 1.0 / (1_u128 << 64) as f64 {
        subunit
    } else {
        zero
    }
}

// Borrow logits directly except in the few blocks touched by repetition penalties.
#[inline]
fn adjusted_block<'a>(
    scores: &'a [f32],
    base: usize,
    changes: &mut &[Candidate],
    scratch: &'a mut [f32; CDF_BLOCK],
) -> &'a [f32] {
    let end = base + scores.len();
    if changes
        .first()
        .is_none_or(|change| change.id as usize >= end)
    {
        return scores;
    }
    let out = &mut scratch[..scores.len()];
    out.copy_from_slice(scores);
    while let Some((change, rest)) = changes.split_first() {
        if change.id as usize >= end {
            break;
        }
        out[change.id as usize - base] = change.score;
        *changes = rest;
    }
    out
}

// Flip the lower bits of negative F32s so signed integer min/max preserves
// finite numeric order. The transform is its own inverse; the zero signs
// are adjacent and either sign supplies the same CDF mass and cutoffs.
#[inline]
fn ordered_f32_bits(bits: i32) -> i32 {
    bits ^ ((bits >> 31) & i32::MAX)
}

fn id_order_extrema<const LOW: bool>(
    scores: &[f32],
    mut changes: &[Candidate],
    start: usize,
) -> Result<(f64, f64), Error> {
    let mut scratch = [0.0; CDF_BLOCK];
    let mut peaks = [f32::NEG_INFINITY; RANK_LANES];
    let mut highs = [i32::MIN; RANK_LANES];
    let mut lows = [i32::MAX; RANK_LANES];
    let mut include = |i: usize, score: f32| {
        if LOW {
            let key = ordered_f32_bits(score.to_bits() as i32);
            highs[i] = highs[i].max(key);
            lows[i] = lows[i].min(key);
        } else if score > peaks[i] {
            peaks[i] = score;
        }
    };
    for (block, scores) in scores.chunks(CDF_BLOCK).enumerate() {
        // Changed raw entries were validated before penalties could clamp them.
        let scores = adjusted_block(
            scores,
            start + block * CDF_BLOCK,
            &mut changes,
            &mut scratch,
        );
        let (groups, tail) = scores.as_chunks::<RANK_LANES>();
        for group in groups {
            let mut finite = true;
            for (i, &score) in group.iter().enumerate() {
                finite &= score.is_finite();
                include(i, score);
            }
            if !finite {
                return Err(Error::NonFiniteLogits);
            }
        }
        for (i, &score) in tail.iter().enumerate() {
            if !score.is_finite() {
                return Err(Error::NonFiniteLogits);
            }
            include(i, score);
        }
    }
    if LOW {
        let to_float = |key| f64::from(f32::from_bits(ordered_f32_bits(key) as u32));
        let peak = to_float(highs.into_iter().max().unwrap());
        let floor = to_float(lows.into_iter().min().unwrap());
        Ok((peak, floor))
    } else {
        let peak = peaks.into_iter().fold(f32::NEG_INFINITY, f32::max);
        Ok((f64::from(peak), f64::INFINITY))
    }
}

// A score at or below this bound is strictly under the cutoff, even when
// peak + cutoff rounds up. A single F32 comparison suffices for rejected groups.
fn score_below_delta(peak: f64, cutoff: f64) -> f32 {
    let below = (peak + cutoff.next_down()).next_down();
    let rounded = below as f32;
    if f64::from(rounded) > below {
        rounded.next_down()
    } else {
        rounded
    }
}

fn mostly_match<T>(scores: &[T], matches: impl Fn(&T) -> bool) -> bool {
    // An evenly spaced sample chooses the scan; it never affects eligibility.
    let stride = scores.len() / 8;
    stride != 0
        && (0..8)
            .filter(|&i| matches(&scores[i * stride + stride / 2]))
            .count()
            >= 6
}

fn id_order_block_totals(
    totals: &mut Vec<f64>,
    scores: &[f32],
    mut changes: &[Candidate],
    mut scan: impl FnMut(&[f32], f64) -> f64,
) -> f64 {
    totals.clear();
    let mut scratch = [0.0; CDF_BLOCK];
    let mut total = 0.0;
    for (block, scores) in scores.chunks(CDF_BLOCK).enumerate() {
        let scores = adjusted_block(scores, block * CDF_BLOCK, &mut changes, &mut scratch);
        total = scan(scores, total);
        totals.push(total);
    }
    total
}

#[derive(Clone, Copy)]
struct UnfilteredCdf {
    peak: f64,
    temperature: f64,
    zero: (f64, f32),
    subunit: (f64, f32),
    negligible: (f64, f32),
}

impl UnfilteredCdf {
    fn new(peak: f64, temperature: f64) -> Self {
        let threshold = |delta| (delta, score_below_delta(peak, delta));
        Self {
            peak,
            temperature,
            zero: threshold(EXP_F64_ZERO * temperature),
            subunit: threshold(EXP_F64_SUBUNIT * temperature),
            negligible: threshold(EXP_F64_AT_UNIT * temperature),
        }
    }

    fn cutoff(self, total: f64) -> (f64, f32) {
        rounded_sum_cutoff(total, [self.zero, self.subunit, self.negligible])
    }

    #[inline]
    fn add(self, score: f32, cutoff: f64, total: f64) -> f64 {
        let delta = f64::from(score) - self.peak;
        if delta > cutoff {
            total + tempered_mass(delta, self.temperature)
        } else {
            total
        }
    }

    fn scan<const SPARSE: bool>(self, scores: &[f32], mut total: f64) -> f64 {
        let scan = |scores: &[f32], mut total, cutoff| {
            for &score in scores {
                total = self.add(score, cutoff, total);
            }
            total
        };
        if !SPARSE {
            return scan(scores, total, self.cutoff(total).0);
        }
        let (groups, tail) = scores.as_chunks::<16>();
        let mut cutoff = self.cutoff(total);
        for group in groups {
            if !group
                .iter()
                .fold(true, |all, &score| all & (score <= cutoff.1))
            {
                total = scan(group, total, cutoff.0);
                cutoff = self.cutoff(total);
            }
        }
        scan(tail, total, cutoff.0)
    }
}

#[derive(Clone, Copy)]
struct MinPCdf {
    peak: f64,
    temperature: f64,
    min_p: f64,
    reject: f64,
    accept: f64,
}

impl MinPCdf {
    fn new(peak: f64, temperature: f64, min_p: f64) -> Self {
        let (reject, accept) = min_p_log_bounds(min_p);
        Self {
            peak,
            temperature,
            min_p,
            reject,
            accept,
        }
    }

    #[inline]
    fn mass<const UNIT: bool>(self, score: f32) -> f64 {
        let delta = f64::from(score) - self.peak;
        if delta < self.reject {
            return 0.0;
        }
        if !UNIT && delta >= self.accept {
            return tempered_mass(delta, self.temperature);
        }
        let mass = tempered_mass(delta, 1.0);
        if mass < self.min_p {
            0.0
        } else if UNIT {
            mass
        } else {
            tempered_mass(delta, self.temperature)
        }
    }

    fn scan<const UNIT: bool, const SPARSE: bool>(
        self,
        scores: &[f32],
        mut total: f64,
        bound: f32,
    ) -> f64 {
        let scan = |scores: &[f32], mut total| {
            for &score in scores {
                total += self.mass::<UNIT>(score);
            }
            total
        };
        if !SPARSE || scores[0] > bound || scores[scores.len() - 1] > bound {
            return scan(scores, total);
        }
        let (groups, tail) = scores.as_chunks::<16>();
        for group in groups {
            if !group
                .iter()
                .fold(true, |all, &score| all & (score <= bound))
            {
                total = scan(group, total);
            }
        }
        scan(tail, total)
    }
}

enum IdOrderMass {
    Unfiltered(UnfilteredCdf),
    MinP(MinPCdf),
}

impl IdOrderMass {
    fn add(&self, score: f32, prefix: f64) -> f64 {
        match *self {
            Self::Unfiltered(cdf) => cdf.add(score, cdf.cutoff(prefix).0, prefix),
            Self::MinP(cdf) if cdf.temperature == 1.0 => prefix + cdf.mass::<true>(score),
            Self::MinP(cdf) => prefix + cdf.mass::<false>(score),
        }
    }
}

fn dense_id_order_total(
    totals: &mut Vec<f64>,
    scores: &[f32],
    changes: &[Candidate],
    peak: f64,
    scale: impl Fn(f64) -> f64,
) -> f64 {
    id_order_block_totals(totals, scores, changes, |scores, mut total| {
        for &score in scores {
            let delta = f64::from(score) - peak;
            total += if delta == 0.0 {
                1.0
            } else {
                scale(delta).exp()
            };
        }
        total
    })
}

fn select_id_order(
    scores: &[f32],
    recent: &[u32],
    settings: SamplingOptions,
    totals: &mut Vec<f64>,
    draw: f64,
) -> Result<u32, Error> {
    let min_p = f64::from(settings.min_p);
    let (common, prefix) = if min_p == 0.0 {
        (0.0, 0)
    } else {
        uniform_adjusted_prefix(scores, recent, settings.penalties)
    };
    if prefix == scores.len() {
        // Every adjusted score ties. All unit masses pass min-p.
        return Ok((draw * scores.len() as f64) as u32);
    }
    let mut changes = [Candidate::EMPTY; WINDOW];
    let mut len = 0;
    for run in recent.chunk_by(|a, b| a == b) {
        let id = run[0];
        let score = scores[id as usize];
        if !score.is_finite() {
            return Err(Error::NonFiniteLogits);
        }
        changes[len] = Candidate {
            id,
            score: penalize(score, run.len() as u8, settings.penalties),
        };
        len += 1;
    }
    let changes = &changes[..len];
    let temperature = f64::from(settings.temperature);
    let (peak, floor) = if min_p == 0.0 {
        id_order_extrema::<true>(scores, changes, 0)?
    } else {
        let first_change = changes.partition_point(|c| (c.id as usize) < prefix);
        let (mut peak, floor) =
            id_order_extrema::<false>(&scores[prefix..], &changes[first_change..], prefix)?;
        if prefix != 0 {
            peak = peak.max(f64::from(common));
        }
        (peak, floor)
    };
    if floor == peak {
        // Both extrema are known only with min-p disabled. After validation
        // and penalties, every weight is exactly one, including signed-zero
        // ties. The first integer prefix strictly above the draw is ID + 1.
        return Ok((draw * scores.len() as f64) as u32);
    }

    // Keep just the sum at each block boundary, but add individual weights
    // in token-ID order. Summing blocks independently would change rounding.
    let weights = if min_p == 0.0 {
        IdOrderMass::Unfiltered(UnfilteredCdf::new(peak, temperature))
    } else {
        IdOrderMass::MinP(MinPCdf::new(peak, temperature, min_p))
    };
    let total = match weights {
        IdOrderMass::Unfiltered(cdf) if floor - peak > cdf.negligible.0 => {
            if temperature.to_bits().trailing_zeros() >= f64::MANTISSA_DIGITS - 1 {
                // The validated positive normal temperature has a zero fraction.
                // F32 score gaps scaled by its exact reciprocal remain in the
                // normal F64 range (or zero), so this matches division bitwise.
                let inverse = temperature.recip();
                dense_id_order_total(totals, scores, changes, peak, |delta| delta * inverse)
            } else {
                dense_id_order_total(totals, scores, changes, peak, |delta| delta / temperature)
            }
        }
        IdOrderMass::Unfiltered(cdf)
            if mostly_match(scores, |&score| score <= cdf.negligible.1) =>
        {
            id_order_block_totals(totals, scores, changes, |scores, total| {
                cdf.scan::<true>(scores, total)
            })
        }
        IdOrderMass::Unfiltered(cdf) => {
            id_order_block_totals(totals, scores, changes, |scores, total| {
                cdf.scan::<false>(scores, total)
            })
        }
        IdOrderMass::MinP(cdf) => {
            let bound = score_below_delta(peak, cdf.reject);
            let unit = temperature == 1.0;
            let sparse = mostly_match(scores, |&score| score <= bound);
            id_order_block_totals(totals, scores, changes, |scores, total| {
                match (unit, sparse) {
                    (true, true) => cdf.scan::<true, true>(scores, total, bound),
                    (false, true) => cdf.scan::<false, true>(scores, total, bound),
                    (true, false) => cdf.scan::<true, false>(scores, total, bound),
                    (false, false) => cdf.scan::<false, false>(scores, total, bound),
                }
            })
        }
    };

    // The peak gives total >= 1. A 24-bit draw below 1 cannot round to the endpoint.
    let target = draw * total;
    let block = totals.partition_point(|&value| value <= target);
    let base = block * CDF_BLOCK;
    let mut prefix = if block == 0 { 0.0 } else { totals[block - 1] };
    let mut changes = &changes[changes.partition_point(|change| (change.id as usize) < base)..];
    let mut scratch = [0.0; CDF_BLOCK];
    let scores = adjusted_block(
        &scores[base..scores.len().min(base + CDF_BLOCK)],
        base,
        &mut changes,
        &mut scratch,
    );
    for (offset, &score) in scores.iter().enumerate() {
        prefix = weights.add(score, prefix);
        if prefix > target {
            return Ok((base + offset) as u32);
        }
    }
    unreachable!("the selected block ends above the draw")
}

#[inline]
fn compact_ranked(
    top: &mut [Candidate],
    range: std::ops::Range<usize>,
    mut kept: usize,
    mut accept: impl FnMut(f32) -> bool,
) -> usize {
    for i in range {
        let item = top[i];
        if accept(item.score) {
            if i != kept {
                top[kept] = item;
            }
            kept += 1;
        }
    }
    kept
}

fn compact_ranked_min_p(top: &mut [Candidate], peak: f64, min_p: f64) -> &mut [Candidate] {
    let (reject_delta, accept_delta) = min_p_log_bounds(min_p);
    // Round the score bounds outward. The peak always passes, even if
    // twice the threshold exceeds one or the score bound is too coarse.
    let reject = score_below_delta(peak, reject_delta);
    let accept = (-score_below_delta(-peak, -accept_delta)).min(peak as f32);
    let len = top.len();
    let kept = if len >= 128 && mostly_match(top, |c| c.score <= reject || c.score >= accept) {
        let mut kept = 0;
        for start in (0..len).step_by(RANK_LANES) {
            let end = (start + RANK_LANES).min(len);
            if let Some(group) = top[start..].first_chunk::<RANK_LANES>() {
                if group.iter().fold(true, |all, c| all & (c.score >= accept)) {
                    if start != kept {
                        top.copy_within(start..end, kept);
                    }
                    kept += RANK_LANES;
                    continue;
                }
                if group.iter().fold(true, |all, c| all & (c.score <= reject)) {
                    continue;
                }
            }
            kept = compact_ranked(top, start..end, kept, |score| {
                score >= accept || (score > reject && (f64::from(score) - peak).exp() >= min_p)
            });
        }
        kept
    } else {
        compact_ranked(top, 0..len, 0, |score| {
            let delta = f64::from(score) - peak;
            delta >= reject_delta && delta.exp() >= min_p
        })
    };
    &mut top[..kept]
}

fn filter_ranked(
    candidates: &mut [Candidate],
    limit: usize,
    settings: SamplingOptions,
) -> (&mut [Candidate], f64) {
    let nucleus = settings.top_p != 1.0;
    let min_p = f64::from(settings.min_p);
    if limit != candidates.len() {
        candidates.select_nth_unstable_by(limit - 1, Candidate::compare);
    }
    let top = &mut candidates[..limit];
    let peak = f64::from(
        top.iter()
            .map(|c| c.score)
            .fold(f32::NEG_INFINITY, f32::max),
    );
    if !nucleus {
        if min_p == 0.0 {
            return (top, peak);
        }
        return (compact_ranked_min_p(top, peak, min_p), peak);
    }

    let top_p = f64::from(settings.top_p);
    if top.len() >= 128 {
        let min_cutoff = if min_p == 0.0 {
            0.0
        } else {
            min_p_log_bounds(min_p).0
        };
        let bound = score_below_delta(peak, EXP_F64_AT_UNIT.min(min_cutoff));
        if mostly_match(top, |c| c.score <= bound) {
            let mass = |c: Candidate| {
                let delta = f64::from(c.score) - peak;
                if delta <= EXP_F64_ZERO {
                    0.0
                } else {
                    tempered_mass(delta, 1.0)
                }
            };
            let bounds = [
                score_below_delta(peak, EXP_F64_ZERO),
                score_below_delta(peak, EXP_F64_SUBUNIT.min(min_cutoff)),
                bound,
            ];
            let (retained, total) = sparse_nucleus_total(top, bounds, min_p, mass);
            return (
                nucleus_prefix(retained, peak as f32, top_p * total, mass),
                peak,
            );
        }
    }

    let mass = |c: Candidate| (f64::from(c.score) - peak).exp();
    let (retained, total) = if min_p == 0.0 {
        // Every top-k candidate is eligible, including underflowed masses.
        let total = top.iter().copied().map(&mass).sum::<f64>();
        (top, total)
    } else {
        // Rejected masses still contribute to the nucleus denominator.
        let mut total = 0.0;
        let mut eligible = 0;
        for i in 0..top.len() {
            let c = top[i];
            let weight = mass(c);
            total += weight;
            if weight >= min_p {
                if i != eligible {
                    top[eligible] = c;
                }
                eligible += 1;
            }
        }
        (&mut top[..eligible], total)
    };
    (
        nucleus_prefix(retained, peak as f32, top_p * total, mass),
        peak,
    )
}

fn sparse_nucleus_total(
    top: &mut [Candidate],
    bounds: [f32; 3],
    min_p: f64,
    mass: impl Fn(Candidate) -> f64,
) -> (&mut [Candidate], f64) {
    let mut total = 0.0;
    let mut eligible = 0;
    let mut bound = bounds[0];
    for start in (0..top.len()).step_by(16) {
        let end = (start + 16).min(top.len());
        // A group can be skipped only when no weight changes the rounded
        // denominator or qualifies under min-p. With min-p off, keep all IDs.
        if top[start..end]
            .iter()
            .fold(true, |reject, c| reject & (c.score <= bound))
        {
            continue;
        }
        for i in start..end {
            let candidate = top[i];
            let weight = mass(candidate);
            total += weight;
            if min_p != 0.0 && weight >= min_p {
                if i != eligible {
                    top[eligible] = candidate;
                }
                eligible += 1;
            }
        }
        bound = rounded_sum_cutoff(total, bounds);
    }
    let len = if min_p == 0.0 { top.len() } else { eligible };
    (&mut top[..len], total)
}

fn nucleus_prefix(
    retained: &mut [Candidate],
    peak: f32,
    budget: f64,
    mass: impl Fn(Candidate) -> f64,
) -> &mut [Candidate] {
    if retained.len() == 1 {
        return retained;
    }
    if budget <= 1.0 {
        // The peak always passes min-p and carries unit mass. Only its
        // lowest-ID tie winner is needed; don't partition or rescan masses.
        let (winner, _) = retained
            .iter()
            .enumerate()
            .filter(|(_, c)| c.score == peak)
            .min_by_key(|(_, c)| c.id)
            .unwrap();
        retained.swap(0, winner);
        return &mut retained[..1];
    }
    if let Some(boundary) = weighted_boundary::<true>(retained, budget, mass) {
        &mut retained[..=boundary]
    } else {
        retained
    }
}

// Each median split leaves at most half the active candidates to visit.
// The selected rank prefix is contiguous, but the entire prefix need not be sorted.
fn weighted_boundary<const INCLUSIVE: bool>(
    items: &mut [Candidate],
    mut budget: f64,
    mass: impl Fn(Candidate) -> f64,
) -> Option<usize> {
    let mut start = 0;
    let mut end = items.len();
    // Compare to the current budget, after subtracting any earlier partitions.
    let reaches = |sum, budget| {
        if INCLUSIVE {
            sum >= budget
        } else {
            sum > budget
        }
    };
    'rank: while end - start > 32 {
        let mid = (end - start) / 2;
        let (better, pivot, _) = items[start..end].select_nth_unstable_by(mid, Candidate::compare);
        let mut before = 0.0;
        for group in better.chunks(64) {
            // A full sum is needed only when this partition is lighter
            // than the budget. Later nonnegative weights cannot undo a
            // crossing. Keep one accumulator so rounding is unchanged.
            before = group
                .iter()
                .copied()
                .fold(before, |sum, item| sum + mass(item));
            if reaches(before, budget) {
                end = start + mid;
                continue 'rank;
            }
        }
        let through = before + mass(*pivot);
        if reaches(through, budget) {
            return Some(start + mid);
        }
        budget -= through;
        start += mid + 1;
    }
    let leaf = &mut items[start..end];
    leaf.sort_unstable_by(Candidate::compare);
    let mut cumulative = 0.0;
    for (i, &item) in leaf.iter().enumerate() {
        cumulative += mass(item);
        if reaches(cumulative, budget) {
            return Some(start + i);
        }
    }
    // A better partition reached the budget before being summed again in
    // a different order. Keep the rounding fallback at that partition's edge,
    // rather than jumping all the way to the lowest-ranked positive mass.
    if end == items.len() {
        return None;
    }
    if INCLUSIVE {
        return Some(end - 1);
    }
    // The excluded pivot is the immediate successor in rank order. A zero
    // pivot means every worse rank is also zero, so stay inside the prefix.
    if mass(items[end]) > 0.0 {
        return Some(end);
    }
    items[..end]
        .iter()
        .enumerate()
        .filter(|&(_, &item)| mass(item) > 0.0)
        .max_by(|(_, a), (_, b)| Candidate::compare(a, b))
        .map(|(i, _)| i)
}

fn tempered_mass(delta: f64, temperature: f64) -> f64 {
    if delta == 0.0 {
        1.0
    } else {
        (delta / temperature).exp()
    }
}

// Only a unique score above the bound can own the unit-mass peak.
fn sole_ranked_contender(items: &[Candidate], bound: f32) -> Option<u32> {
    let (groups, tail) = items.as_chunks::<RANK_LANES>();
    let mut peak = None;
    let mut consider = |c: &Candidate| c.score <= bound || peak.replace(c.id).is_none();
    if groups.iter().all(|group| {
        group.iter().fold(true, |all, c| all & (c.score <= bound))
            || group.iter().all(&mut consider)
    }) && tail.iter().all(consider)
    {
        peak
    } else {
        None
    }
}

fn wide_draw(items: &mut [Candidate], peak: f64, temperature: f64, draw: f64) -> u32 {
    let slack = 1.0 - draw;
    if items.len() >= 128 && slack >= f64::from(DRAW_UNIT) {
        // A unique peak has mass one. If the others add at most slack / 4,
        // draw * total stays below one, with room for exp and sum rounding.
        // Even the last Philox draw leaves more slack than summing a full
        // vocabulary in F64 can lose to rounding.
        let per_token = (0.25 * slack / items.len() as f64).ln();
        let bound = score_below_delta(peak, per_token * temperature);
        if let Some(id) = sole_ranked_contender(items, bound) {
            return id;
        }
    }

    // Skip only weights that are already zero after rounding. Preserve the
    // candidate permutation and all positive masses for replay at cutoffs.
    let rounds_to_zero = EXP_F64_ZERO * temperature;
    let mass = |c: Candidate| {
        let delta = f64::from(c.score) - peak;
        if delta <= rounds_to_zero {
            0.0
        } else {
            tempered_mass(delta, temperature)
        }
    };
    let target = draw * items.iter().copied().map(mass).sum::<f64>();
    if let Some(boundary) = weighted_boundary::<false>(items, target, mass) {
        items[boundary].id
    } else {
        items
            .iter()
            .filter(|&&c| mass(c) > 0.0)
            .max_by(|a, b| Candidate::compare(a, b))
            .expect("the retained peak has positive weight")
            .id
    }
}

// Philox4x32-10, Random123: https://github.com/DEShawResearch/random123
fn philox(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = u64::from(c[0]) * 0xd251_1f53;
        let b = u64::from(c[2]) * 0xcd9e_8d57;
        c = [
            (b >> 32) as u32 ^ c[1] ^ k[0],
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ k[1],
            a as u32,
        ];
        k[0] = k[0].wrapping_add(0x9e37_79b9);
        k[1] = k[1].wrapping_add(0xbb67_ae85);
    }
    c
}

const DRAW_UNIT: f32 = 1.0 / (1_u32 << 24) as f32;

fn uniform(seed: u64, index: u64) -> f32 {
    let counter = index / 4;
    let words = philox(
        [counter as u32, (counter >> 32) as u32, 0, 0],
        [seed as u32, (seed >> 32) as u32],
    );
    (words[(index % 4) as usize] >> 8) as f32 * DRAW_UNIT
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sampler;
    use std::num::NonZeroUsize;

    fn publisher_history() -> History {
        History::new(SamplingPlan::new(Sampler::default()).unwrap())
            .unwrap()
            .unwrap()
    }

    #[test]
    fn philox_known_answers() {
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8]
        );
        assert_eq!(
            philox([u32::MAX; 4], [u32::MAX; 2]),
            [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd]
        );
        assert_eq!(uniform(0, 3), 0x9b00db as f32 / 16_777_216.0);
    }

    #[test]
    fn ties_are_ordered_across_slices() {
        let mut a = Ranked::<TOP>::new();
        let mut b = Ranked::new();
        for id in (0..64).rev() {
            let list = if id % 2 == 0 { &mut a } else { &mut b };
            list.insert(Candidate { id, score: 1.0 }, None, TOP);
        }
        assert_eq!(
            a.merge(b, TOP).candidates.map(|c| c.id),
            std::array::from_fn(|i| i as u32)
        );
    }

    #[test]
    fn reduction_matches_full_sort_for_partial_and_full_shards() {
        fn check<const N: usize>(left: usize, right: usize, limit: usize) {
            let mut first = Ranked::<N>::new();
            let mut second = Ranked::<N>::new();
            let mut expected = Vec::with_capacity(left + right);
            for (list, first_id, len) in [(&mut first, 0, left), (&mut second, left, right)] {
                for id in (first_id..first_id + len).rev() {
                    let score = match id % 13 {
                        0 => -0.0,
                        1 => 0.0,
                        _ => ((id * 17 + len * 11) % 19) as f32 - 9.0,
                    };
                    let item = Candidate {
                        id: id as u32,
                        score,
                    };
                    list.insert(item, None, limit);
                    expected.push(item);
                }
            }
            expected.sort_unstable_by(|a, b| {
                b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id))
            });
            expected.resize(limit, Candidate::EMPTY);
            let pair = |item: Candidate| (item.id, item.score.to_bits());
            assert!(
                first.merge(second, limit).candidates[..limit]
                    .iter()
                    .copied()
                    .map(pair)
                    .eq(expected.into_iter().map(pair))
            );
        }
        for left in 0..=2 * TOP {
            for right in 0..=2 * TOP {
                check::<1>(left, right, 1);
                for limit in [2, 7, 19, 20] {
                    check::<TOP>(left, right, limit);
                }
            }
        }
    }

    #[test]
    fn any_nonfinite_score_invalidates_the_merged_projection() {
        for score in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY] {
            for invalid_first in [false, true] {
                let parts = [
                    Candidate { id: 0, score: 0.0 },
                    Candidate {
                        id: VOCAB_SIZE as u32 - 1,
                        score,
                    },
                ];
                let shard = |item| {
                    let mut ranked = Ranked::<1>::new();
                    ranked.insert(item, None, 1);
                    ranked
                };
                let [first, second] = parts.map(shard);
                let ranked = if invalid_first {
                    second.merge(first, 1)
                } else {
                    first.merge(second, 1)
                };
                assert!(matches!(ranked.greedy(), Err(Error::NonFiniteLogits)));
            }
        }
    }

    #[test]
    fn validates_all_finite_logits_and_rejects_invalid_values_in_each_lane() {
        let mut storage = [f32::MAX; 260];
        for len in [37, 259] {
            let scores = &mut storage[1..1 + len];
            scores[..4].copy_from_slice(&[0.0, -0.0, -f32::MAX, f32::from_bits(1)]);
            validate_logits(scores).unwrap();
            for invalid in [
                f32::NAN,
                f32::from_bits(0xff80_0001),
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                for lane in 0..scores.len() {
                    let previous = std::mem::replace(&mut scores[lane], invalid);
                    assert!(matches!(
                        validate_logits(scores),
                        Err(Error::NonFiniteLogits)
                    ));
                    scores[lane] = previous;
                }
            }
        }
    }

    #[test]
    fn validated_logit_copy_preserves_bits_and_rejects_nonfinite_scores() {
        let mut input = [f32::MAX; 260];
        for len in [67, 259] {
            let scores = &mut input[1..1 + len];
            scores[..4].copy_from_slice(&[-0.0, f32::from_bits(1), -f32::MAX, 0.0]);
            scores[len - 2] = f32::from_bits(0x8000_0001);
            let mut storage = [f32::NAN; 263];
            let output = &mut storage[3..3 + len];
            copy_validated_logits(output, scores).unwrap();
            assert!(
                output
                    .iter()
                    .zip(scores.iter())
                    .all(|(actual, expected)| actual.to_bits() == expected.to_bits())
            );
            for invalid in [
                f32::NAN,
                f32::from_bits(0xff80_0001),
                f32::INFINITY,
                f32::NEG_INFINITY,
            ] {
                for lane in 0..scores.len() {
                    let previous = std::mem::replace(&mut scores[lane], invalid);
                    assert!(matches!(
                        copy_validated_logits(output, scores),
                        Err(Error::NonFiniteLogits)
                    ));
                    scores[lane] = previous;
                }
            }
            assert!(
                storage[..3]
                    .iter()
                    .chain(&storage[3 + len..])
                    .all(|v| v.is_nan())
            );
        }
    }

    #[test]
    fn duplicate_presence_expires_only_after_last_occurrence() {
        let mut h = publisher_history();
        h.push(2);
        h.push(2);
        h.extend(&[3; 63]);
        assert!(h.contains(2));
        h.push(3);
        assert!(!h.contains(2));
        h.extend(&[4; 90]);
        assert!(!h.contains(3));
        assert!(h.contains(4));
        h.clear();
        assert!(!h.contains(4));
    }

    #[test]
    fn full_window_append_discards_prefix_and_preserves_eviction_order() {
        for extra in [0, 7] {
            let mut history = publisher_history();
            for id in 0..67 {
                history.push(id);
            }
            let ids: Vec<_> = (100..100 + WINDOW as u32 + extra).collect();
            history.extend(&ids);

            assert!((0..67).all(|id| !history.contains(id)));
            assert!(
                ids[..extra as usize]
                    .iter()
                    .all(|&id| !history.contains(id))
            );
            for &id in &ids[extra as usize..] {
                assert!(history.contains(id));
                history.push(id + 1024);
                assert!(!history.contains(id));
                assert!(history.contains(id + 1024));
            }
        }
    }

    #[test]
    fn host_history_bulk_append_retains_the_latest_ids_in_eviction_order() {
        let ids = std::array::from_fn::<_, { 4 * WINDOW + 1 }, _>(|i| i as u32);
        let mut prefix = HistoryWindow::new();
        for start in 0..=2 * WINDOW {
            for count in 0..=WINDOW + 1 {
                let end = start + count;
                let mut actual = prefix;
                actual.extend(&ids[start..end]);
                assert_eq!(actual.live().len(), end.min(WINDOW));
                for (step, &id) in ids[end..][..WINDOW].iter().enumerate() {
                    let expected = (end + step).checked_sub(WINDOW).map(|i| ids[i]);
                    assert_eq!(actual.push(id), expected, "start={start}, count={count}");
                }
            }
            prefix.push(ids[start]);
        }
    }

    #[test]
    fn batched_evictions_match_the_latest_tokens_even_across_wraparound() {
        let tokens: Vec<_> = (0..4 * WINDOW)
            .map(|i| match i % 7 {
                0 => 0,
                1 => VOCAB_SIZE as u32 - 1,
                _ => (i * 19 % 197) as u32,
            })
            .collect();
        let mut history = publisher_history();
        for prefix_len in 0..=2 * WINDOW {
            for suffix_len in WINDOW / 2..WINDOW {
                history.clear();
                history.extend(&tokens[..prefix_len]);
                let end = prefix_len + suffix_len;
                history.extend(&tokens[prefix_len..end]);
                check_presence(&history, &tokens[end.saturating_sub(WINDOW)..end]);
                for (i, &id) in tokens[end..][..WINDOW].iter().enumerate() {
                    history.push(id);
                    let count = end + i + 1;
                    check_presence(&history, &tokens[count.saturating_sub(WINDOW)..count]);
                }
            }
        }

        fn check_presence(history: &History, tokens: &[u32]) {
            for id in [0, 1, 62, 63, 64, 65, 127, 128, 196, VOCAB_SIZE as u32 - 1] {
                assert_eq!(history.contains(id), tokens.contains(&id), "ID {id}");
            }
        }
    }

    #[test]
    fn appending_the_same_slots_still_advances_the_eviction_cursor() {
        let mut history = publisher_history();
        let cycle = std::array::from_fn::<_, WINDOW, _>(|i| i as u32);
        history.extend(&cycle);
        history.extend(&cycle[..WINDOW / 2]);
        history.push(VOCAB_SIZE as u32 - 1);
        assert!(history.contains(0));
        assert!(!history.contains(cycle[WINDOW / 2]));
    }

    #[test]
    fn cutoff_first_presence_matches_eager_penalties_and_full_sort() {
        let last = VOCAB_SIZE as u32 - 1;
        let recent = [0, 1, 62, 63, 64, 65, 127, 128, last];
        let mut history = publisher_history();
        history.extend(&recent);
        let mut ranked = Ranked::<TOP>::new();
        let mut expected = Vec::new();
        for id in (0..80).chain((80..192).rev()).chain([last]) {
            let score = match id {
                20..=25 => 9.0,
                id if id == last => 9.0,
                id if recent.contains(&id) => 10.0,
                _ => 8.5,
            };
            ranked.insert(Candidate { id, score }, Some(&history), TOP);
            expected.push(Candidate {
                id,
                score: score - if recent.contains(&id) { 1.5 } else { 0.0 },
            });
        }
        expected
            .sort_unstable_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id)));
        let pair = |item: Candidate| (item.id, item.score.to_bits());
        assert!(
            ranked
                .candidates
                .map(pair)
                .into_iter()
                .eq(expected.into_iter().take(TOP).map(pair))
        );
    }

    #[test]
    fn restoring_a_wrapped_history_rebuilds_presence_and_preserves_eviction_order() {
        let last = VOCAB_SIZE as u32 - 1;
        let mut history = publisher_history();
        for id in 0..WINDOW as u32 {
            history.push(id);
        }
        history.push(last);
        let saved = history.capture();
        history.extend(&[129; WINDOW]);
        history.restore(&saved);
        assert!(!history.contains(0));
        assert!(!history.contains(129));
        assert!(history.contains(1) && history.contains(63) && history.contains(last));
        history.push(64);
        assert!(!history.contains(1));
        assert!(history.contains(2) && history.contains(64) && history.contains(last));
    }

    #[test]
    fn publisher_seeded_goldens() {
        let mut history = publisher_history();
        history.extend(&[0, 0, 5, 63, 63]);
        let mut ranked = Ranked::<TOP>::new();
        for id in (0..64).rev() {
            let score = match id {
                0 => 1.5,
                1 => -0.0,
                2 => 0.0,
                3 => -0.125,
                4 => -0.25,
                5 => 1.375,
                6..=14 => -0.5,
                15..=29 => -1.5,
                _ => -8.0,
            };
            ranked.insert(Candidate { id, score }, Some(&history), TOP);
        }
        assert_eq!(
            std::array::from_fn::<_, 6, _>(|i| ranked.candidates[i].id),
            [0, 1, 2, 3, 5, 4]
        );
        let settings = SamplingOptions::default();
        assert_eq!(bounded_cdf(&ranked.candidates, settings).len, 18);
        for (seed, expected) in [
            (
                0,
                [
                    2, 11, 6, 5, 14, 2, 4, 0, 0, 2, 0, 1, 7, 2, 5, 2, 12, 4, 13, 12, 2, 0, 4, 2,
                ],
            ),
            (
                0xfedc_ba98_7654_3210,
                [
                    4, 0, 13, 1, 1, 0, 1, 8, 2, 0, 5, 3, 2, 11, 3, 7, 0, 4, 3, 1, 2, 0, 10, 3,
                ],
            ),
        ] {
            assert_eq!(
                std::array::from_fn(|i| ranked.sample(settings, TOP, seed, i as u64).unwrap()),
                expected
            );
        }
    }

    #[test]
    fn nucleus_keeps_the_crossing_token() {
        let mut ranked = Ranked::new();
        for id in 0..TOP as u32 {
            ranked.insert(Candidate { id, score: 0.0 }, None, TOP);
        }
        let settings = SamplingOptions::default();
        assert_eq!(bounded_cdf(&ranked.candidates, settings).len, 19);
        for i in 0..2000 {
            assert!(ranked.sample(settings, TOP, 0, i).unwrap() <= 18);
        }
        assert!((0..2000).any(|i| ranked.sample(settings, TOP, 0, i).unwrap() == 18));
    }

    #[test]
    fn frequency_counts_wrap_clear_and_rebuild_exactly() {
        let settings = SamplingOptions {
            penalties: RepetitionPenalties {
                presence: 0.75,
                frequency: 0.25,
                repeat: 2.0,
            },
            ..SamplingOptions::default()
        };
        let plan = SamplingPlan::new(Sampler::Sample(settings)).unwrap();
        let mut h = History::new(plan).unwrap().unwrap();
        h.extend(&[0; 100]);
        assert_eq!(h.count(0), 64);
        h.push(1);
        assert_eq!((h.count(0), h.count(1)), (63, 1));
        let saved = h.capture();
        h.extend(&[1; 63]);
        assert_eq!((h.count(0), h.count(1)), (0, 64));
        h.clear();
        assert_eq!(h.count(1), 0);
        h.restore(&saved);
        assert_eq!((h.count(0), h.count(1)), (63, 1));
        h.push(0);
        assert_eq!((h.count(0), h.count(1)), (63, 1));
        h.extend(&[2; WINDOW]);
        h.extend(&[3, 3, 4, 4, 5, 5]);
        let mut ranked = Ranked::<TOP>::new();
        for (id, score) in [(2, 16.0), (3, 8.0), (4, -0.0), (5, -8.0), (6, -2.0)] {
            ranked.insert(Candidate { id, score }, Some(&h), 5);
        }
        assert_eq!(
            ranked.candidates[..5]
                .iter()
                .map(|c| (c.id, c.score))
                .collect::<Vec<_>>(),
            [(3, 2.75), (4, -1.25), (6, -2.0), (2, -7.25), (5, -17.25)]
        );
        for penalties in [
            RepetitionPenalties {
                repeat: f32::MAX,
                ..RepetitionPenalties::default()
            },
            RepetitionPenalties {
                presence: f32::MAX,
                ..RepetitionPenalties::default()
            },
            RepetitionPenalties {
                frequency: f32::MAX,
                ..RepetitionPenalties::default()
            },
        ] {
            assert_eq!(penalize(-f32::MAX, 2, penalties), -f32::MAX);
        }
        let mut raw = Ranked::<1>::new();
        let mut adjusted = Ranked::<1>::new();
        for (id, score) in [(3, 8.0), (6, 3.0)] {
            let c = Candidate { id, score };
            raw.insert(c, None, 1);
            adjusted.insert(c, Some(&h), 1);
        }
        assert_eq!(raw.greedy().unwrap(), 3);
        assert_eq!(adjusted.greedy().unwrap(), 6);
    }

    #[test]
    fn frequency_product_overflow_does_not_mask_the_best_token() {
        let max = f32::MAX;
        let settings = SamplingOptions {
            temperature: 0.0,
            penalties: RepetitionPenalties {
                presence: max * 0.125,
                frequency: max * 0.75,
                ..RepetitionPenalties::default()
            },
            ..SamplingOptions::default()
        };
        let plan = SamplingPlan::new(Sampler::Sample(settings)).unwrap();
        let mut history = History::new(plan).unwrap().unwrap();
        history.extend(&[1, 1]);
        let mut ranked = Ranked::<1>::new();
        for (id, score) in [(0, -0.75 * max), (1, max)] {
            ranked.insert(Candidate { id, score }, Some(&history), 1);
        }
        assert_eq!(ranked.greedy().unwrap(), 1);
    }

    fn row(scores: &[f32]) -> Vec<Candidate> {
        scores
            .iter()
            .enumerate()
            .map(|(id, &score)| Candidate {
                id: id as u32,
                score,
            })
            .collect()
    }

    #[test]
    fn bounded_filters_use_untempered_top_k_mass_and_inclusive_edges() {
        let settings = SamplingOptions {
            temperature: 0.01,
            top_p: 0.5,
            min_p: 0.5,
            ..SamplingOptions::default()
        };
        let tied = row(&[0.0, -0.0, 0.0, 0.0]);
        let masses = row(&[1.0_f32, 0.65, 0.2, 0.2, 0.2].map(f32::ln));
        assert_eq!(bounded_cdf(&tied, settings).len, 2);
        assert_eq!(bounded_cdf(&masses, settings).len, 2);
        assert_eq!(
            bounded_cdf(
                &masses,
                SamplingOptions {
                    top_p: 0.99,
                    ..settings
                }
            )
            .len,
            2
        );
        let edge = row(&[0.0, -1.0, -1.01]);
        let cdf = bounded_cdf(
            &edge,
            SamplingOptions {
                temperature: 2.0,
                top_p: 1.0,
                min_p: (-1.0_f32).exp(),
                ..settings
            },
        );
        assert_eq!(cdf.len, 2);
        assert_eq!(cdf.sums[..cdf.len], [1.0, 1.0 + (-0.5_f32).exp()]);
        for (peak, low, expected) in [(f32::MAX, -f32::MAX, (-2.0_f32).exp()), (0.0, -200.0, 1.0)] {
            let settings = SamplingOptions {
                temperature: f32::MAX,
                top_p: 1.0,
                min_p: 0.0,
                ..settings
            };
            let cdf = bounded_cdf(&row(&[peak, low]), settings);
            assert_eq!(cdf.len, 2);
            assert_eq!(cdf.sums[..cdf.len], [1.0, 1.0 + expected]);
        }
    }

    #[test]
    fn bounded_unit_temperature_reuses_mass_without_changing_either_filter() {
        let row = row(&[0.0, -1.0, -2.0, f32::MIN]);
        let min_p = (-1.0_f32).exp();
        for (top_p, min_p, count) in [(1.0, min_p, 2), (0.85, min_p, 2), (1.0, 0.0, 4)] {
            let cdf = bounded_cdf(
                &row,
                SamplingOptions {
                    temperature: 1.0,
                    top_p,
                    min_p,
                    ..SamplingOptions::default()
                },
            );
            let second = 1.0 + (-1.0_f32).exp();
            let third = second + (-2.0_f32).exp();
            assert_eq!(cdf.len, count);
            assert_eq!(&cdf.sums[..cdf.len], &[1.0, second, third, third][..count]);
        }
    }

    #[test]
    fn bounded_draw_keeps_strict_boundaries_and_skips_zero_weight_tail() {
        let candidates = row(&[0.0, -0.0, -200.0]);
        for temperature in [0.3, 1.0] {
            let cdf = bounded_cdf(
                &candidates,
                SamplingOptions {
                    temperature,
                    top_p: 1.0,
                    min_p: 0.0,
                    ..SamplingOptions::default()
                },
            );
            assert_eq!(cdf.rank(0.5_f32.next_down()), 0);
            assert_eq!(cdf.rank(0.5), 1);
            assert_eq!(cdf.rank(1.0 - DRAW_UNIT), 1);
            assert_eq!(cdf.rank(1.0), 1);
        }
    }

    #[test]
    fn bounded_nucleus_keeps_second_rank_at_exact_min_p() {
        let candidates = row(&[0.0, -4.0, -10.0]);
        let min_p = (-4.0_f32).exp();
        for (min_p, rank) in [(min_p, 1), (min_p.next_up(), 0)] {
            let cdf = bounded_cdf(
                &candidates,
                SamplingOptions {
                    temperature: 4.0,
                    top_p: 0.99,
                    min_p,
                    ..SamplingOptions::default()
                },
            );
            assert_eq!(cdf.rank(0.9), rank);
        }
    }

    fn scalar_filter(
        scores: &[f32],
        recent: &[u32],
        settings: SamplingOptions,
    ) -> (Vec<Candidate>, f64, bool) {
        let mut ranked = row(scores);
        for &id in recent {
            let count = recent.iter().filter(|&&other| id == other).count() as f32;
            let raw = scores[id as usize];
            let p = settings.penalties;
            let repeated = if raw >= 0.0 {
                raw / p.repeat
            } else {
                raw * p.repeat
            };
            let after_presence = repeated - p.presence;
            let frequency = p.frequency * count;
            let adjusted = if frequency.is_infinite() && after_presence.is_finite() {
                (-p.frequency).mul_add(count, after_presence)
            } else {
                after_presence - frequency
            };
            ranked[id as usize].score = adjusted.max(-f32::MAX);
        }
        ranked
            .sort_unstable_by(|a, b| b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id)));
        ranked.truncate(settings.top_k.map_or(scores.len(), NonZeroUsize::get));
        let peak = f64::from(ranked[0].score);
        let untempered = |c: &Candidate| (f64::from(c.score) - peak).exp();
        let budget = f64::from(settings.top_p) * ranked.iter().map(untempered).sum::<f64>();
        let mut sum = 0.0;
        let mut retained = 0;
        for c in &ranked {
            let weight = untempered(c);
            if weight < f64::from(settings.min_p) {
                break;
            }
            retained += 1;
            sum += weight;
            if settings.top_p != 1.0 && sum >= budget {
                break;
            }
        }
        ranked.truncate(retained);
        let id_order =
            settings.top_p == 1.0 && settings.top_k.is_none_or(|k| k.get() == scores.len());
        if id_order {
            ranked.sort_unstable_by_key(|c| c.id);
        }
        (ranked, peak, id_order)
    }

    fn check_wide_reference(
        scores: &[f32],
        settings: SamplingOptions,
        recent: &[u32],
        draws: &[u32],
    ) {
        let mut wide =
            WideSampler::new(SamplingPlan::new(Sampler::Sample(settings)).unwrap()).unwrap();
        let mut sorted = [0; WINDOW];
        if let Some(history) = wide.history.as_mut() {
            history.extend(recent);
        }
        let recent_sorted = sorted_recent(wide.history.as_ref(), &mut sorted);
        let WideScratch::Ranked(candidates) = &mut wide.scratch else {
            panic!("expected ranked wide scratch");
        };
        let expected_capacity = if wide.limit <= 4096 {
            2 * wide.limit
        } else {
            VOCAB_SIZE
        };
        assert_eq!(candidates.capacity(), expected_capacity);
        collect_rank_candidates(
            candidates,
            scores,
            recent_sorted,
            settings.penalties,
            wide.limit,
        )
        .unwrap();
        let (items, peak) = filter_ranked(candidates, wide.limit, settings);
        let (expected, reference_peak, id_order) = scalar_filter(scores, recent, settings);
        assert!(!id_order);
        assert_eq!(peak, reference_peak);
        assert_eq!(items.len(), expected.len());
        let mut actual_ids: Vec<_> = items.iter().map(|c| c.id).collect();
        let mut expected_ids: Vec<_> = expected.iter().map(|c| c.id).collect();
        actual_ids.sort_unstable();
        expected_ids.sort_unstable();
        assert_eq!(actual_ids, expected_ids);
        let temp = f64::from(settings.temperature);
        let mut sum = 0.0;
        let cumulative: Vec<_> = expected
            .iter()
            .map(|c| {
                sum += ((f64::from(c.score) - peak) / temp).exp();
                sum
            })
            .collect();
        let mut compared = 0;
        for &draw in draws {
            let unit = f64::from(draw) / 16_777_216.0;
            let target = unit * sum;
            let index = cumulative.partition_point(|&cdf| cdf <= target);
            if index < expected.len()
                && cumulative
                    .get(index.wrapping_sub(1))
                    .is_none_or(|&prev| target - prev > 1e-9)
                && cumulative[index] - target > 1e-9
            {
                assert_eq!(wide_draw(items, peak, temp, unit), expected[index].id);
                compared += 1;
            }
        }
        assert!(compared > 0);
    }

    #[test]
    fn wide_uniform_ranked_draw_respects_ties_penalties_and_late_outliers() {
        let last = (VOCAB_SIZE - 1) as u32;
        let recent = [0, last, 0];
        let penalties = RepetitionPenalties {
            presence: 1.0,
            frequency: 0.5,
            repeat: 2.0,
        };
        let mut scores = vec![-0.0; VOCAB_SIZE];
        scores[0] = 4.0;
        scores[last as usize] = 3.0;
        for (top_k, top_p, count) in [
            (NonZeroUsize::new(22), 0.5, 11), // Exact inclusive boundary.
            (NonZeroUsize::new(21), 0.5, 11), // First integer above the boundary.
            (NonZeroUsize::new(21), 1.0, 21),
            (None, 0.25, VOCAB_SIZE / 4),
        ] {
            let settings = SamplingOptions {
                top_k,
                top_p,
                min_p: 1.0,
                penalties,
                ..SamplingOptions::default()
            };
            let mut wide =
                WideSampler::new(SamplingPlan::new(Sampler::Sample(settings)).unwrap()).unwrap();
            wide.history.as_mut().unwrap().extend(&recent);
            // Draws over the retained lowest IDs give a unit-spaced CDF.
            for index in 0..16 {
                let target = f64::from(uniform(73, index)) * count as f64;
                let expected = (0..count).find(|&id| (id + 1) as f64 > target).unwrap();
                assert_eq!(wide.select(&scores, 73, index).unwrap(), expected as u32);
            }
            // An unpenalized maximum beyond top-k's leading IDs must win.
            let outlier = last as usize - 1;
            scores[outlier] = 16.0;
            assert_eq!(wide.select(&scores, 73, 0).unwrap(), outlier as u32);
            scores[outlier] = 0.0;
            // Neither an untouched raw score nor a penalized one may
            // bypass validation, even if it is outside the nucleus.
            for id in [outlier, last as usize] {
                let old = std::mem::replace(&mut scores[id], f32::NEG_INFINITY);
                assert!(matches!(
                    wide.select(&scores, 73, 0),
                    Err(Error::NonFiniteLogits)
                ));
                scores[id] = old;
            }
        }
    }

    #[test]
    fn wide_partition_matches_independent_sort_and_cdf() {
        let mut scores = vec![-100.0; VOCAB_SIZE];
        for (i, score) in scores.iter_mut().take(397).enumerate() {
            *score = -((i * 431 % 193) as f32) * 0.011;
        }
        let edge = f64::from(0.8_f32).ln() as f32;
        scores[397..400].copy_from_slice(&[edge.next_down(), edge, edge.next_up()]);
        let recent = [0, 33, 33, 79, 90, 90, 179];
        let draws: [u32; 61] = std::array::from_fn(|i| (i as u32 * 277_911 + 53_831) % (1 << 24));
        for (k, p, min_p) in [
            (21, 0.93, 0.12),
            (211, 0.79, 0.12),
            (211, 0.79, 0.0),
            (1024, 0.98, 0.8),
            (1024, 1.0, 0.8),
        ] {
            check_wide_reference(
                &scores,
                SamplingOptions {
                    temperature: 1.25,
                    top_k: NonZeroUsize::new(k),
                    top_p: p,
                    min_p,
                    penalties: RepetitionPenalties {
                        presence: 0.3,
                        frequency: 0.1,
                        repeat: 1.5,
                    },
                },
                &recent,
                &draws,
            );
        }
        let neutral = RepetitionPenalties::default();
        let ties: Vec<_> = (0..VOCAB_SIZE)
            .map(|i| if i % 2 == 0 { 0.0 } else { -0.0 })
            .collect();
        let sparse_draws = [53_831, 3_141_593, 12_345_678];
        for k in [NonZeroUsize::new(21), NonZeroUsize::new(VOCAB_SIZE), None] {
            check_wide_reference(
                &ties,
                SamplingOptions {
                    temperature: f32::MIN_POSITIVE,
                    top_k: k,
                    top_p: 0.5,
                    min_p: 1.0,
                    penalties: neutral,
                },
                &[],
                &sparse_draws,
            );
        }
    }

    #[test]
    fn cold_ranked_draw_matches_reference_when_most_weights_underflow() {
        let temperature = f32::MIN_POSITIVE;
        let mut scores = vec![-1.0; VOCAB_SIZE];
        for (id, exponent) in [
            (47, -1.0),
            (489, 0.0),
            (581, -746.0),
            (671, -745.0),
            (879, -0.5),
        ] {
            scores[id] = exponent * temperature;
        }
        check_wide_reference(
            &scores,
            SamplingOptions {
                temperature,
                top_k: NonZeroUsize::new(1024),
                top_p: 1.0,
                min_p: 0.0,
                penalties: RepetitionPenalties::default(),
            },
            &[],
            &[53_831, 3_141_593, 12_345_678, 16_000_000],
        );
    }

    #[test]
    fn ranked_draw_accounts_for_the_combined_mass_of_small_weights() {
        const LAST: f64 = 1.0 - 1.0 / 16_777_216.0;
        let mut scores = [-22.0_f32; 1025];
        scores[1024] = 0.0; // Put the only peak in the partial group.
        assert_eq!(wide_draw(&mut row(&scores), 0.0, 1.0, 0.5), 1024);

        // Each loser is lighter than the spacing between draws, but
        // their sum lets the last draw fall outside the peak.
        let mass = (-22.0_f64).exp();
        let target = LAST * (1.0 + 1024.0 * mass);
        let expected = ((target - 1.0) / mass).floor() as u32;
        assert_eq!(wide_draw(&mut row(&scores), 0.0, 1.0, LAST), expected);

        // Past the stricter bound the same draw must still pick the peak,
        // even when other weights are positive and normal.
        scores[..1024].fill(-32.0);
        assert_eq!(wide_draw(&mut row(&scores), 0.0, 1.0, LAST), 1024);

        // Signed zeros tie and the draw can select either of them.
        scores[0] = -0.0;
        assert_eq!(wide_draw(&mut row(&scores), 0.0, 1.0, 0.25), 0);
        assert_eq!(wide_draw(&mut row(&scores), 0.0, 1.0, 0.75), 1024);
    }

    #[test]
    fn buffered_top_k_keeps_the_right_ids_with_penalties_at_both_ends() {
        let k = 21;
        let mut scores = vec![0.0; VOCAB_SIZE];
        // Leaders lie in the last k IDs, straddling the tail read boundary.
        for (i, score) in scores.iter_mut().rev().take(k + 3).enumerate() {
            *score = 1.0 - i as f32 * 0.03125;
        }
        scores[0] = 1.0;
        scores[1] = 1.0;
        let last = (VOCAB_SIZE - 1) as u32;
        let settings = SamplingOptions {
            top_k: NonZeroUsize::new(k),
            top_p: 1.0,
            min_p: 0.0,
            penalties: RepetitionPenalties {
                frequency: 0.25,
                ..RepetitionPenalties::default()
            },
            ..SamplingOptions::default()
        };
        check_wide_reference(
            &scores,
            settings,
            &[0, 0, last - k as u32, last, last],
            &[63_281, 3_983_189, 12_345_678],
        );
    }

    #[cfg(feature = "vulkan")]
    #[test]
    fn sparse_rank_keeps_penalized_seeds_and_checks_every_raw_score() {
        const LEN: usize = 259;
        let recent = [0, 0, 1, 64, 64, 238, 239, 258, 258];
        let penalties = RepetitionPenalties {
            presence: f32::from_bits(1),
            frequency: f32::from_bits(2),
            repeat: 1.0,
        };
        for make_score in [
            |i: usize| if i % 2 == 0 { 0.0 } else { -0.0 },
            |i: usize| f32::from_bits(i as u32),
            |_: usize| -f32::MAX,
        ] {
            let scores = std::array::from_fn::<_, LEN, _>(make_score);
            for k in [1, 7, TOP] {
                let settings = SamplingOptions {
                    top_k: NonZeroUsize::new(k),
                    top_p: 1.0,
                    min_p: 0.0,
                    penalties,
                    ..SamplingOptions::default()
                };
                let (expected, _, _) = scalar_filter(&scores, &recent, settings);
                let actual = sparse_rank::<TOP>(&scores, &recent, penalties, k);
                let key = |c: &Candidate| (c.id, c.score.to_bits());
                assert!(
                    actual.checked().unwrap()[..k]
                        .iter()
                        .map(key)
                        .eq(expected.iter().map(key))
                );
            }
        }
        for id in [0, 38, 64, LEN - 1] {
            for nonfinite in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
                let mut scores = [-1.0; LEN];
                scores[LEN - TOP..].fill(1.0);
                scores[id] = nonfinite;
                assert!(matches!(
                    sparse_rank::<TOP>(&scores, &recent, penalties, TOP).checked(),
                    Err(Error::NonFiniteLogits)
                ));
            }
        }
    }

    #[test]
    fn unbounded_draw_matches_id_order_reference_with_and_without_min_p() {
        let neutral = RepetitionPenalties::default();
        let mut scores = vec![-100.0; VOCAB_SIZE];
        for (i, score) in scores.iter_mut().take(397).enumerate() {
            *score = -((i * 431 % 193) as f32) * 0.011;
        }
        let recent = [
            0,
            33,
            33,
            79,
            90,
            90,
            179,
            255,
            256,
            256,
            257,
            (VOCAB_SIZE - 1) as u32,
        ];
        for (temperature, min_p, top_k, penalties) in [
            (0.3, 0.0, None, neutral),
            (
                1.0,
                0.5,
                NonZeroUsize::new(VOCAB_SIZE),
                RepetitionPenalties {
                    presence: 0.3,
                    frequency: 0.1,
                    repeat: 1.5,
                },
            ),
            (0.55, 0.3, None, neutral),
            (f32::MAX, 0.0, None, neutral),
        ] {
            if temperature == f32::MAX {
                scores.fill(-f32::MAX);
                scores[VOCAB_SIZE / 2] = f32::MAX;
            }
            let settings = SamplingOptions {
                temperature,
                min_p,
                top_k,
                top_p: 1.0,
                penalties,
            };
            let (expected, peak, id_order) = scalar_filter(&scores, &recent, settings);
            assert!(id_order);
            let mut total = 0.0;
            let cumulative: Vec<_> = expected
                .iter()
                .map(|c| {
                    total += ((f64::from(c.score) - peak) / f64::from(temperature)).exp();
                    total
                })
                .collect();
            let mut wide =
                WideSampler::new(SamplingPlan::new(Sampler::Sample(settings)).unwrap()).unwrap();
            if let Some(history) = &mut wide.history {
                history.extend(&recent);
            }
            for index in 0..4 {
                let target = f64::from(uniform(0, index)) * total;
                let rank = cumulative.partition_point(|&cdf| cdf <= target);
                assert_eq!(wide.select(&scores, 0, index).unwrap(), expected[rank].id);
            }
            let WideScratch::IdOrder(totals) = &wide.scratch else {
                panic!("expected ID-order scratch");
            };
            assert_eq!(totals.capacity() * size_of::<f64>(), 7_760);
        }
    }

    fn check_id_order_draw(
        scores: &[f32],
        settings: SamplingOptions,
        cumulative: &[f64],
        draw: f64,
    ) {
        let mut totals = Vec::with_capacity(scores.len().div_ceil(CDF_BLOCK));
        let chosen = select_id_order(scores, &[], settings, &mut totals, draw).unwrap();
        let target = cumulative.last().unwrap() * draw;
        assert_eq!(
            chosen as usize,
            cumulative.partition_point(|&value| value <= target)
        );
        for (&total, block) in totals.iter().zip(cumulative.chunks(CDF_BLOCK)) {
            assert_eq!(total.to_bits(), block.last().unwrap().to_bits());
        }
    }

    #[test]
    fn id_order_draw_skips_zero_mass_blocks_before_and_at_a_boundary() {
        let mut values = [-4.0; 3 * CDF_BLOCK + 1];
        values[CDF_BLOCK] = 0.0;
        values[3 * CDF_BLOCK] = 0.0;
        let settings = SamplingOptions {
            temperature: 1.0,
            min_p: 1.0,
            ..SamplingOptions::default()
        };
        let mut expected = [0.0; 3 * CDF_BLOCK + 1];
        expected[CDF_BLOCK..].fill(1.0);
        expected[3 * CDF_BLOCK] = 2.0;
        for draw in [0.0, 0.5, 1.0 - 1.0 / 16_777_216.0] {
            check_id_order_draw(&values, settings, &expected, draw);
        }
    }

    #[test]
    fn id_order_peak_respects_every_lane_and_the_remainder() {
        let settings = SamplingOptions {
            temperature: 0.3,
            min_p: 0.5,
            ..SamplingOptions::default()
        };
        for peak in 0..17 {
            let mut values = [-32.0; 17];
            values[peak] = -1.0;
            let mut expected = [0.0; 17];
            expected[peak..].fill(1.0);
            check_id_order_draw(&values, settings, &expected, 0.5);
        }
    }

    #[test]
    fn unfiltered_cdf_preserves_subnormals_before_unit_mass_and_draws_after_it() {
        for temperature in [0.015625_f32, 1.0, 16.0] {
            let temp = f64::from(temperature);
            let values = [
                -1000.0, -746.0, -745.0, -700.0, -100.0, -38.0, -37.0, 0.0, -746.0, -38.0, -37.0,
                -36.5, -2.0, 0.0, -746.0, -38.0, -1.0,
            ]
            .map(|gap| gap * temperature);
            let mut sum = 0.0;
            let expected = values.map(|score| {
                sum += (f64::from(score) / temp).exp();
                sum
            });
            let settings = SamplingOptions {
                temperature,
                min_p: 0.0,
                ..SamplingOptions::default()
            };
            for draw in [0.0, 0.25, 0.75] {
                check_id_order_draw(&values, settings, &expected, draw);
            }
        }
    }

    #[test]
    fn unfiltered_id_order_preserves_signed_zero_and_subnormal_gaps() {
        let half_normal = f32::from_bits(0x0040_0000);
        let settings = SamplingOptions {
            temperature: f32::MIN_POSITIVE,
            min_p: 0.0,
            top_p: 1.0,
            ..SamplingOptions::default()
        };
        for [a, b, c, tail] in [
            [-0.0, 0.0, -half_normal, half_normal],
            [
                -3.0 * half_normal,
                -half_normal,
                -4.0 * half_normal,
                -2.0 * half_normal,
            ],
        ] {
            let mut row = [c; RANK_LANES + 1];
            row[..2].copy_from_slice(&[a, b]);
            row[RANK_LANES] = tail;
            let peak = f64::from(b.max(tail));
            let mut total = 0.0;
            let expected = row.map(|score| {
                total += ((f64::from(score) - peak) / f64::from(settings.temperature)).exp();
                total
            });
            for draw in [0.0, 0.25, 0.75, 1.0 - f64::from(DRAW_UNIT)] {
                check_id_order_draw(&row, settings, &expected, draw);
            }
        }
    }

    #[test]
    fn id_order_uniform_draw_uses_adjusted_ties_and_strict_boundaries() {
        let mut row = [0.0; 2 * CDF_BLOCK];
        row[0] = -0.0;
        row[CDF_BLOCK] = 4.0;
        let recent = [CDF_BLOCK as u32; 2];
        let settings = SamplingOptions {
            temperature: 0.3,
            top_p: 1.0,
            min_p: 0.0,
            penalties: RepetitionPenalties {
                presence: 1.0,
                frequency: 0.5,
                repeat: 2.0,
            },
            ..SamplingOptions::default()
        };
        let unit = f64::from(DRAW_UNIT);
        let mut totals = Vec::new();
        for min_p in [0.0, 0.05, 1.0] {
            let settings = SamplingOptions { min_p, ..settings };
            for (draw, id) in [
                (0.0, 0),
                (0.5 - unit, CDF_BLOCK - 1),
                (0.5, CDF_BLOCK),
                (1.0 - unit, row.len() - 1),
            ] {
                assert_eq!(
                    select_id_order(&row, &recent, settings, &mut totals, draw).unwrap() as usize,
                    id
                );
            }
            // Nonfinite raw scores must still fail, both inside and outside history.
            for id in [CDF_BLOCK, row.len() - 1] {
                let saved = std::mem::replace(&mut row[id], f32::NAN);
                assert!(matches!(
                    select_id_order(&row, &recent, settings, &mut totals, 0.5),
                    Err(Error::NonFiniteLogits)
                ));
                row[id] = saved;
            }
        }
    }

    #[test]
    fn min_p_validation_resumes_after_a_tied_prefix_with_penalties() {
        let mut row = [0.0; 2 * CDF_BLOCK];
        let rejected = CDF_BLOCK - 1;
        row[17] = 2.0;
        row[rejected] = 1.0;
        // ID 17 adjusts to the tied score, while the later hit falls below it.
        let recent = [17, rejected as u32];
        let settings = SamplingOptions {
            min_p: 1.0,
            top_p: 1.0,
            penalties: RepetitionPenalties {
                presence: 2.0,
                ..RepetitionPenalties::default()
            },
            ..SamplingOptions::default()
        };
        let mut totals = Vec::new();
        assert_eq!(
            select_id_order(&row, &recent, settings, &mut totals, 0.5).unwrap(),
            CDF_BLOCK as u32
        );
        // If the remaining scores are all lower, the prefix still supplies
        // the peak for filtering.
        row[rejected + 1..].fill(-1.0);
        assert_eq!(
            select_id_order(&row, &recent, settings, &mut totals, 0.5).unwrap(),
            (rejected / 2) as u32
        );
    }

    #[test]
    fn dense_unfiltered_cdf_matches_division_at_power_of_two_temperatures() {
        for temperature in [
            f32::MIN_POSITIVE,
            0.25,
            1.0,
            4.0,
            f32::from_bits(0x7f00_0000),
        ] {
            let row: [f32; 2 * CDF_BLOCK + 17] =
                std::array::from_fn(|i| ((i * 197 % 263) as f32 / 128.0 - 1.0) * temperature);
            let peak = f64::from(row.iter().copied().reduce(f32::max).unwrap());
            let mut sum = 0.0;
            let expected = row.map(|score| {
                sum += ((f64::from(score) - peak) / f64::from(temperature)).exp();
                sum
            });
            let settings = SamplingOptions {
                temperature,
                top_p: 1.0,
                min_p: 0.0,
                ..SamplingOptions::default()
            };
            for draw in [0.0, 0.25, 0.5, 1.0 - f64::from(DRAW_UNIT)] {
                check_id_order_draw(&row, settings, &expected, draw);
            }
        }
    }

    #[test]
    fn sparse_unfiltered_cdf_matches_serial_at_group_and_block_boundaries() {
        for temperature in [0.125_f32, 1.0, 16.0] {
            let temp = f64::from(temperature);
            for peak_at in [31, 32, CDF_BLOCK - 1, CDF_BLOCK + 1] {
                let mut row = [-1_000.0 * temperature; CDF_BLOCK + 3];
                row[15] = -746.0 * temperature;
                row[16] = -745.0 * temperature;
                row[17] = -44.0 * temperature;
                row[48] = -82.0 * temperature;
                row[49] = -80.0 * temperature;
                row[peak_at] = 0.0;
                row[peak_at + 1] = -36.5 * temperature;
                let mut sum = 0.0;
                let expected = row.map(|score| {
                    sum += (f64::from(score) / temp).exp();
                    sum
                });
                let settings = SamplingOptions {
                    temperature,
                    min_p: 0.0,
                    ..SamplingOptions::default()
                };
                for draw in [0.0, 0.5] {
                    check_id_order_draw(&row, settings, &expected, draw);
                }
            }
        }
    }

    #[test]
    fn ranked_min_p_preserves_rounded_boundaries_and_candidate_order() {
        for min_p in [f32::MIN_POSITIVE, 0.05, 0.75, 1.0] {
            let min = f64::from(min_p);
            for peak in [-f32::MAX, -1.0, -0.0, 1.0, f32::MAX] {
                let edge = (f64::from(peak) + min.ln()) as f32;
                for grouped in [false, true] {
                    let mut scores = [edge; RANK_LANES * 12 + 3];
                    if grouped {
                        scores[..5 * RANK_LANES].fill(-f32::MAX);
                        scores[5 * RANK_LANES..10 * RANK_LANES].fill(peak);
                    }
                    scores[RANK_LANES - 1] = edge.next_down().max(-f32::MAX);
                    scores[RANK_LANES] = edge.next_up().min(peak);
                    scores[RANK_LANES + 1] = peak;
                    *scores.last_mut().unwrap() = edge.next_down().max(-f32::MAX);
                    let expected = scores.iter().enumerate().filter_map(|(i, &score)| {
                        ((f64::from(score) - f64::from(peak)).exp() >= min).then_some(i as u32)
                    });
                    let mut candidates = row(&scores);
                    let (result, _) = filter_ranked(
                        &mut candidates,
                        scores.len(),
                        SamplingOptions {
                            top_p: 1.0,
                            min_p,
                            ..SamplingOptions::default()
                        },
                    );
                    assert!(
                        result.iter().map(|c| c.id).eq(expected),
                        "peak={peak}, min_p={min_p}, runs={grouped}"
                    );
                }
            }
        }
    }

    #[test]
    fn id_order_cdf_preserves_mass_near_the_min_p_boundary() {
        for min_p in [f32::MIN_POSITIVE, 0.05, 0.5, 1.0] {
            // Threshold neighbors across groups, interior peaks, and a partial block.
            let score = f64::from(min_p).ln() as f32;
            let mut original = [-f32::MAX; 2 * CDF_BLOCK + 17];
            original[15] = score.next_down();
            original[16] = score.next_up().min(0.0);
            original[53] = 0.0;
            original[174] = score;
            original[CDF_BLOCK] = score.next_up().min(0.0);
            original[363] = 0.0;
            original[432] = score - 8.0;
            original[2 * CDF_BLOCK + 16] = score;
            for temperature in [0.3_f32, 1.0, f32::MAX] {
                let min = f64::from(min_p);
                let temp = f64::from(temperature);
                let mut total = 0.0;
                let expected = original.map(|score| {
                    let delta = f64::from(score);
                    if delta.exp() >= min {
                        total += (delta / temp).exp();
                    }
                    total
                });
                let settings = SamplingOptions {
                    temperature,
                    min_p,
                    ..SamplingOptions::default()
                };
                for draw in [0.0, 0.19, 0.5, 0.95] {
                    check_id_order_draw(&original, settings, &expected, draw);
                }
            }
        }
    }

    #[test]
    fn id_order_rejects_nonfinite_scores_before_penalties_can_clamp_them() {
        let settings = SamplingOptions {
            penalties: RepetitionPenalties {
                repeat: 2.0,
                ..RepetitionPenalties::default()
            },
            ..SamplingOptions::default()
        };
        let mut scores = [0.0; CDF_BLOCK + 1];
        for (id, recent) in [
            (0, &[0][..]),
            (CDF_BLOCK - 1, &[][..]),
            (CDF_BLOCK, &[][..]),
        ] {
            for invalid in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
                scores[id] = invalid;
                for min_p in [0.0, settings.min_p] {
                    let settings = SamplingOptions { min_p, ..settings };
                    assert!(matches!(
                        select_id_order(&scores, recent, settings, &mut Vec::new(), 0.0),
                        Err(Error::NonFiniteLogits)
                    ));
                }
            }
            scores[id] = 0.0;
        }
    }

    #[test]
    fn sparse_nucleus_counts_rejected_min_p_mass_in_its_budget() {
        let mut scores = [-52.0; 257];
        scores[17] = 0.2_f32.ln();
        scores[91] = 0.0;
        scores[144] = 0.2_f32.ln();
        scores[201] = 0.65_f32.ln();
        scores[256] = 0.2_f32.ln();
        let settings = SamplingOptions {
            top_k: None,
            top_p: 0.5,
            min_p: 0.5,
            ..SamplingOptions::default()
        };
        let mut candidates = row(&scores);
        let (retained, _) = filter_ranked(&mut candidates, scores.len(), settings);
        // The budget is 1.125, not 0.825: min-p rejects still matter
        // when their weights are large enough to affect the denominator.
        assert!(retained.iter().map(|item| item.id).eq([91, 201]));
    }

    #[test]
    fn rounded_draw_stays_at_the_partition_boundary_and_avoids_zero_mass() {
        // The partition can add tiny weights together before adding the peak.
        // After sorting the leaf, each tiny addition to 1 rounds away.
        let mut items = row(&[0.0; 34]);
        items.rotate_left(1);
        for (pivot_mass, expected_id) in [(2.0_f64.powi(-55), 17), (0.0, 16)] {
            let mut items = items.clone();
            let mass = |candidate: Candidate| match candidate.id {
                0 => 1.0,
                1..=16 => 2.0_f64.powi(-54),
                _ => pivot_mass,
            };
            let boundary = weighted_boundary::<false>(&mut items, 1.0, mass).unwrap();
            assert_eq!(items[boundary].id, expected_id);
        }
    }

    #[test]
    fn wide_exact_boundaries_and_last_positive_fallback() {
        for (budget, nucleus_id, draw_id) in [
            (64.0_f64.next_down(), 63, 63),
            (64.0, 63, 64),
            (64.0_f64.next_up(), 64, 64),
        ] {
            let mut items = row(&[0.0; 256]);
            items.reverse();
            let boundary = weighted_boundary::<true>(&mut items, budget, |_| 1.0).unwrap();
            assert_eq!(items[boundary].id, nucleus_id);
            assert_eq!(wide_draw(&mut items, 0.0, 1.0, budget / 256.0), draw_id);
        }
        let mut items = row(&[0.0, -1.0, -1_000.0]);
        assert_eq!(wide_draw(&mut items, 0.0, 1.0, 1.0), 1);
    }

    #[test]
    fn unit_nucleus_budget_keeps_only_the_lowest_id_peak() {
        let dense = row(&[0.0; 64]);
        let mut sparse = row(&[-52.0; 256]);
        sparse[59].score = 0.0;
        sparse[7].score = -0.0;
        for (items, boundary, expected) in [(dense, 1.0_f32 / 64.0, [0, 1]), (sparse, 0.5, [7, 59])]
        {
            for min_p in [0.0, 0.5] {
                for (top_p, count) in [(boundary, 1), (boundary.next_up(), 2)] {
                    let mut unordered = items.clone();
                    unordered.reverse();
                    let limit = unordered.len();
                    let (retained, _) = filter_ranked(
                        &mut unordered,
                        limit,
                        SamplingOptions {
                            top_p,
                            min_p,
                            ..SamplingOptions::default()
                        },
                    );
                    let mut ids: Vec<_> = retained.iter().map(|c| c.id).collect();
                    ids.sort_unstable();
                    assert_eq!(ids, expected[..count]);
                }
            }
        }
    }

    #[test]
    fn materialized_rank_entries_preserve_ids_and_raw_score_bits() {
        const LEN: usize = 4 * INGEST_GROUP + 3;
        let mut scores = std::array::from_fn::<_, LEN, _>(|i| match i % 7 {
            0 => -0.0,
            1 => 0.0,
            2 => f32::MAX,
            3 => -f32::MAX,
            4 => f32::from_bits(0x8000_0001),
            _ => i as f32 / 64.0,
        });
        let mut candidates = Vec::with_capacity(LEN);
        let penalties = RepetitionPenalties::default();
        // Exercise each lane of both 128-bit halves, then the scalar tail.
        for id in (0..INGEST_GROUP).chain(LEN - 3..LEN) {
            let original = scores[id];
            for invalid in [
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::from_bits(0xff80_0001),
            ] {
                scores[id] = invalid;
                assert!(matches!(
                    ingest_ranked_row(&mut candidates, &scores, &[], penalties),
                    Err(Error::NonFiniteLogits)
                ));
            }
            scores[id] = original;
        }
        ingest_ranked_row(&mut candidates, &scores, &[], penalties).unwrap();
        assert!(
            candidates
                .iter()
                .map(|c| (c.id, c.score.to_bits()))
                .eq(scores
                    .iter()
                    .enumerate()
                    .map(|(i, score)| (i as u32, score.to_bits())))
        );
    }

    #[test]
    fn wide_sampling_recovers_after_rejecting_nonfinite_logits() {
        for (top_k, top_p) in [
            (NonZeroUsize::new(21), 0.5),
            (NonZeroUsize::new(10_240), 0.5),
            (None, 1.0),
        ] {
            let plan = SamplingPlan::new(Sampler::Sample(SamplingOptions {
                top_k,
                top_p,
                min_p: 1.0,
                penalties: RepetitionPenalties {
                    presence: 1.5,
                    ..RepetitionPenalties::default()
                },
                ..SamplingOptions::default()
            }))
            .unwrap();
            let mut wide = WideSampler::new(plan).unwrap();
            let mut scores = vec![0.0; VOCAB_SIZE];
            scores[1] = 1.0;
            scores[2] = 2.0;
            assert_eq!(wide.select(&scores, 0, 0).unwrap(), 2);
            wide.history.as_mut().unwrap().push(2);
            for (id, invalid) in [
                (0, f32::NAN),
                (2, f32::NEG_INFINITY),
                // A nonfinite raw loser must still fail inside a skipped
                // region, including at SIMD and scalar-region boundaries.
                (255, f32::NEG_INFINITY),
                (256, f32::NAN),
                (VOCAB_SIZE / 2, f32::INFINITY),
                (VOCAB_SIZE - 22, f32::NEG_INFINITY),
                (VOCAB_SIZE - 1, f32::NEG_INFINITY),
            ] {
                let valid = std::mem::replace(&mut scores[id], invalid);
                assert!(matches!(
                    wide.select(&scores, 0, 0),
                    Err(Error::NonFiniteLogits)
                ));
                scores[id] = valid;
                assert_eq!(wide.select(&scores, 0, 0).unwrap(), 1);
            }
        }
    }
}
