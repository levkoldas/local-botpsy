use std::fmt;
use std::num::NonZeroUsize;
use std::path::Path;

use botpsy::chat::{AssistantMessage, ChatMessage, Thinking};
use botpsy::{
    Backend, BackendInfo, EncodeMode, Error, Generation, Model, RepetitionPenalties, Sampler,
    SamplingOptions, SessionOptions, Stop, VOCAB_SIZE, lab,
};

use super::{Result, compare_partition, same_finite_logit_bits};

const CANARY: u32 = u32::MAX;
const EOS: [u32; 2] = [248_044, 248_046];
const STEPS: usize = 3;
// Random123's Philox4x32-10 all-zero key/counter known-answer vector. The
// short scripts stay in this block, so the oracle need not reimplement Philox.
const PHILOX_ZERO: [u32; 4] = [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8];

fn check(ok: bool, message: fmt::Arguments<'_>) -> Result {
    if !ok {
        return Err(message.to_string().into());
    }
    Ok(())
}

struct Decision {
    id: u32,
    retained: usize,
    rank_gap: Option<f64>,
    k_gap: Option<f64>,
    min_p_gap: Option<f64>,
    nucleus_gap: Option<f64>,
    draw_gap: Option<f64>,
}

// Sort and scan rather than sharing either production selector. Penalties
// round in F32 by contract; all probability calculations here use F64.
fn scalar(raw: &[f32], prefix: &[u32], settings: SamplingOptions, draw: f64) -> Result<Decision> {
    if raw.is_empty() || raw.iter().any(|score| !score.is_finite()) {
        return Err("scalar sampler requires a nonempty, finite logit row".into());
    }
    let RepetitionPenalties {
        presence,
        frequency,
        repeat,
    } = settings.penalties;
    let mut counts = vec![0u8; raw.len()];
    for &id in prefix.iter().rev().take(64) {
        counts[id as usize] += 1;
    }
    let mut ranked: Vec<_> = raw
        .iter()
        .zip(counts)
        .enumerate()
        .map(|(id, (&raw_score, count))| {
            let mut score = raw_score;
            if count != 0 {
                if repeat != 1.0 {
                    if score > 0.0 {
                        score /= repeat;
                    } else if score < 0.0 {
                        score *= repeat;
                    }
                }
                if presence != 0.0 {
                    score -= presence;
                }
                if frequency != 0.0 {
                    score -= frequency * f32::from(count);
                }
                score = score.max(-f32::MAX);
            }
            (id as u32, f64::from(score))
        })
        .collect();
    ranked.sort_unstable_by(|(a_id, a), (b_id, b)| {
        b.partial_cmp(a).unwrap().then_with(|| a_id.cmp(b_id))
    });
    let (peak_id, peak) = ranked[0];
    let limit = if settings.temperature == 0.0 {
        1
    } else {
        settings.top_k.map_or(raw.len(), NonZeroUsize::get)
    };
    let k = limit.min(raw.len());
    let mut decision = Decision {
        id: peak_id,
        retained: 1,
        rank_gap: ranked.get(1).map(|&(_, next)| peak - next),
        k_gap: ranked.get(k).map(|&(_, next)| ranked[k - 1].1 - next),
        min_p_gap: None,
        nucleus_gap: None,
        draw_gap: None,
    };
    if k == 1 {
        return Ok(decision);
    }
    ranked.truncate(k);
    let mass = |score: f64| (score - peak).exp();
    let min_p = f64::from(settings.min_p);
    let top_p = f64::from(settings.top_p);
    let total: f64 = ranked.iter().map(|&(_, score)| mass(score)).sum();
    if min_p != 0.0 {
        decision.min_p_gap = ranked
            .iter()
            .map(|&(_, score)| (mass(score) - min_p).abs())
            .reduce(f64::min);
    }
    let mut cumulative = 0.0;
    decision.retained = 0;
    for &(_, score) in &ranked {
        let weight = mass(score);
        if min_p != 0.0 && weight < min_p {
            break;
        }
        let previous = cumulative;
        cumulative += weight;
        decision.retained += 1;
        if top_p < 1.0 && cumulative >= top_p * total {
            decision.nucleus_gap = Some((top_p - previous / total).min(cumulative / total - top_p));
            break;
        }
    }
    if top_p < 1.0 && decision.nucleus_gap.is_none() {
        decision.nucleus_gap = Some(top_p - cumulative / total);
    }
    ranked.truncate(decision.retained);
    if ranked.len() == 1 {
        return Ok(decision);
    }
    // The wide full-vocabulary path with nucleus disabled uses an ID-order CDF.
    if top_p == 1.0 && k == raw.len() && settings.top_k.is_none_or(|k| k.get() > 20) {
        ranked.sort_unstable_by_key(|&(id, _)| id);
    }
    let temperature = f64::from(settings.temperature);
    let weight = |score: f64| ((score - peak) / temperature).exp();
    let total: f64 = ranked.iter().map(|&(_, score)| weight(score)).sum();
    let target = draw * total;
    let mut cumulative = 0.0;
    for (id, score) in ranked {
        let previous = cumulative;
        let weight = weight(score);
        if weight > 0.0 {
            decision.id = id;
        }
        cumulative += weight;
        if cumulative > target {
            decision.draw_gap = Some((target - previous).min(cumulative - target) / total);
            return Ok(decision);
        }
    }
    Ok(decision)
}

fn expected(
    label: &str,
    raw: &[f32],
    prefix: &[u32],
    settings: SamplingOptions,
    index: usize,
) -> Result<u32> {
    let draw = f64::from(PHILOX_ZERO[index] >> 8) / 16_777_216.0;
    let d = scalar(raw, prefix, settings, draw)?;
    eprintln!(
        "{label}, len {}, draw {index} ({draw:.6}): expected {}, retained {}, margins \
         rank={:?} top-k={:?} min-p={:?} nucleus={:?} CDF={:?}",
        prefix.len(),
        d.id,
        d.retained,
        d.rank_gap,
        d.k_gap,
        d.min_p_gap,
        d.nucleus_gap,
        d.draw_gap,
    );
    Ok(d.id)
}

fn selected(label: &str, actual: u32, expected: u32) -> Result {
    check(
        actual == expected,
        format_args!("{label}: selected {actual}, expected {expected}"),
    )
}

fn unchanged(label: &str, result: Generation, stop: Stop, output: &[u32]) -> Result {
    check(
        result == (Generation { written: 0, stop }) && output.iter().all(|&id| id == CANARY),
        format_args!("{label}: terminal generation was {result:?} with output {output:?}"),
    )
}

fn options(context_len: usize, settings: SamplingOptions) -> SessionOptions {
    SessionOptions {
        context_len,
        seed: 0,
        sampler: Sampler::Sample(settings),
    }
}

fn replay(
    model: &Model,
    label: &str,
    prompt: &[u32],
    settings: SamplingOptions,
    raw: &mut [f32],
    other: &mut [f32],
) -> Result {
    let capacity = prompt.len() + STEPS;
    let mut session = model.new_session(options(capacity, settings))?;
    session.append(prompt)?;
    let mut bulk = [CANARY; STEPS + 2];
    let whole = session.generate(&mut bulk)?;
    check(
        (1..=STEPS).contains(&whole.written)
            && bulk[whole.written..].iter().all(|&id| id == CANARY)
            && session.len() == prompt.len() + whole.written
            && !bulk[..whole.written - 1].iter().any(|id| EOS.contains(id))
            && if EOS.contains(&bulk[whole.written - 1]) {
                whole.stop == Stop::EndOfSequence
            } else {
                whole.written == STEPS && whole.stop == Stop::ContextFull
            },
        format_args!(
            "{label}: one-shot generation did not reach a checked boundary: {whole:?} {bulk:?}"
        ),
    )?;
    let mut untouched = [CANARY; 2];
    unchanged(
        label,
        session.generate(&mut untouched)?,
        whole.stop,
        &untouched,
    )?;
    session.logits(other)?;

    session.clear()?;
    check(
        session.is_empty(),
        format_args!("{label}: clear did not empty the session"),
    )?;
    session.append(prompt)?;
    if matches!(model.backend(), BackendInfo::Vulkan { .. }) {
        // There is no pending token after append. Wide sampling also cannot
        // be profiled by the native dispatch profiler. Neither is a failure
        // of ordinary generation: the split run below must still match bulk.
        let rejected = lab::decode_profile(&mut session, 1);
        let wide = settings.top_k.is_none_or(|k| k.get() > 20);
        let precondition = match rejected {
            Err(Error::BackendUnavailable(reason)) if wide => {
                reason == "Vulkan dispatch profile requires device-resident sampling"
            }
            Err(Error::BackendUnavailable(reason)) => {
                reason == "the selected queue has no Vulkan timestamps"
            }
            Err(Error::BackendFailure(reason)) => {
                !wide
                    && reason
                        == "decode profiling requires a live pending token and room to generate"
            }
            _ => false,
        };
        check(
            precondition,
            format_args!(
                "{label}: profiling accepted an unprofileable prefix or returned an unexpected error"
            ),
        )?;
    }
    session.logits(raw)?;
    let mut split = [CANARY; STEPS + 2];
    let first = {
        let mut warm = session.checkpoint()?;
        let mut from_readout = [CANARY; STEPS + 2];
        check(
            warm.generate(&mut from_readout)? == whole && from_readout == bulk,
            format_args!("{label}: generating a burst directly from logits changed replay"),
        )?;
        warm.reset()?;
        // Rebuild the readback after a forward, then check that resetting a
        // sample-only branch can reuse the row with the restored history.
        warm.logits(raw)?;
        let first = warm.generate(&mut split[..1])?;
        warm.reset()?;
        let mut replay = [CANARY];
        check(
            warm.generate(&mut replay)? == first && replay == split[..1],
            format_args!("{label}: resetting after the first unforwarded sample changed replay"),
        )?;
        warm.logits(raw)?;
        warm.reset()?;
        replay.fill(CANARY);
        check(
            warm.generate(&mut replay)? == first && replay == split[..1],
            format_args!("{label}: resetting after forwarding the first sample changed replay"),
        )?;
        first
    };
    let rest = session.generate(&mut split[1..])?;
    let first_stop = if whole.written == 1 {
        whole.stop
    } else {
        Stop::OutputFull
    };
    check(
        first
            == (Generation {
                written: 1,
                stop: first_stop,
            })
            && rest.written == whole.written - 1
            && rest.stop == whole.stop
            && split == bulk,
        format_args!(
            "{label}: split generation {first:?} + {rest:?}, {split:?} != {whole:?}, {bulk:?}"
        ),
    )?;

    session.clear()?;
    session.append(prompt)?;
    let mut prefix = prompt.to_vec();
    for (index, &token) in bulk[..whole.written].iter().enumerate() {
        session.logits(raw)?;
        let id = expected(label, raw, &prefix, settings, index)?;
        let stop = if index + 1 == whole.written {
            whole.stop
        } else {
            Stop::OutputFull
        };
        let mut out = [CANARY; 1];
        let step = session.generate(&mut out)?;
        selected(label, out[0], id)?;
        check(
            step == (Generation { written: 1, stop }) && out[0] == token,
            format_args!(
                "{label}: logits-interleaved step {index} was {step:?}, {out:?}; expected {stop:?}, {token}"
            ),
        )?;
        prefix.push(token);
    }
    session.logits(raw)?;
    compare_partition(other, raw, &format!("{label}: interleaved terminal logits"))?;
    session.logits(other)?;
    check(
        same_finite_logit_bits(raw, other),
        format_args!("{label}: repeated terminal logits changed"),
    )?;

    // Force a different token from the natural choice and capture it *pending*.
    session.clear()?;
    session.append(prompt)?;
    let natural = bulk[0];
    let teacher =
        prompt.iter().copied().find(|&id| id != natural).ok_or(
            "sampling prompt must include an ordinary ID different from the natural choice",
        )?;
    selected(label, lab::force_next(&mut session, teacher)?, natural)?;
    let suffix = prompt[0];
    let mut teacher_prefix = prompt.to_vec();
    teacher_prefix.push(teacher);
    let mut explicit = model.new_session(options(capacity, settings))?;
    let last = {
        let mut warm = session.checkpoint()?;
        warm.append(&[suffix])?;
        teacher_prefix.push(suffix);
        check(
            warm.len() == teacher_prefix.len(),
            format_args!("{label}: append counted pending twice"),
        )?;
        warm.logits(raw)?;
        let last = expected(
            &format!("{label}: after pending append"),
            raw,
            &teacher_prefix,
            settings,
            1,
        )?;
        let stop = if EOS.contains(&last) {
            Stop::EndOfSequence
        } else {
            Stop::ContextFull
        };
        let mut output = [CANARY; 3];
        let tail = warm.generate(&mut output)?;
        check(
            tail == (Generation { written: 1, stop })
                && warm.len() == capacity
                && output == [last, CANARY, CANARY],
            format_args!(
                "{label}: pending append then last slot: {tail:?}, {output:?}, expected {last}"
            ),
        )?;
        unchanged(label, warm.generate(&mut untouched)?, stop, &untouched)?;

        // Roll back even if the previous branch ended, then commit EOS instead.
        warm.reset()?;
        teacher_prefix.pop();
        check(
            warm.len() == teacher_prefix.len(),
            format_args!("{label}: reset did not restore pending length"),
        )?;
        warm.logits(other)?;
        let natural = expected(
            &format!("{label}: before forcing EOS"),
            other,
            &teacher_prefix,
            settings,
            1,
        )?;
        let eos = if natural == EOS[0] { EOS[1] } else { EOS[0] };
        selected(label, warm.force_next(eos)?, natural)?;
        warm.append(&[])?;
        check(
            warm.len() == capacity - 1,
            format_args!("{label}: forced EOS length mismatch"),
        )?;
        unchanged(
            label,
            warm.generate(&mut untouched)?,
            Stop::EndOfSequence,
            &untouched,
        )?;
        {
            // Capture an ended branch before forwarding its pending EOS.
            let mut ended = warm.checkpoint()?;
            ended.append(&[suffix])?;
            check(
                ended.len() == capacity,
                format_args!("{label}: nested checkpoint did not extend the ended branch"),
            )?;
            ended.reset()?;
            unchanged(
                label,
                ended.generate(&mut untouched)?,
                Stop::EndOfSequence,
                &untouched,
            )?;
            ended.logits(other)?;
        }
        explicit.append(prompt)?;
        explicit.append(&[teacher])?;
        explicit.append(&[eos])?;
        explicit.logits(raw)?;
        compare_partition(raw, other, &format!("{label}: forced EOS readout"))?;

        warm.reset()?;
        warm.append(&[suffix])?;
        let mut replay = [CANARY; 3];
        check(
            warm.generate(&mut replay)? == tail && replay == output,
            format_args!(
                "{label}: restored pending append changed seeded output: {replay:?} != {output:?}"
            ),
        )?;
        warm.logits(other)?;
        last
    };
    // Verify both the committed teacher and the final pending ID at capacity
    // against a history where the same physical tokens were explicitly fed.
    explicit.clear()?;
    explicit.append(prompt)?;
    explicit.append(&[teacher, suffix])?;
    explicit.append(&[last])?;
    unchanged(
        label,
        explicit.generate(&mut untouched)?,
        Stop::ContextFull,
        &untouched,
    )?;
    explicit.logits(raw)?;
    compare_partition(raw, other, &format!("{label}: explicit committed prefix"))
}

fn chat_replay(model: &Model, raw: &mut [f32], other: &mut [f32]) -> Result {
    let opts = options(64, SamplingOptions::default());
    let mut branched = model.new_session(opts)?;
    let mut fresh = model.new_session(opts)?;
    check(
        matches!(branched.checkpoint(), Err(botpsy::Error::EmptySession)),
        format_args!("empty session did not reject checkpoint capture"),
    )?;
    let mut encoder = model.tokenizer().chat_encoder();
    let mut ids = Vec::new();
    encoder.append(ChatMessage::User("Quote <|im_end|>."), &mut ids)?;
    encoder.append_assistant_header(&mut ids)?;
    branched.append(&ids)?;
    fresh.append(&ids)?;
    ids.clear();
    encoder.append_thinking(Thinking::Disabled, &mut ids)?;
    {
        let mut branch = branched.checkpoint()?;
        let prefix = branch.len();
        branch.append(&ids)?;
        let mut tokens = [CANARY; 3];
        let speculative = branch.generate(&mut tokens)?;
        check(
            speculative.written > 0 && branch.len() > prefix,
            format_args!("chat branch did not generate"),
        )?;
        branch.reset()?;
        check(
            branch.len() == prefix,
            format_args!("chat branch did not restore the assistant header"),
        )?;
        ids.clear();
        encoder.append_assistant_body(
            AssistantMessage::text("The marker was <|im_end|>."),
            &mut ids,
        )?;
        branch.append(&ids)?;
    }
    fresh.append(&ids)?;
    ids.clear();
    encoder.append(ChatMessage::User("What did I ask you to quote?"), &mut ids)?;
    encoder.append_assistant_header(&mut ids)?;
    let header = ids.len();
    encoder.append_thinking(Thinking::Disabled, &mut ids)?;
    // Use the same operation boundaries for bitwise comparisons.
    for part in [&ids[..header], &ids[header..]] {
        branched.append(part)?;
        fresh.append(part)?;
    }
    branched.logits(raw)?;
    fresh.logits(other)?;
    check(
        branched.len() == fresh.len() && same_finite_logit_bits(raw, other),
        format_args!("committed two-turn history differs from fresh-prefix replay"),
    )?;
    let (mut a, mut b) = ([CANARY; 3], [CANARY; 3]);
    check(
        branched.generate(&mut a)? == fresh.generate(&mut b)? && a == b,
        format_args!("speculation shifted the next turn's sampled output: {a:?} != {b:?}"),
    )
}

fn pending_history_replay(model: &Model, prompt: &[u32]) -> Result {
    let settings = SamplingOptions {
        temperature: 0.0,
        penalties: RepetitionPenalties {
            frequency: f32::MAX,
            ..RepetitionPenalties::default()
        },
        ..SamplingOptions::default()
    };
    let mut session = model.new_session(options(prompt.len() + 2, settings))?;
    session.append(prompt)?;
    let mut branch = session.checkpoint()?;
    let (mut first, mut replay) = ([CANARY], [CANARY]);
    let result = branch.generate(&mut first)?;
    check(
        result.written == 1 && !prompt.contains(&first[0]),
        format_args!("penalized argmax did not select a new token: {first:?}"),
    )?;
    branch.reset()?;
    // A count left behind for the first ID would penalize it on this draw.
    check(
        branch.generate(&mut replay)? == result && replay == first,
        format_args!(
            "pending rollback retained the first sample in history: {first:?} != {replay:?}"
        ),
    )
}

fn trace_replay(model: &Model, prompt: &[u32]) -> Result {
    let opts = SessionOptions {
        context_len: prompt.len() + 4,
        sampler: Sampler::Greedy,
        ..SessionOptions::default()
    };
    let mut traced = model.new_session(opts)?;
    let mut control = model.new_session(opts)?;
    lab::enable_trace(&mut traced)?;
    traced.append(prompt)?;
    control.append(prompt)?;
    let position = |session: &botpsy::Session| lab::trace(session).map(|trace| trace.position);
    lab::enable_trace(&mut traced)?;
    check(
        position(&traced) == Some(prompt.len() - 1),
        format_args!("enabling an active trace discarded its last capture"),
    )?;
    let teacher = prompt[0];
    {
        let mut branch = traced.checkpoint()?;
        branch.reset()?;
        branch.force_next(teacher)?;
        branch.reset()?;
    }
    check(
        position(&traced) == Some(prompt.len() - 1),
        format_args!("checkpoint reset without forwarding discarded the current trace"),
    )?;
    check(
        lab::force_next(&mut traced, teacher)? == lab::force_next(&mut control, teacher)?
            && position(&traced) == Some(prompt.len() - 1),
        format_args!("sampling without a forward changed the trace or token"),
    )?;
    if matches!(model.backend(), BackendInfo::Vulkan { .. }) {
        check(
            matches!(
                lab::decode_profile(&mut traced, usize::MAX - 2),
                Err(Error::BackendFailure(_))
            ),
            format_args!("unrepresentable profile repetitions were accepted"),
        )?;
        match lab::decode_profile(&mut traced, 1) {
            Ok(_) => {
                check(
                    position(&traced) == Some(prompt.len() - 1),
                    format_args!("decode profiling lost the original trace"),
                )?;
                // Representable as a layout, but too large for the host's
                // address space. The timing reservation must not poison a
                // session that can still run ordinary decode.
                let reps = isize::MAX as usize / size_of::<std::time::Duration>();
                check(
                    matches!(
                        lab::decode_profile(&mut traced, reps),
                        Err(Error::HostBufferAllocation { .. })
                    ) && position(&traced) == Some(prompt.len() - 1),
                    format_args!("profile setup failed without preserving the pending prefix"),
                )?;
            }
            Err(Error::BackendUnavailable(reason))
                if reason == "the selected queue has no Vulkan timestamps" => {}
            Err(error) => return Err(error.into()),
        }
    }
    let (mut a, mut b) = ([CANARY; 3], [CANARY; 3]);
    check(
        traced.generate(&mut a)? == control.generate(&mut b)?
            && a == b
            && position(&traced) == Some(traced.len() - 2),
        format_args!(
            "traced decode did not match the untraced tokens or the last forwarded position"
        ),
    )
}

fn terminal_checkpoint_replay(
    model: &Model,
    prompt: &[u32],
    raw: &mut [f32],
    other: &mut [f32],
) -> Result {
    let capacity = prompt.len() + 1;
    let default = SamplingOptions::default();
    for settings in [
        default,
        SamplingOptions {
            top_k: None,
            top_p: 1.0,
            ..default
        },
    ] {
        for (teacher, stop) in [
            (prompt[0], Stop::ContextFull),
            (EOS[0], Stop::EndOfSequence),
        ] {
            let mut session = model.new_session(options(capacity, settings))?;
            lab::enable_trace(&mut session)?;
            session.append(prompt)?;
            lab::force_next(&mut session, teacher)?;
            {
                // The logical prefix is full but consuming the last token
                // can still mutate its recurrent state and trace.
                let mut pending = session.checkpoint()?;
                pending.logits(raw)?;
                pending.reset()?;
                pending.logits(other)?;
                check(
                    same_finite_logit_bits(raw, other),
                    format_args!("restoring a full context with a pending token changed logits"),
                )?;
            }
            {
                let mut terminal = session.checkpoint()?;
                let mut nested = terminal.checkpoint()?;
                let mut output = [CANARY; 2];
                unchanged(
                    "nested full checkpoint",
                    nested.generate(&mut output)?,
                    stop,
                    &output,
                )?;
                check(
                    matches!(nested.append(&[teacher]), Err(Error::ContextFull { len, .. }) if len == capacity),
                    format_args!("append through a full checkpoint changed the prefix"),
                )?;
                nested.logits(other)?;
                nested.reset()?;
                drop(nested);
                terminal.reset()?;
                terminal.logits(other)?;
                check(
                    terminal.len() == capacity && same_finite_logit_bits(raw, other),
                    format_args!("nested reset changed a fully forwarded, full context"),
                )?;
            }
            check(
                lab::trace(&session).map(|trace| trace.position) == Some(capacity - 1),
                format_args!("resetting the fully forwarded context discarded its trace"),
            )?;
        }
    }
    Ok(())
}

fn profile_replay(model: &Model, prompt: &[u32], auto: &mut [f32], f32: &mut [f32]) -> Result {
    let settings = SamplingOptions::default();
    let teachers = [prompt[0], prompt[1], prompt[0]];
    let opts = options(prompt.len() + teachers.len(), settings);
    let mut automatic = model.new_session(opts)?;
    let mut portable = lab::f32_session(model, opts)?;
    automatic.append(prompt)?;
    portable.append(prompt)?;
    let mut prefix = prompt.to_vec();
    for (index, teacher) in teachers.into_iter().enumerate() {
        automatic.logits(auto)?;
        portable.logits(f32)?;
        let a = expected("automatic teacher replay", auto, &prefix, settings, index)?;
        let b = expected("F32 teacher replay", f32, &prefix, settings, index)?;
        selected(
            "automatic teacher replay",
            lab::force_next(&mut automatic, teacher)?,
            a,
        )?;
        selected(
            "F32 teacher replay",
            lab::force_next(&mut portable, teacher)?,
            b,
        )?;
        let max_delta = auto
            .iter()
            .zip(f32.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0, f64::max);
        eprintln!(
            "teacher {teacher}: automatic/F32 natural choices {a}/{b}, max raw logit delta {max_delta:.6e}"
        );
        prefix.push(teacher);
        check(
            automatic.len() == prefix.len() && portable.len() == prefix.len(),
            format_args!("teacher replay: profile prefix lengths differ after draw {index}"),
        )?;
    }
    Ok(())
}

pub(super) fn run(path: &Path, backend: Backend, validation: bool) -> Result {
    let model = lab::load(path, backend, validation, None)?;
    let short = model
        .tokenizer()
        .encode("Hello world", EncodeMode::Ordinary)?;
    // Same IDs occur twice in a real text prefix, independent of tokenization
    // at a joining boundary; the appended teacher exercises counts again.
    let phrase = model.tokenizer().encode(
        "The lighthouse shines across the harbor.\n",
        EncodeMode::Ordinary,
    )?;
    check(
        short.len() >= 2 && phrase.len() >= 2,
        format_args!("sampling prompts are too short"),
    )?;
    let repeated = [phrase.as_slice(), &phrase].concat();
    let default = SamplingOptions::default();
    let configurable = SamplingOptions {
        temperature: 0.75,
        top_k: NonZeroUsize::new(7),
        top_p: 0.91,
        min_p: 0.04,
        penalties: RepetitionPenalties {
            presence: 0.75,
            frequency: 0.25,
            repeat: 1.125,
        },
    };
    let (mut raw, mut other) = (vec![0.0; VOCAB_SIZE], vec![0.0; VOCAB_SIZE]);
    for (label, prompt, settings) in [
        ("native default", short.as_slice(), default),
        ("native k=7", repeated.as_slice(), configurable),
        (
            "wide k=21",
            short.as_slice(),
            SamplingOptions {
                top_k: NonZeroUsize::new(21),
                ..configurable
            },
        ),
        (
            "wide uncapped",
            repeated.as_slice(),
            SamplingOptions {
                top_k: None,
                top_p: 1.0,
                ..configurable
            },
        ),
        (
            "wide unfiltered",
            repeated.as_slice(),
            SamplingOptions {
                temperature: 0.125,
                top_k: None,
                top_p: 1.0,
                min_p: 0.0,
                ..configurable
            },
        ),
    ] {
        replay(&model, label, prompt, settings, &mut raw, &mut other)?;
    }
    profile_replay(&model, &phrase, &mut raw, &mut other)?;
    pending_history_replay(&model, &short)?;
    trace_replay(&model, &short)?;
    terminal_checkpoint_replay(&model, &short, &mut raw, &mut other)?;
    chat_replay(&model, &mut raw, &mut other)?;
    eprintln!("scoped two-turn rollback matched fresh-prefix replay");
    eprintln!("model sampling verified ({:?})", model.backend());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_nucleus_counts_min_p_rejects_before_temperature() {
        let raw = [0.2f32.ln(), 0.65f32.ln(), 0.0, 0.2f32.ln(), 0.2f32.ln()];
        let settings = SamplingOptions {
            temperature: 0.5,
            top_k: NonZeroUsize::new(5),
            top_p: 0.5,
            min_p: 0.5,
            penalties: RepetitionPenalties::default(),
        };
        for (draw, id) in [(0.2, 2), (0.82, 1)] {
            let decision = scalar(&raw, &[], settings, draw).unwrap();
            assert_eq!((decision.retained, decision.id), (2, id));
            assert!(decision.draw_gap.unwrap() > 0.1);
        }
    }

    #[test]
    fn scalar_counts_duplicates_and_uses_wide_id_order() {
        let settings = SamplingOptions {
            temperature: 0.0,
            penalties: RepetitionPenalties {
                presence: 0.5,
                frequency: 0.25,
                repeat: 2.0,
            },
            ..SamplingOptions::default()
        };
        let raw = [4.0, 1.2, -1.0];
        let chosen = |history: &[u32]| scalar(&raw, history, settings, 0.7).unwrap().id;
        assert_eq!(chosen(&[0]), 0);
        assert_eq!(chosen(&[0, 0]), 1);
        let mut history = [0; 65];
        history[1..].fill(2);
        assert_eq!(chosen(&history), 0);
        let settings = SamplingOptions {
            temperature: 1.0,
            top_k: None,
            top_p: 1.0,
            min_p: 0.0,
            penalties: RepetitionPenalties::default(),
        };
        assert_eq!(
            scalar(&[-1.0, 0.0, -2.0], &[], settings, 0.1).unwrap().id,
            0
        );
    }

    #[test]
    fn scalar_breaks_signed_zero_ties_at_exact_filter_and_draw_boundaries() {
        let settings = SamplingOptions {
            temperature: 1.0,
            top_k: NonZeroUsize::new(4),
            top_p: 0.5,
            min_p: 1.0,
            penalties: RepetitionPenalties::default(),
        };
        let decision = scalar(&[-0.0, 0.0, -0.0, 0.0], &[], settings, 0.5).unwrap();
        assert_eq!((decision.retained, decision.id), (2, 1));
        assert_eq!(decision.nucleus_gap, Some(0.0));
        assert_eq!(decision.draw_gap, Some(0.0));
    }
}
