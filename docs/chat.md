# Chat integration

## Two-turn plain-text chat

`Tokenizer::chat_encoder()` implements the [pinned BotPsy text chat format](https://huggingface.co/qvac/BotPsy-0.8B-GGUFs/blob/17bb36aa29c58fcde8e321aaaad3f2f7372aa655/botpsy-0.8b-q4_k_m-imat.gguf) without a Jinja runtime or Cargo feature flag. `ChatMessage` selects system, user, assistant, and tool-result frames. Only fixed framing can produce structural IDs. Caller text, declarations, and argument values use ordinary encoding, so literal `<|im_end|>` or `</think>` spellings cannot become structural IDs. Ordinary encoding still applies NFC. The encoder does not keep history, infer where reasoning belongs, or support the template's media branches. `chat_template()` and the raw encoder remain available.

Choose `Thinking::Enabled` for an open reasoning block or `Thinking::Disabled` for the template's empty reasoning block. `append_generation_prompt` appends the header and scaffold together. For checkpoint rollback, append them separately and checkpoint at the bare header. `AssistantMessage::text` commits prose without a reasoning scaffold; set `reasoning` explicitly to keep a reasoning block in an active continuation.

```rust,no_run
use botpsy::chat::{AssistantMessage, ChatEncoder, ChatMessage, Thinking};
use botpsy::{DecodeMode, Error, Session, Tokenizer};

fn reply(
    session: &mut Session,
    tokenizer: &Tokenizer,
    encoder: &mut ChatEncoder,
    ids: &mut Vec<u32>,
    text: &mut String,
    user: &str,
) -> Result<(), Error> {
    ids.clear();
    encoder.append(ChatMessage::User(user), ids)?;
    encoder.append_assistant_header(ids)?;
    let header = ids.len();
    encoder.append_thinking(Thinking::Disabled, ids)?;
    let mut output = [0; 64];
    let requested = ids.len() + output.len();
    if requested > session.capacity() - session.len() {
        return Err(Error::ContextFull {
            len: session.len(), requested, capacity: session.capacity(),
        });
    }
    session.append(&ids[..header])?;
    let mut turn = session.checkpoint()?;
    turn.append(&ids[header..])?;
    let generated = turn.generate(&mut output)?;
    turn.reset()?; // Discard the scaffold, raw output and any EOS; rewind the draw index.

    tokenizer.decode_into(&output[..generated.written], DecodeMode::SkipSpecial, text)?;
    ids.clear();
    encoder.append_assistant_body(AssistantMessage::text(text), ids)?;
    turn.append(ids)?; // Check the actual encoded length, not the number of samples.
    Ok(()) // Dropping the guard keeps the committed branch.
}

# fn two_turns(session: &mut Session, tokenizer: &Tokenizer) -> Result<(), Error> {
let mut encoder = tokenizer.chat_encoder();
let mut ids = Vec::new();
let mut answer = String::new();
reply(session, tokenizer, &mut encoder, &mut ids, &mut answer, "Quote <|im_end|>.")?;
reply(session, tokenizer, &mut encoder, &mut ids, &mut answer, "What did I ask you to quote?")?;
# Ok(())
# }
```

A checkpoint can be nested and reset repeatedly. Capture normally copies about 20 MiB of inference and sampling state, independent of prefix length; it does not copy or replay the KV prefix. If no token was forwarded, neither backend restores the recurrent state. Vulkan can reset an untouched checkpoint without submitting commands; after selecting one pending token, it only copies device-side repetition history if the route uses it. Reset restores EOS, pending tokens, repetition history, and the sampling index. If the application instead wants to keep the raw generated token stream, append directly without a checkpoint. If re-encoding cannot fit or the application rejects an answer, the example leaves the session at the assistant header; to recover the earlier transcript, reset an outer checkpoint or `clear()` and append the application's cached committed IDs. `SkipSpecial` is not terminal sanitization and does not remove visible thinking/tool tags.

If checkpoint allocation runs out of memory or hits a Vulkan buffer or allocation limit, the live session remains usable. Other backend failures during capture still poison the session without changing its logical prefix. In that case, allocate a new session and replay the application's committed IDs.

## Tool round trip (non-thinking)

The pinned format puts caller-serialized JSON tool declarations in the first system message. Assistant calls use XML-like framing. `ChatMessage::ToolResults` groups consecutive result bodies in one synthetic **user** message. The app supplies valid declarations and decides how to parse, authorize, and handle calls; the crate does not execute them. Token boundaries are not protection against instructions embedded in prose or tool results.

```rust,no_run
use botpsy::chat::{ChatMessage, Thinking};
use botpsy::{Error, Tokenizer};

fn first_tool_prompt(tokenizer: &Tokenizer, user: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
    let mut chat = tokenizer.chat_encoder();
    chat.append(ChatMessage::System {
        instructions: "Keep the answer brief.",
        tools: &[r#"{"type":"function","function":{"name":"calculator","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"]}}}"#],
    }, ids)?;
    chat.append(ChatMessage::User(user), ids)?;
    chat.append_generation_prompt(Thinking::Disabled, ids)
}
```

Use `AssistantStream` to preview a turn as it is sampled, on either CPU or Vulkan. Drain `out[..written]` before reusing the sample buffer. Keep one `Decoder` in `SkipSpecial` mode across batches: `OutputFull` does not split a UTF-8 sequence, but a `Boundary` does, even if the skipped section is empty. Flush again on exit so a rejected or truncated turn can still show its prose. Reasoning and tool markup can be ignored or decoded separately.

Preview is provisional. To handle a call, pass **all** sampled IDs, including EOS, the same thinking mode, and the actual terminal stop to `AssistantEvents::new`. It validates the whole turn before exposing any call, so a malformed suffix, capacity limit, or exhausted app budget cannot make an earlier closed call dispatchable. Preview-only apps can drop each batch after rendering and use `AssistantStream::finish` to check completion; this does not authorize dispatch.

```rust,no_run
use std::error::Error;
use std::num::NonZeroUsize;

use botpsy::chat::{AssistantEvent, AssistantEvents, AssistantPreview, AssistantStream, Thinking};
use botpsy::{DecodeMode, Session, Stop, Tokenizer};

fn show_turn(
    session: &mut Session,
    tokenizer: &Tokenizer,
    thinking: Thinking,
    max_batches: NonZeroUsize,
    samples: &mut Vec<u32>,
    visible: &mut String,
    mut show_delta: impl FnMut(&str),
) -> Result<(), Box<dyn Error>> {
    samples.clear();
    visible.clear();
    let mut out = [0; 16];
    let mut decoder = tokenizer.decoder(DecodeMode::SkipSpecial);
    let mut preview = AssistantStream::new(thinking);
    let mut shown = 0;
    let mut batches_left = max_batches.get();
    let generated = (|| -> Result<Stop, Box<dyn Error>> {
        loop {
            let batch = session.generate(&mut out)?;
            let mut remaining = &out[..batch.written];
            samples.extend_from_slice(remaining); // Only needed for validated calls.
            while let Some(event) = preview.advance(&mut remaining)? {
                match event {
                    AssistantPreview::Text(ids) => decoder.push(ids, visible)?,
                    AssistantPreview::Boundary => decoder.finish(visible)?,
                    AssistantPreview::Reasoning(_) | AssistantPreview::ToolMarkup(_) => {}
                }
            }
            show_delta(&visible[shown..]);
            shown = visible.len();
            batches_left -= 1;
            if batch.stop != Stop::OutputFull || batches_left == 0 {
                return Ok(batch.stop);
            }
        }
    })();

    // Finalize and display any remaining prose before propagating a generation
    // or framing error, or checking whether the turn can supply calls.
    decoder.finish(visible)?;
    show_delta(&visible[shown..]);
    let stop = generated?;
    for event in AssistantEvents::new(samples, stop, thinking)? {
        if let AssistantEvent::ToolCall(ids) = event {
            println!("Proposed call: {}", tokenizer.decode(ids, DecodeMode::All)?);
        }
    }
    Ok(())
}
```

For a single retry, a checkpoint at the bare assistant header leaves the question in the session. For multiple tool rounds, you can instead checkpoint **before the user question**, rebuild the active turn from application records, and append it as a unit. The checkpoint is a rollback point, not the authoritative conversation record.

Framing recognizes structural token IDs, not decoded spellings. Tool markers inside reasoning remain reasoning, and hidden controls outside calls remain available for `SkipSpecial` decoding. Both APIs borrow spans and use O(n) time and O(1) auxiliary space. The event iterator does not parse function names or arguments, enforce a one-call policy, or authorize any action. Decode each span as a whole to preserve UTF-8 across tokens. Use raw sampled bytes if exact argument bytes matter: re-encoding with the chat encoder applies NFC. The [tool round-trip fixture](https://github.com/levkoldas/local-botpsy/blob/main/tests/fixtures/tokenizer.json#L97) covers the system declaration, multiline argument, continuation, and next user turn against the pinned layout.

## Two accepted tool rounds, then a rejected continuation

Start with a nonempty session containing the system prompt (including the `calculator` declaration above) and any committed history. In this example the user asks “What are 19 × 23 and 437 + 5? Double-check the second result.” The first two proposals return `437` and `442`. The third may contain a closing `</tool_call>` token but exhaust its output budget before EOS; the app also declines a complete third proposal under its two-call limit. Neither case runs a third operation.

For each live prompt, render the question, all accepted call/result pairs, and a fresh assistant header and scaffold. Earlier assistant messages in this active turn use `reasoning: Some("")`, as in the non-thinking template. After rejection, render the question and the same accepted pairs with `reasoning: None`, then add an app-authored assistant message explaining why the sequence stopped. Do not include rejected samples or invent a tool result. A later “what happened?” can then see both the original question and what actually happened.

```rust,no_run
use std::error::Error;

use botpsy::chat::{
    AssistantEvent, AssistantEvents, AssistantMessage, AssistantTurnError, ChatEncoder,
    ChatMessage, Thinking, ToolArgument, ToolCall,
};
use botpsy::{DecodeMode, Error as BotPsyError, Session, Tokenizer};

struct Exchange {
    expression: &'static str,
    result: String,
}

struct Turn<'a> {
    question: &'a str,
    accepted: Vec<Exchange>,
    note: &'static str,
}

impl Turn<'_> {
    fn encode(
        &self,
        chat: &mut ChatEncoder,
        generation: Option<Thinking>,
        ids: &mut Vec<u32>,
    ) -> Result<(), BotPsyError> {
        ids.clear();
        chat.append(ChatMessage::User(self.question), ids)?;
        for exchange in &self.accepted {
            chat.append(ChatMessage::Assistant(AssistantMessage {
                text: "",
                reasoning: generation.map(|_| ""),
                calls: &[ToolCall {
                    name: "calculator",
                    arguments: &[ToolArgument { name: "expression", value: exchange.expression }],
                }],
            }), ids)?;
            chat.append(ChatMessage::ToolResults(&[exchange.result.as_str()]), ids)?;
        }
        match generation {
            Some(thinking) => chat.append_generation_prompt(thinking, ids),
            None => chat.append(ChatMessage::Assistant(AssistantMessage::text(self.note)), ids),
        }
    }
}

// Call once with a fresh record; false means the finished record still needs
// to be appended to model context, not that its tools should be run again.
fn run_turn(
    session: &mut Session,
    tokenizer: &Tokenizer,
    record: &mut Turn<'_>,
) -> Result<bool, Box<dyn Error>> {
    let mut branch = session.checkpoint()?;
    let mut chat = tokenizer.chat_encoder();
    let mut ids = Vec::new();
    let mut out = [0; 128];
    let thinking = Thinking::Disabled;
    for round in 0..3 {
        record.encode(&mut chat, Some(thinking), &mut ids)?;
        if ids.len() >= branch.capacity() - branch.len() {
            record.note = "Application: no context room for another proposal; no additional tool ran.";
            break;
        }
        branch.append(&ids)?;
        let batch = branch.generate(&mut out)?;
        branch.reset()?; // Back before the question; sampled IDs are still in `out`.
        let events = match AssistantEvents::new(&out[..batch.written], batch.stop, thinking) {
            Ok(events) => events,
            Err(error) => {
                eprintln!("Rejected continuation: {error}");
                record.note = match error {
                    AssistantTurnError::Incomplete(_) =>
                        "Application: the continuation was truncated; no additional tool ran.",
                    _ => "Application: the continuation had invalid framing; no additional tool ran.",
                };
                break;
            }
        };
        if round == 2 {
            record.note = "Application: the two-call limit was reached; no additional tool ran.";
            break;
        }
        let mut calls = events.filter_map(|event| match event {
            AssistantEvent::ToolCall(ids) => Some(ids),
            _ => None,
        });
        let Some(call) = calls.next().filter(|_| calls.next().is_none()) else {
            record.note = "Application: expected exactly one call; no additional tool ran.";
            break;
        };
        let body = tokenizer.decode(call, DecodeMode::All)?;
        let expression = body
            .strip_prefix("\n<function=calculator>\n<parameter=expression>\n")
            .and_then(|body| body.strip_suffix("\n</parameter>\n</function>\n"));
        // This app authorizes only these two exact requests, in order.
        let (expression, value) = match (round, expression) {
            (0, Some("19 * 23")) => ("19 * 23", 19 * 23),
            (1, Some("437 + 5")) => ("437 + 5", 437 + 5),
            _ => {
                record.note = "Application: the calculator request was not permitted; no additional tool ran.";
                break;
            }
        };
        record.accepted.push(Exchange { expression, result: value.to_string() });
    }

    // The branch is at the original prefix. Encode the entire committed turn
    // off-session, then append once. Drop keeps the branch we actually have.
    record.encode(&mut chat, None, &mut ids)?;
    match branch.append(&ids) {
        Ok(()) => Ok(true),
        Err(BotPsyError::ContextFull { .. }) => Ok(false),
        Err(error) => Err(error.into()),
    }
}

# fn example(session: &mut Session, tokenizer: &Tokenizer)
#     -> Result<(Turn<'static>, bool), Box<dyn Error>> {
let mut record = Turn {
    question: "What are 19 × 23 and 437 + 5? Double-check the second result.",
    accepted: Vec::new(),
    note: "Application: the tool sequence did not finish.",
};
let in_context = run_turn(session, tokenizer, &mut record)?;
if !in_context {
    eprintln!("Turn is not in model context; compact or rebuild before replying.");
}
# Ok((record, in_context))
# }
```

If adding the failure note makes the transcript too long, or the accepted exchanges alone are too large, `in_context` is `false`: the session keeps the original prefix, and the application keeps the **entire** `record`, including the note. Before generating another reply, compact older complete turns or rebuild in a larger context, then encode and append the whole record without rerunning its tools. If that is not possible, report the capacity limit to the user instead of continuing from a partial transcript. Backend errors are separate from capacity: if the session is poisoned, rebuild from the application records in a new session.

One checkpoint avoids another snapshot per round and does not replay the saved prefix. The tradeoff is that each reset discards the active suffix: constructing the next prompt and the final history can make the **model** process earlier tool results again. It must not make the **application** execute those tools again.

## Tool proposals are not execution receipts

`AssistantPreview::ToolMarkup` from `AssistantStream` is preview data; `AssistantEvent::ToolCall` is a framed proposal from a complete turn. Neither means the application started a tool. Keep a separate receipt per proposal or round in application state. Create it from your authorization decision and the actual executor outcome, never from preview markup, a validated call alone, or a claim in assistant prose.

For a local division tool, the app hands `dispatch` a parsed divisor only after whole-turn validation and argument checks. `approved` is the app's decision for that proposal, not a model-supplied flag. The UI renders assistant prose as prose and derives its tool-activity badge from the receipt:

```rust
enum Receipt {
    NotRun,
    Denied,
    Failed(&'static str),
    Succeeded(u32),
}

fn dispatch(proposal: Option<u32>, approved: bool) -> Receipt {
    let Some(divisor) = proposal else {
        return Receipt::NotRun;
    };
    if !approved {
        return Receipt::Denied;
    }
    match 42_u32.checked_div(divisor) {
        Some(value) => Receipt::Succeeded(value),
        None => Receipt::Failed("division by zero"),
    }
}

fn tool_badge(receipt: &Receipt) -> String {
    match receipt {
        Receipt::NotRun => "No tool ran".into(),
        Receipt::Denied => "Denied; no tool ran".into(),
        Receipt::Failed(error) => format!("Tool ran and failed: {error}"),
        Receipt::Succeeded(value) => format!("Tool ran successfully: {value}"),
    }
}

// The continuation never yielded a validated proposal.
let receipt = dispatch(None, false);
let assistant_prose = "I called the tool, but it failed.";
println!("Assistant: {assistant_prose}");
println!("Tool activity: {}", tool_badge(&receipt));
assert_eq!(tool_badge(&receipt), "No tool ran");

assert_eq!(tool_badge(&dispatch(Some(0), false)), "Denied; no tool ran");
assert_eq!(tool_badge(&dispatch(Some(0), true)), "Tool ran and failed: division by zero");
assert_eq!(tool_badge(&dispatch(Some(2), true)), "Tool ran successfully: 21");
```

Replaying a saved tool result into model context does not create a new receipt. Authorization, execution, and receipts all belong to the app; the crate only frames and decodes tokens.

## Context compaction is application policy

Keep canonical token IDs and complete-turn boundaries outside the session. When a new turn and reserved output won't fit, an application can drop the oldest complete turns, or replace some of them with a summary. Either changes the prefix: checkpoint rollback cannot remove those old tokens, and `clear()` plus replay is necessary. Check capacity before mutating the live context; a shorter transcript reduces subsequent work but does not resize the session.

For example, given a suffix of complete turns and an optional summary already encoded into the intended format, reuse one candidate token buffer for replay:

```rust
use botpsy::{Error, Session};

fn replay_compacted(
    session: &mut Session,
    summary: &[u32],
    retained_turns: &[u32],
    next_prompt_and_output: usize,
    scratch: &mut Vec<u32>,
) -> Result<bool, Error> {
    let Some(room) = session.capacity().checked_sub(next_prompt_and_output) else {
        return Ok(false);
    };
    if summary.len() > room || retained_turns.len() > room - summary.len() {
        return Ok(false); // Keep the existing session and transcript.
    }
    if summary.is_empty() {
        session.clear()?;
        session.append(retained_turns)?;
        return Ok(true);
    }
    scratch.clear();
    scratch.extend_from_slice(summary);
    scratch.extend_from_slice(retained_turns);
    session.clear()?;
    session.append(scratch)?;
    Ok(true)
}
```

For summarization, construct a separate prompt with trusted instructions and the old transcript encoded as `Ordinary` data. Include the instruction and generation budget in the capacity check. Reuse the same session after saving the committed IDs; restore those IDs if compaction is rejected. When output need not stream, pass a reusable output slice of the full summary budget to `generate` and decode only `[..written]` once. This lets native Vulkan use multi-token bursts instead of a fence per token. Re-encode the result as ordinary text and test its actual length with the retained turns before accepting it. If the source transcript itself will not fit, summarize at complete-turn boundaries or bounded UTF-8 chunks; neither a successful summary nor fidelity is guaranteed.

