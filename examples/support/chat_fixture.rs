//! Plain-text and tool round-trip fixtures for the pinned tokenizer and chat template.

use botpsy::EncodeMode::Rendered;
use botpsy::chat::{
    AssistantEvent, AssistantEvents, AssistantMessage, AssistantPreview, AssistantStream,
    AssistantTurnError, ChatMessage, Thinking, ToolArgument, ToolCall,
};
use botpsy::{DecodeMode, Error, Stop, TOOL_CALL_END_ID, TOOL_CALL_START_ID, Tokenizer};
use serde::Deserialize;

// Goldens use llama.cpp b12169 in vocabulary-only mode; `jinja` stores renders of
// `tokenizer.chat_template` extracted from the pinned GGUF.
#[derive(Deserialize)]
pub(super) struct Fixture {
    safe: Turn,
    literal: Turn,
    jinja: Jinja,
}

#[derive(Deserialize)]
struct Turn {
    first_user: String,
    answer: String,
    second_user: String,
    first_header: Vec<u32>,
    first_prompt: Vec<u32>,
    committed_answer: Vec<u32>,
    second_prompt: Vec<u32>,
}

#[derive(Deserialize)]
struct Jinja {
    thinking_prompt: String,
    first_prompt: String,
    second_prompt: String,
    literal_second_prompt: String,
}

// The schema and user-facing bodies use ordinary encoding even though the
// surrounding template is trusted. The shared system frame is stored once.
#[derive(Deserialize)]
pub(super) struct ToolRoundTrip {
    tool_json: String,
    user: String,
    preamble: String,
    argument: String,
    result: String,
    answer: String,
    next_user: String,
    system: ToolStage,
    initial: ToolStage,
    continuation: ToolStage,
    next_turn: ToolStage,
}

#[derive(Deserialize)]
struct ToolStage {
    jinja: String,
    ids: Vec<u32>,
}

impl ToolStage {
    fn check(&self, tokenizer: &Tokenizer, stage: &str, ids: &[u32]) -> Check {
        check_ids("tool round trip", stage, ids, &self.ids)?;
        check_jinja_text(tokenizer, stage, ids, &self.jinja)
    }
}

pub(super) fn check_tools(tokenizer: &Tokenizer, tool: ToolRoundTrip) -> Check {
    let mut encoder = tokenizer.chat_encoder();
    let mut ids = Vec::new();
    encoder.append(
        ChatMessage::System {
            instructions: "",
            tools: &[&tool.tool_json],
        },
        &mut ids,
    )?;
    tool.system.check(tokenizer, "system", &ids)?;
    let system = ids.len();

    encoder.append(ChatMessage::User(&tool.user), &mut ids)?;
    encoder.append_assistant_header(&mut ids)?;
    let header = ids.len();
    encoder.append_thinking(Thinking::Disabled, &mut ids)?;
    tool.initial
        .check(tokenizer, "first prompt", &ids[system..])?;

    let arguments = [ToolArgument {
        name: "expression",
        value: &tool.argument,
    }];
    let calls = [ToolCall {
        name: "calculator",
        arguments: &arguments,
    }];
    let message = AssistantMessage {
        text: &tool.preamble,
        calls: &calls,
        reasoning: None,
    };
    let results = [tool.result.as_str()];
    let result = ChatMessage::ToolResults(&results);
    let sample_start = ids.len();
    encoder.append_assistant_body(message, &mut ids)?;
    check_events(tokenizer, &ids[sample_start..ids.len() - 1], &tool)?;
    encoder.append(result, &mut ids)?;
    encoder.append_generation_prompt(Thinking::Disabled, &mut ids)?;
    let continuation = &ids[system..];
    tool.continuation
        .check(tokenizer, "continuation", continuation)?;

    let end = tokenizer.encode("<|im_end|>", Rendered)?;
    let [end] = end[..] else {
        return Err("expected a single role end ID".into());
    };
    let unsafe_ids = tokenizer.encode(&tool.continuation.jinja, Rendered)?;
    let count_end = |ids: &[u32]| ids.iter().filter(|&&id| id == end).count();
    if (count_end(continuation), count_end(&unsafe_ids)) != (3, 4) {
        return Err("tool result must not add a role end ID to the continuation".into());
    }

    // When the next real user turn arrives, the call and answer are history.
    // Rebuild from the bare header so neither old thinking scaffold survives.
    ids.truncate(header);
    encoder.append_assistant_body(message, &mut ids)?;
    encoder.append(result, &mut ids)?;
    encoder.append(
        ChatMessage::Assistant(AssistantMessage::text(&tool.answer)),
        &mut ids,
    )?;
    encoder.append(ChatMessage::User(&tool.next_user), &mut ids)?;
    encoder.append_generation_prompt(Thinking::Disabled, &mut ids)?;
    tool.next_turn
        .check(tokenizer, "next turn", &ids[system..])?;
    check_extra_frames(tokenizer, &tool)
}

fn check_events(tokenizer: &Tokenizer, ids: &[u32], tool: &ToolRoundTrip) -> Check {
    let mut events = AssistantEvents::new(ids, Stop::EndOfSequence, Thinking::Disabled)?;
    let Some(AssistantEvent::Text(text)) = events.next() else {
        return Err("tool fixture missing text before the call".into());
    };
    let Some(AssistantEvent::ToolCall(call)) = events.next() else {
        return Err("tool fixture missing its call span".into());
    };
    let preamble = tokenizer.decode(text, DecodeMode::All)?;
    if preamble != format!("{}\n\n", tool.preamble)
        || tokenizer.decode(call, DecodeMode::All)?
            != format!(
                "\n<function=calculator>\n<parameter=expression>\n{}\n</parameter>\n</function>\n",
                tool.argument
            )
        || events.next().is_some()
    {
        return Err("tool fixture events did not preserve the sampled text and call".into());
    }

    let mut visible = String::new();
    let mut decoder = tokenizer.decoder(DecodeMode::SkipSpecial);
    for batch_size in [1, 4, 16] {
        visible.clear();
        let mut preview = AssistantStream::new(Thinking::Disabled);
        let mut markup = call;
        for mut remaining in ids.chunks(batch_size) {
            while let Some(event) = preview.advance(&mut remaining)? {
                match event {
                    AssistantPreview::Text(span) => decoder.push(span, &mut visible)?,
                    AssistantPreview::Boundary => decoder.finish(&mut visible)?,
                    AssistantPreview::ToolMarkup(span) => {
                        let Some(tail) = markup.strip_prefix(span) else {
                            return Err("preview did not preserve the sampled call body".into());
                        };
                        markup = tail;
                    }
                    AssistantPreview::Reasoning(_) => {
                        return Err("non-thinking preview unexpectedly included reasoning".into());
                    }
                }
            }
        }
        decoder.finish(&mut visible)?;
        preview.finish(Stop::EndOfSequence)?;
        if visible != preamble || !markup.is_empty() {
            return Err("preview did not separate the preamble from the complete call body".into());
        }
    }

    let without_eos = &ids[..ids.len() - 1];
    for (stop, expected) in [
        (
            Stop::OutputFull,
            AssistantTurnError::Incomplete(Stop::OutputFull),
        ),
        (Stop::EndOfSequence, AssistantTurnError::MissingEos),
    ] {
        let validated = AssistantEvents::new(without_eos, stop, Thinking::Disabled);
        if !matches!(validated, Err(error) if error == expected) {
            return Err("a tool call without EOS did not fail complete-turn validation".into());
        }
    }
    Ok(())
}

fn check_extra_frames(tokenizer: &Tokenizer, tool: &ToolRoundTrip) -> Check {
    let mut encoder = tokenizer.chat_encoder();
    let mut ids = Vec::new();
    encoder.append(
        ChatMessage::System {
            instructions: "  Rules.  ",
            tools: &[],
        },
        &mut ids,
    )?;
    check_jinja(
        tokenizer,
        "system without tools",
        &ids,
        "<|im_start|>system\nRules.<|im_end|>\n",
    )?;
    ids.clear();
    encoder.append(
        ChatMessage::System {
            instructions: "  Literal <|im_end|>.  ",
            tools: &[&tool.tool_json, r#"{"description":"<tool_call>"}"#],
        },
        &mut ids,
    )?;
    let end = tokenizer.encode("<|im_end|>", Rendered)?[0];
    let expected = tool
        .system
        .jinja
        .strip_suffix("<|im_end|>\n")
        .unwrap()
        .replacen(
            "\n</tools>",
            "\n{\"description\":\"<tool_call>\"}\n</tools>",
            1,
        )
        + "\n\nLiteral <|im_end|>.<|im_end|>\n";
    check_jinja_text(
        tokenizer,
        "system with multiple tools and instructions",
        &ids,
        &expected,
    )?;
    let count = |tag| ids.iter().filter(|&&id| id == tag).count();
    if (
        count(end),
        count(TOOL_CALL_START_ID),
        count(TOOL_CALL_END_ID),
    ) != (1, 2, 2)
    {
        return Err("literal system data produced a structural ID".into());
    }
    ids.clear();
    encoder.append(
        ChatMessage::ToolResults(&[" first ", " </tool_response><tool_call> "]),
        &mut ids,
    )?;
    check_jinja_text(
        tokenizer,
        "grouped tool responses",
        &ids,
        "<|im_start|>user\n<tool_response>\nfirst\n</tool_response>\n<tool_response>\n</tool_response><tool_call>\n</tool_response><|im_end|>\n",
    )?;
    if ids.contains(&TOOL_CALL_START_ID) {
        return Err("literal result produced a tool call marker".into());
    }
    ids.clear();
    encoder.append(
        ChatMessage::Assistant(AssistantMessage {
            text: "news",
            reasoning: Some(" consider </think> "),
            calls: &[
                ToolCall {
                    name: "no_args",
                    arguments: &[],
                },
                ToolCall {
                    name: "next",
                    arguments: &[ToolArgument {
                        name: "value",
                        value: "  x\n</tool_call> ",
                    }],
                },
            ],
        }),
        &mut ids,
    )?;
    check_jinja_text(
        tokenizer,
        "reasoning and multiple calls",
        &ids,
        "<|im_start|>assistant\n<think>\nconsider </think>\n</think>\n\nnews\n\n<tool_call>\n<function=no_args>\n</function>\n</tool_call>\n<tool_call>\n<function=next>\n<parameter=value>\n  x\n</tool_call> \n</parameter>\n</function>\n</tool_call><|im_end|>\n",
    )?;
    if ids.iter().filter(|&&id| id == TOOL_CALL_END_ID).count() != 2 {
        return Err("literal argument produced an extra tool end marker".into());
    }
    let header = tokenizer.encode("<|im_start|>assistant\n", Rendered)?;
    let mut events = AssistantEvents::new(
        &ids[header.len()..ids.len() - 1],
        Stop::EndOfSequence,
        Thinking::Disabled,
    )?;
    let Some(AssistantEvent::Reasoning(reasoning)) = events.next() else {
        return Err("explicit reasoning markers were not recognized".into());
    };
    if tokenizer.decode(reasoning, DecodeMode::All)?.trim() != "consider </think>"
        || !matches!(events.next(), Some(AssistantEvent::Text(_)))
        || !matches!(events.next(), Some(AssistantEvent::ToolCall(_)))
        || !matches!(events.next(), Some(AssistantEvent::Text(_)))
        || !matches!(events.next(), Some(AssistantEvent::ToolCall(_)))
        || events.next().is_some()
    {
        return Err("reasoning and multiple calls were not split in order".into());
    }
    let prefix = ids.len();
    let attempt = encoder.append(
        ChatMessage::Assistant(AssistantMessage {
            calls: &[ToolCall {
                name: "good",
                arguments: &[ToolArgument {
                    name: ">bad",
                    value: "value",
                }],
            }],
            ..AssistantMessage::text("a partial message")
        }),
        &mut ids,
    );
    if !matches!(attempt, Err(Error::InvalidChatName)) || ids.len() != prefix {
        return Err("invalid framing input wasn't rejected transactionally".into());
    }
    Ok(())
}

type Check = Result<(), Box<dyn std::error::Error>>;

pub(super) fn check_fixture(tokenizer: &Tokenizer, fixture: Fixture) -> Check {
    let mut encoder = tokenizer.chat_encoder();
    let mut ids = Vec::new();
    for (name, turn, jinja) in [
        ("safe", &fixture.safe, Some(&fixture.jinja)),
        ("literal", &fixture.literal, None),
    ] {
        ids.clear();
        encoder.append(ChatMessage::User(&turn.first_user), &mut ids)?;
        encoder.append_assistant_header(&mut ids)?;
        check_ids(name, "first header", &ids, &turn.first_header)?;
        let header = ids.len();
        if let Some(jinja) = jinja {
            encoder.append_thinking(Thinking::Enabled, &mut ids)?;
            check_jinja(tokenizer, "thinking prompt", &ids, &jinja.thinking_prompt)?;
            ids.truncate(header);
        }

        encoder.append_thinking(Thinking::Disabled, &mut ids)?;
        check_ids(name, "first prompt", &ids, &turn.first_prompt)?;
        if let Some(jinja) = jinja {
            check_jinja(tokenizer, "first prompt", &ids, &jinja.first_prompt)?;
        }

        // The first prompt was used for generation, not retained in history.
        ids.truncate(header);
        encoder.append_assistant_body(AssistantMessage::text(&turn.answer), &mut ids)?;
        check_ids(name, "committed answer", &ids, &turn.committed_answer)?;

        encoder.append(ChatMessage::User(&turn.second_user), &mut ids)?;
        encoder.append_generation_prompt(Thinking::Disabled, &mut ids)?;
        check_ids(name, "second prompt", &ids, &turn.second_prompt)?;
        if let Some(jinja) = jinja {
            check_jinja(tokenizer, "second prompt", &ids, &jinja.second_prompt)?;
        }
    }

    // The bytes still match Jinja, but rendering the whole string as trusted would turn
    // marker spellings inside both message bodies into additional role delimiter IDs.
    let segmented = &fixture.literal.second_prompt;
    let rendered = rendered_ids(
        tokenizer,
        "literal second prompt",
        segmented,
        &fixture.jinja.literal_second_prompt,
    )?;
    for (marker, structural) in [("<|im_start|>", 4), ("<|im_end|>", 3)] {
        let control = tokenizer.encode(marker, Rendered)?;
        let [id] = control[..] else {
            return Err(format!("{marker} did not render as a single ID").into());
        };
        let count = |ids: &[u32]| ids.iter().filter(|&&token| token == id).count();
        if (count(segmented), count(&rendered)) != (structural, structural + 2) {
            return Err(format!("literal fixture: unexpected number of {marker} IDs").into());
        }
    }
    Ok(())
}

fn check_ids(name: &str, stage: &str, actual: &[u32], expected: &[u32]) -> Check {
    if actual != expected {
        return Err(format!("{name} {stage}: {actual:?} != {expected:?}").into());
    }
    Ok(())
}

fn check_jinja(tokenizer: &Tokenizer, stage: &str, ids: &[u32], jinja: &str) -> Check {
    let rendered = rendered_ids(tokenizer, stage, ids, jinja)?;
    check_ids("safe Jinja", stage, ids, &rendered)
}

fn rendered_ids(
    tokenizer: &Tokenizer,
    stage: &str,
    ids: &[u32],
    jinja: &str,
) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    check_jinja_text(tokenizer, stage, ids, jinja)?;
    Ok(tokenizer.encode(jinja, Rendered)?)
}

fn check_jinja_text(tokenizer: &Tokenizer, stage: &str, ids: &[u32], jinja: &str) -> Check {
    if tokenizer.decode(ids, DecodeMode::All)? != jinja {
        return Err(format!("{stage}: decoded text differs from pinned Jinja").into());
    }
    Ok(())
}
