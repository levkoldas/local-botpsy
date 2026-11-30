//! Text chat framing for the pinned BotPsy checkpoint. This module doesn't run tools.

mod events;
pub use events::{
    AssistantEvent, AssistantEvents, AssistantPreview, AssistantStream, AssistantTurnError,
};

use crate::EncodeMode::{Ordinary, Rendered};
use crate::{Encoder, Error, Tokenizer};

const SYSTEM: &str = "<|im_start|>system\n";
const USER: &str = "<|im_start|>user\n";
const ASSISTANT: &str = "<|im_start|>assistant\n";
const END: &str = "<|im_end|>\n";
const THINK_START: &str = "<think>\n";
const THINK_END: &str = "\n</think>\n\n";
const NO_THINKING: &str = "<think>\n\n</think>\n\n";
// Adapted from the pinned BotPsy GGUF chat template; see NOTICE.md.
const TOOLS_OPEN: &str =
    "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n";
const TOOLS_CLOSE: &str = "\n</tools>\n\n\
If you choose to call a function ONLY reply in the following format with NO suffix:\n\n\
<tool_call>\n\
<function=example_function_name>\n\
<parameter=example_parameter_1>\n\
value_1\n\
</parameter>\n\
<parameter=example_parameter_2>\n\
This is the value for the second parameter\n\
that can span\n\
multiple lines\n\
</parameter>\n\
</function>\n\
</tool_call>\n\n\
<IMPORTANT>\n\
Reminder:\n\
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n\
- Required parameters MUST be specified\n\
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n\
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n\
</IMPORTANT>";

/// Thinking scaffold for a fresh assistant prompt.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Thinking {
    /// Append a complete empty reasoning block (the pinned template's default).
    #[default]
    Disabled,
    /// Start a reasoning block that the generated turn must close.
    Enabled,
}

/// A text-only message in the pinned chat protocol.
#[derive(Clone, Copy, Debug)]
pub enum ChatMessage<'a> {
    /// The initial system message. Tool declarations are caller-serialized JSON objects,
    /// one per entry, each serialized on one line. The encoder doesn't parse or reserialize them.
    System {
        instructions: &'a str,
        tools: &'a [&'a str],
    },
    /// A real user message, not a tool result.
    User(&'a str),
    /// A complete assistant message, including its header and message end.
    Assistant(AssistantMessage<'a>),
    /// Consecutive tool results, grouped into one synthetic user message in this order.
    /// An empty group writes nothing. Supply all adjacent results together.
    ToolResults(&'a [&'a str]),
}

/// Application-selected assistant content to encode into a transcript.
#[derive(Clone, Copy, Debug, Default)]
pub struct AssistantMessage<'a> {
    /// Visible prose before any calls.
    pub text: &'a str,
    /// `None` omits the reasoning block, as for committed history of older turns.
    /// `Some("")` emits the empty block used for non-thinking continuations.
    pub reasoning: Option<&'a str>,
    /// Calls to include after the prose, in this order.
    pub calls: &'a [ToolCall<'a>],
}

impl<'a> AssistantMessage<'a> {
    /// Visible prose without reasoning or calls.
    pub const fn text(text: &'a str) -> Self {
        Self {
            text,
            reasoning: None,
            calls: &[],
        }
    }
}

/// An application-selected call to put in an assistant message, not a dispatch request.
#[derive(Clone, Copy, Debug)]
pub struct ToolCall<'a> {
    /// Nonempty function name, without angle brackets or control characters.
    pub name: &'a str,
    /// Arguments in the order the app wants them rendered.
    pub arguments: &'a [ToolArgument<'a>],
}

/// A parameter and its serialized value. Values may span lines; they are not trimmed.
/// Serialize arrays and objects as JSON if your tool expects JSON. The pinned
/// format doesn't escape inner parameter delimiters; parsing is application policy.
#[derive(Clone, Copy, Debug)]
pub struct ToolArgument<'a> {
    /// Nonempty parameter name, without angle brackets or control characters.
    pub name: &'a str,
    /// Parameter content, encoded as ordinary text.
    pub value: &'a str,
}

/// Reusable encoder for pinned text chat. It doesn't keep a transcript or a session.
/// Every append preserves the destination's existing IDs on error.
pub struct ChatEncoder {
    encoder: Encoder,
    tag: String,
}

impl Tokenizer {
    /// Create an independent chat encoder that can outlive this tokenizer handle.
    pub fn chat_encoder(&self) -> ChatEncoder {
        ChatEncoder {
            encoder: self.encoder(),
            tag: String::new(),
        }
    }
}

impl ChatEncoder {
    /// Drop reusable normalization, BPE, and tag scratch; keep the tokenizer.
    pub fn release_scratch(&mut self) {
        self.encoder.release_scratch();
        self.tag = String::new();
    }

    /// Append one message without inferring the conversation order.
    /// Only fixed framing can produce special IDs. Like the pinned template, this
    /// trims system instructions, message bodies and tool results.
    pub fn append(&mut self, message: ChatMessage<'_>, ids: &mut Vec<u32>) -> Result<(), Error> {
        self.transaction(ids, |this, ids| match message {
            ChatMessage::System {
                instructions,
                tools,
            } => this.system(instructions.trim(), tools, ids),
            ChatMessage::User(text) => this.message(USER, text.trim(), ids),
            ChatMessage::Assistant(message) => {
                this.frame(ASSISTANT, ids)?;
                this.assistant(message, ids)
            }
            ChatMessage::ToolResults(results) => this.results(results, ids),
        })
    }

    /// Append the assistant header without a scaffold, e.g. before saving a checkpoint.
    pub fn append_assistant_header(&mut self, ids: &mut Vec<u32>) -> Result<(), Error> {
        self.frame(ASSISTANT, ids)
    }

    /// Append only the fresh generation scaffold, after an assistant header.
    pub fn append_thinking(&mut self, thinking: Thinking, ids: &mut Vec<u32>) -> Result<(), Error> {
        self.frame(scaffold(thinking), ids)
    }

    /// Append a fresh assistant header and generation scaffold together.
    pub fn append_generation_prompt(
        &mut self,
        thinking: Thinking,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        self.transaction(ids, |this, ids| {
            this.frame(ASSISTANT, ids)?;
            this.frame(scaffold(thinking), ids)
        })
    }

    /// Append a transcript body and message end after a bare assistant header.
    /// Use this, for example, after restoring a checkpoint saved before the scaffold.
    pub fn append_assistant_body(
        &mut self,
        message: AssistantMessage<'_>,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        self.transaction(ids, |this, ids| this.assistant(message, ids))
    }

    fn transaction(
        &mut self,
        ids: &mut Vec<u32>,
        append: impl FnOnce(&mut Self, &mut Vec<u32>) -> Result<(), Error>,
    ) -> Result<(), Error> {
        let start = ids.len();
        let result = append(self, ids);
        if result.is_err() {
            ids.truncate(start);
        }
        result
    }

    fn frame(&mut self, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        self.encoder.encode_into(text, Rendered, ids)
    }

    fn ordinary(&mut self, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        self.encoder.encode_into(text, Ordinary, ids)
    }

    fn message(&mut self, header: &str, text: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        self.frame(header, ids)?;
        self.ordinary(text, ids)?;
        self.frame(END, ids)
    }

    fn system(
        &mut self,
        instructions: &str,
        tools: &[&str],
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        let Some((first, rest)) = tools.split_first() else {
            return self.message(SYSTEM, instructions, ids);
        };
        self.frame(TOOLS_OPEN, ids)?;
        self.ordinary(first, ids)?;
        for tool in rest {
            self.frame("\n", ids)?;
            self.ordinary(tool, ids)?;
        }
        self.frame(TOOLS_CLOSE, ids)?;
        if !instructions.is_empty() {
            self.frame("\n\n", ids)?;
            self.ordinary(instructions, ids)?;
        }
        self.frame(END, ids)
    }

    fn results(&mut self, results: &[&str], ids: &mut Vec<u32>) -> Result<(), Error> {
        let Some((first, rest)) = results.split_first() else {
            return Ok(());
        };
        self.frame("<|im_start|>user\n<tool_response>\n", ids)?;
        self.ordinary(first.trim(), ids)?;
        for result in rest {
            self.frame("\n</tool_response>\n<tool_response>\n", ids)?;
            self.ordinary(result.trim(), ids)?;
        }
        self.frame("\n</tool_response><|im_end|>\n", ids)
    }

    fn assistant(
        &mut self,
        message: AssistantMessage<'_>,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        if let Some(reasoning) = message.reasoning {
            let reasoning = reasoning.trim();
            if reasoning.is_empty() {
                self.frame(NO_THINKING, ids)?;
            } else {
                self.frame(THINK_START, ids)?;
                self.ordinary(reasoning, ids)?;
                self.frame(THINK_END, ids)?;
            }
        }
        let text = message.text.trim();
        self.ordinary(text, ids)?;
        for (i, call) in message.calls.iter().enumerate() {
            self.frame(
                match (i, text.is_empty()) {
                    (0, true) => "<tool_call>",
                    (0, false) => "\n\n<tool_call>",
                    _ => "\n<tool_call>",
                },
                ids,
            )?;
            self.named_tag("\n<function=", call.name, ids)?;
            for argument in call.arguments {
                self.named_tag("<parameter=", argument.name, ids)?;
                self.ordinary(argument.value, ids)?;
                self.frame("\n</parameter>\n", ids)?;
            }
            self.frame("</function>\n</tool_call>", ids)?;
        }
        self.frame(END, ids)
    }

    fn named_tag(&mut self, prefix: &str, name: &str, ids: &mut Vec<u32>) -> Result<(), Error> {
        if name.is_empty()
            || name
                .chars()
                .any(|c| matches!(c, '<' | '>') || c.is_control())
        {
            return Err(Error::InvalidChatName);
        }
        // Give the tokenizer the entire tag so BPE can merge punctuation and name bytes.
        self.tag.clear();
        self.tag
            .try_reserve(prefix.len() + name.len() + 2)
            .map_err(Error::EncodeAllocation)?;
        self.tag.push_str(prefix);
        self.tag.push_str(name);
        self.tag.push_str(">\n");
        self.encoder.encode_into(&self.tag, Ordinary, ids)
    }
}

const fn scaffold(thinking: Thinking) -> &'static str {
    match thinking {
        Thinking::Disabled => NO_THINKING,
        Thinking::Enabled => THINK_START,
    }
}
