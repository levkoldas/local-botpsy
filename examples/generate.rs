use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use botpsy::chat::{ChatMessage, Thinking};
use botpsy::{Backend, DecodeMode, EncodeMode, MAX_CONTEXT, Model, Sampler, SessionOptions, Stop};
use clap::Parser;

#[path = "support/cli.rs"]
mod cli;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(
    name = "generate",
    about = "Generate text from the pinned BotPsy checkpoint"
)]
struct Options {
    /// Pinned GGUF checkpoint
    #[arg(long, value_name = "PATH")]
    model: PathBuf,
    /// User prompt (use --prompt=TEXT if it starts with a hyphen)
    #[arg(long, value_name = "TEXT")]
    prompt: String,
    #[command(flatten)]
    backend: cli::BackendArgs,
    /// Maximum generated tokens
    #[arg(long, value_name = "N", default_value_t = 64, value_parser = output_tokens)]
    tokens: usize,
    /// Select the highest-scoring token instead of sampling
    #[arg(long)]
    greedy: bool,
    /// Encode the prompt without the chat wrapper
    #[arg(long)]
    raw: bool,
}

fn output_tokens(value: &str) -> std::result::Result<usize, String> {
    value
        .parse::<usize>()
        .ok()
        .filter(|count| (1..MAX_CONTEXT).contains(count))
        .ok_or_else(|| {
            format!(
                "expected 1..={} tokens, leaving room for a prompt",
                MAX_CONTEXT - 1
            )
        })
}

fn context_len(prompt: usize, output: usize) -> Result<usize> {
    if prompt == 0 {
        return Err("the prompt encoded to no tokens".into());
    }
    prompt.checked_add(output).filter(|&n| n <= MAX_CONTEXT)
        .ok_or_else(|| format!("prompt ({prompt} tokens) and output ({output} tokens) exceed {MAX_CONTEXT} positions").into())
}

fn run(opts: Options, backend: Backend) -> Result<()> {
    let model = Model::load(&opts.model, backend)?;
    let tokenizer = model.tokenizer();
    let ids = {
        let prompt = opts.prompt;
        let mut ids = Vec::new();
        if opts.raw {
            tokenizer
                .encoder()
                .encode_into(&prompt, EncodeMode::Ordinary, &mut ids)?;
        } else {
            let mut chat = tokenizer.chat_encoder();
            chat.append(ChatMessage::User(&prompt), &mut ids)?;
            chat.append_generation_prompt(Thinking::Enabled, &mut ids)?;
        }
        ids
    };
    let mut session = model.new_session(SessionOptions {
        context_len: context_len(ids.len(), opts.tokens)?,
        sampler: if opts.greedy {
            Sampler::Greedy
        } else {
            Sampler::default()
        },
        ..SessionOptions::default()
    })?;
    session.append(&ids)?;
    drop(ids);
    let mut decoder = tokenizer.decoder(DecodeMode::SkipSpecial);
    let mut text = String::new();
    let mut output = io::stdout().lock();
    let mut tokens = [0; 4];
    let mut remaining = opts.tokens;
    while remaining > 0 {
        let limit = remaining.min(tokens.len());
        let generated = session.generate(&mut tokens[..limit])?;
        decoder.push(&tokens[..generated.written], &mut text)?;
        if !text.is_empty() {
            output.write_all(text.as_bytes())?;
            output.flush()?;
            text.clear();
        }
        remaining -= generated.written;
        if generated.stop != Stop::OutputFull {
            break;
        }
    }
    decoder.finish(&mut text)?;
    output.write_all(text.as_bytes())?;
    output.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    let opts = Options::parse();
    if opts.raw && opts.prompt.is_empty() {
        cli::usage_error::<Options>("--raw requires a nonempty prompt").exit();
    }
    let backend = opts
        .backend
        .resolve()
        .unwrap_or_else(|e| cli::usage_error::<Options>(e).exit());
    match run(opts, backend) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("generate: {err}");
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
    fn preserves_non_utf8_model_paths_and_rejects_duplicate_values() {
        let path = OsString::from_vec(vec![b'm', 0xff]);
        let args = [
            "generate".into(),
            "--model".into(),
            path.clone(),
            "--backend=cpu".into(),
            "--prompt=--words".into(),
        ];
        let opts = Options::try_parse_from(args.clone()).unwrap();
        assert_eq!(opts.model.as_os_str(), path);
        assert_eq!(opts.prompt, "--words");
        assert!(
            Options::try_parse_from(args.into_iter().chain(["--prompt=different".into()])).is_err()
        );
    }

    #[test]
    fn rejects_zero_output_and_does_not_consume_a_flag_as_the_prompt() {
        let prefix = ["generate", "--model", "model.gguf", "--backend=cpu"];
        assert!(
            Options::try_parse_from(prefix.into_iter().chain(["--prompt=hello", "--tokens=0"]))
                .is_err()
        );
        assert!(Options::try_parse_from(prefix.into_iter().chain(["--prompt", "--raw"])).is_err());
    }

    #[test]
    fn reserves_exact_space_for_prompt_and_generation_without_truncation() {
        assert_eq!(context_len(2, 64).unwrap(), 66);
        assert_eq!(context_len(8192, 2).unwrap(), 8194);
        assert_eq!(context_len(MAX_CONTEXT - 1, 1).unwrap(), MAX_CONTEXT);
        assert!(context_len(MAX_CONTEXT, 1).is_err());
        assert!(context_len(0, 1).is_err());
        assert!(context_len(usize::MAX, 1).is_err());
    }
}
