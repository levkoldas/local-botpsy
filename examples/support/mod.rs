use botpsy::{Generation, Stop, VOCAB_SIZE, lab::CpuInteger};

#[derive(Clone, Copy, clap::ValueEnum)]
pub enum IntegerVariant {
    Avx2,
    Vnni,
}

impl From<IntegerVariant> for CpuInteger {
    fn from(variant: IntegerVariant) -> Self {
        match variant {
            IntegerVariant::Avx2 => Self::Avx2,
            IntegerVariant::Vnni => Self::Vnni,
        }
    }
}

pub fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut encoded = String::with_capacity(2 * bytes.len());
    for &byte in bytes {
        encoded.push(DIGITS[(byte >> 4) as usize] as char);
        encoded.push(DIGITS[(byte & 15) as usize] as char);
    }
    encoded
}

pub fn is_stop_token(id: u32) -> bool {
    matches!(id, 248_044 | 248_046)
}

// These probes start live and leave more context than the request can fill.
pub fn check_generation_count(result: Generation, requested: usize) -> Result<(), &'static str> {
    if result.written == 0
        || result.written > requested
        || (result.stop == Stop::OutputFull && result.written != requested)
        || result.stop == Stop::ContextFull
    {
        return Err("inconsistent generated count or stop for available context");
    }
    Ok(())
}

pub fn check_generation_output(
    output: &[u32],
    requested: usize,
    result: Generation,
) -> Result<(), &'static str> {
    check_generation_count(result, requested)?;
    let Some((tokens, suffix)) = output.split_at_checked(result.written) else {
        return Err("generated count exceeds output slots");
    };
    let (&last, prefix) = tokens.split_last().unwrap();
    if last as usize >= VOCAB_SIZE
        || prefix
            .iter()
            .any(|&id| id as usize >= VOCAB_SIZE || is_stop_token(id))
        || is_stop_token(last) != (result.stop == Stop::EndOfSequence)
        || suffix.iter().any(|&id| id != u32::MAX)
    {
        return Err("invalid generated IDs, inconsistent EOS, or overwritten output suffix");
    }
    Ok(())
}
