use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::ops::Range;
use std::os::fd::{AsFd, AsRawFd};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;

use hashbrown::DefaultHashBuilder;
use sha2::{Digest, Sha256};

use crate::{CheckpointFailure, MAX_CONTEXT, VOCAB_SIZE};

/// Byte length of the only GGUF accepted by `Model::load`.
pub const CHECKPOINT_BYTES: usize = 529_296_960;
/// Revision of the publisher's GGUF repository.
pub const CHECKPOINT_REVISION: &str = "17bb36aa29c58fcde8e321aaaad3f2f7372aa655";
/// SHA-256 bytes of the pinned GGUF, in digest order.
pub const CHECKPOINT_SHA256: [u8; 32] = [
    0x48, 0x2d, 0xb2, 0xdf, 0xdb, 0xc8, 0xab, 0x7d, 0xb3, 0xd3, 0x21, 0x6f, 0xd8, 0xef, 0x07, 0x1d,
    0x73, 0x81, 0xdd, 0x85, 0x47, 0xaf, 0xf9, 0x93, 0x3b, 0xc0, 0x33, 0x12, 0x83, 0x9d, 0x4d, 0x83,
];
pub(crate) const TENSOR_COUNT: usize = 320;
const METADATA_COUNT: usize = METADATA_FIELDS.len();
pub(crate) const MERGE_COUNT: usize = 247_587;
const ALIGNMENT: usize = 32;
const DATA_OFFSET: usize = 10_961_216;
const TENSOR_BYTES: usize = CHECKPOINT_BYTES - DATA_OFFSET;
const Q6_LAYERS: [usize; 10] = [0, 1, 2, 5, 8, 14, 17, 20, 21, 22];

const CHECKPOINT_SNAPSHOT: SnapshotSpec = SnapshotSpec {
    header_len: DATA_OFFSET,
    tensor_len: TENSOR_BYTES,
    // SHA-256 of the first DATA_OFFSET bytes of the verified publisher file.
    header_sha256: [
        0xcf, 0x30, 0xe4, 0xd3, 0xed, 0xde, 0x83, 0x84, 0x0e, 0x1a, 0x58, 0x5e, 0x76, 0xaf, 0x11,
        0x80, 0x80, 0xd4, 0x99, 0xaf, 0x36, 0x01, 0x64, 0x5d, 0x77, 0x1b, 0x9a, 0x74, 0x56, 0xe2,
        0x5f, 0x54,
    ],
    sha256: CHECKPOINT_SHA256,
};

pub(crate) struct Artifact {
    pub(crate) weights: Weights,
    pub(crate) text: TextMetadata,
}

pub(crate) struct Weights {
    /// Only the GGUF tensor data; the plan's offsets are relative to these bytes.
    pub(crate) bytes: Vec<u8>,
    pub(crate) plan: Plan,
}

pub(crate) struct TextMetadata {
    header: Vec<u8>,
    offsets: TextOffsets,
}

impl TextMetadata {
    pub(crate) fn tokens(&self) -> impl ExactSizeIterator<Item = Result<&str, CheckpointFailure>> {
        strings(&self.header, self.offsets.tokens.clone(), VOCAB_SIZE)
    }

    pub(crate) fn merges(&self) -> impl ExactSizeIterator<Item = Result<&str, CheckpointFailure>> {
        strings(&self.header, self.offsets.merges.clone(), MERGE_COUNT)
    }

    pub(crate) fn template(&self) -> Result<&str, CheckpointFailure> {
        let frame = &self.offsets.template;
        std::str::from_utf8(&self.header[frame.clone()])
            .map_err(|source| invalid_utf8(frame.start, source))
    }
}

struct TextOffsets {
    tokens: Range<usize>,
    merges: Range<usize>,
    template: Range<usize>,
}

fn strings(
    header: &[u8],
    frame: Range<usize>,
    count: usize,
) -> impl ExactSizeIterator<Item = Result<&str, CheckpointFailure>> {
    let end = frame.end;
    let mut cursor = Cursor {
        remaining: &header[frame],
        end,
    };
    (0..count).map(move |_| cursor.string())
}

#[derive(Clone, Copy)]
pub(crate) struct Plan {
    pub(crate) embedding: Tensor,
    pub(crate) final_norm: Tensor,
    pub(crate) layers: [Layer; 24],
}

#[derive(Clone, Copy)]
pub(crate) struct Layer {
    pub(crate) input_norm: Tensor,
    pub(crate) post_norm: Tensor,
    pub(crate) gate: Tensor,
    pub(crate) up: Tensor,
    pub(crate) down: Tensor,
    pub(crate) mixer: Mixer,
}

#[derive(Clone, Copy)]
pub(crate) enum Mixer {
    Gdn(Gdn),
    Attention(Attention),
}

#[derive(Clone, Copy)]
pub(crate) struct Gdn {
    pub(crate) qkv: Tensor,
    pub(crate) z: Tensor,
    pub(crate) alpha: Tensor,
    pub(crate) beta: Tensor,
    pub(crate) out: Tensor,
    pub(crate) conv: Tensor,
    pub(crate) dt_bias: Tensor,
    pub(crate) a: Tensor,
    pub(crate) norm: Tensor,
}

#[derive(Clone, Copy)]
pub(crate) struct Attention {
    pub(crate) q: Tensor,
    pub(crate) k: Tensor,
    pub(crate) v: Tensor,
    pub(crate) out: Tensor,
    pub(crate) q_norm: Tensor,
    pub(crate) k_norm: Tensor,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Tensor {
    offset: u32,
    rows: u32,
    k: u16,
    pub(crate) kind: Kind,
}

const _: () = assert!(size_of::<Tensor>() == 12 && VOCAB_SIZE <= u32::MAX as usize);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Kind {
    F32,
    Q4,
    Q6,
}

impl Kind {
    pub(crate) const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::Q4 => 144,
            Self::Q6 => 210,
        }
    }

    const fn block_elements(self) -> usize {
        match self {
            Self::F32 => 1,
            Self::Q4 | Self::Q6 => 256,
        }
    }
}

impl Tensor {
    pub(crate) const fn new(offset: u32, k: u16, rows: u32, kind: Kind) -> Self {
        Self {
            offset,
            rows,
            k,
            kind,
        }
    }

    pub(crate) const fn offset(self) -> usize {
        self.offset as usize
    }

    pub(crate) const fn rows(self) -> usize {
        self.rows as usize
    }

    pub(crate) const fn k(self) -> usize {
        self.k as usize
    }

    pub(crate) const fn row_bytes(self) -> usize {
        self.k() / self.kind.block_elements() * self.kind.block_bytes()
    }

    pub(crate) const fn byte_len(self) -> usize {
        self.row_bytes() * self.rows()
    }

    pub(crate) const fn byte_range(self) -> Range<usize> {
        // The narrow dimensions and offset keep the end within 64-bit usize.
        self.offset()..self.offset() + self.byte_len()
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn set_offset(&mut self, offset: u32) {
        self.offset = offset;
    }
}

pub(crate) fn verify(path: &Path) -> Result<(), CheckpointFailure> {
    read_checkpoint(path, None, None)
}

pub(crate) fn load(path: &Path) -> Result<Artifact, CheckpointFailure> {
    let mut header = Vec::new();
    let mut bytes = Vec::new();
    read_checkpoint(path, Some(&mut header), Some(&mut bytes))?;
    let (offsets, mut cursor) = read_metadata(&header)?;
    let plan = read_plan(&mut cursor, bytes.len())?;
    Ok(Artifact {
        weights: Weights { bytes, plan },
        text: TextMetadata { header, offsets },
    })
}

pub(crate) fn load_text(path: &Path) -> Result<TextMetadata, CheckpointFailure> {
    let mut header = Vec::new();
    read_checkpoint(path, Some(&mut header), None)?;
    // The full digest already pins the directory; only inference needs its plan.
    let (offsets, _) = read_metadata(&header)?;
    Ok(TextMetadata { header, offsets })
}

fn read_checkpoint(
    path: &Path,
    header: Option<&mut Vec<u8>>,
    tensors: Option<&mut Vec<u8>>,
) -> Result<(), CheckpointFailure> {
    // Reject special files without blocking on a FIFO or acquiring a
    // controlling terminal when opening a PTY slave.
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NONBLOCK | libc::O_NOCTTY)
        .open(path)?;
    let metadata = file.metadata()?;
    if !metadata.is_file() {
        return Err(CheckpointFailure::NotRegularFile);
    }
    if metadata.len() != CHECKPOINT_BYTES as u64 {
        return Err(CheckpointFailure::WrongLength {
            actual: metadata.len(),
        });
    }
    snapshot_fd(&mut file, &CHECKPOINT_SNAPSHOT, header, tensors)
}

struct SnapshotSpec {
    header_len: usize,
    tensor_len: usize,
    header_sha256: [u8; 32],
    sha256: [u8; 32],
}

fn snapshot_fd(
    reader: &mut (impl Read + AsFd),
    spec: &SnapshotSpec,
    header: Option<&mut Vec<u8>>,
    tensors: Option<&mut Vec<u8>>,
) -> Result<(), CheckpointFailure> {
    // The reader must be unbuffered: the EOF probe and direct reads share its offset.
    snapshot(reader, spec, header, tensors, append_fd)
}

fn snapshot<R: Read>(
    reader: &mut R,
    spec: &SnapshotSpec,
    header: Option<&mut Vec<u8>>,
    tensors: Option<&mut Vec<u8>>,
    mut append: impl FnMut(&mut R, &mut Vec<u8>, usize) -> io::Result<()>,
) -> Result<(), CheckpointFailure> {
    let mut scratch = Vec::new();
    let mut hasher = Sha256::new();
    hash_section(
        reader,
        0..spec.header_len,
        header,
        &mut scratch,
        &mut hasher,
        &mut append,
    )?;
    // Finalize a copy so the full-file hash continues without re-reading the header.
    let actual: [u8; 32] = hasher.clone().finalize().into();
    if actual != spec.header_sha256 {
        return Err(CheckpointFailure::HeaderDigestMismatch);
    }
    // A matching header is not sufficient; every mode checks the payload too.
    let payload = spec.header_len..spec.header_len + spec.tensor_len;
    hash_section(
        reader,
        payload,
        tensors,
        &mut scratch,
        &mut hasher,
        &mut append,
    )?;
    if retry_interrupted(|| reader.read(&mut [0]))? != 0 {
        return Err(CheckpointFailure::TrailingBytes);
    }
    let actual: [u8; 32] = hasher.finalize().into();
    if actual != spec.sha256 {
        return Err(CheckpointFailure::DigestMismatch);
    }
    Ok(())
}

fn retry_interrupted<T>(mut read: impl FnMut() -> io::Result<T>) -> io::Result<T> {
    loop {
        match read() {
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            result => return result,
        }
    }
}

fn append_fd(reader: &mut impl AsFd, bytes: &mut Vec<u8>, limit: usize) -> io::Result<()> {
    let fd = reader.as_fd();
    let start = bytes.len();
    let mut spare = &mut bytes.spare_capacity_mut()[..limit];
    while !spare.is_empty() {
        let count = retry_interrupted(|| {
            // SAFETY: fd stays open and the spare capacity is writable. read
            // initializes at most the requested number of bytes.
            let n = unsafe { libc::read(fd.as_raw_fd(), spare.as_mut_ptr().cast(), spare.len()) };
            if n < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(n as usize)
            }
        })?;
        if count == 0 {
            break;
        }
        spare = &mut spare[count..];
    }
    let initialized = limit - spare.len();
    // SAFETY: successful reads initialized exactly this prefix of spare capacity.
    unsafe { bytes.set_len(start + initialized) };
    Ok(())
}

fn hash_section<R>(
    reader: &mut R,
    mut range: Range<usize>,
    retained: Option<&mut Vec<u8>>,
    scratch: &mut Vec<u8>,
    hasher: &mut Sha256,
    append: &mut impl FnMut(&mut R, &mut Vec<u8>, usize) -> io::Result<()>,
) -> Result<(), CheckpointFailure> {
    const RETAIN_CHUNK: usize = 1024 * 1024;
    const STREAM_CHUNK: usize = 128 * 1024;
    let discard = retained.is_none();
    let (bytes, chunk, capacity) = match retained {
        Some(bytes) => (bytes, RETAIN_CHUNK, range.len()),
        None => (scratch, STREAM_CHUNK, range.len().min(STREAM_CHUNK)),
    };
    bytes.try_reserve_exact(capacity)?;
    while !range.is_empty() {
        let chunk = range.len().min(chunk);
        let start = bytes.len();
        append(reader, bytes, chunk)?;
        let read = bytes.len() - start;
        range.start += read;
        if read != chunk {
            return Err(CheckpointFailure::Truncated {
                bytes_read: range.start,
            });
        }
        hasher.update(&bytes[start..]);
        if discard {
            bytes.clear();
        }
    }
    Ok(())
}

fn invalid(message: impl Into<Cow<'static, str>>) -> CheckpointFailure {
    CheckpointFailure::InvalidMetadata(message.into())
}

fn invalid_utf8(start: usize, source: std::str::Utf8Error) -> CheckpointFailure {
    CheckpointFailure::InvalidMetadataUtf8 {
        offset: start + source.valid_up_to(),
        source,
    }
}

struct Cursor<'a> {
    remaining: &'a [u8],
    end: usize,
}

impl<'a> Cursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            remaining: bytes,
            end: bytes.len(),
        }
    }

    fn pos(&self) -> usize {
        self.end - self.remaining.len()
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], CheckpointFailure> {
        let (bytes, remaining) = self.remaining.split_at_checked(len).ok_or_else(|| {
            if self.pos().checked_add(len).is_none() {
                invalid("offset overflow")
            } else {
                invalid("truncated GGUF header")
            }
        })?;
        self.remaining = remaining;
        Ok(bytes)
    }

    fn take_array<const N: usize>(&mut self) -> Result<[u8; N], CheckpointFailure> {
        let (bytes, remaining) = self
            .remaining
            .split_first_chunk::<N>()
            .ok_or_else(|| invalid("truncated GGUF header"))?;
        self.remaining = remaining;
        Ok(*bytes)
    }

    fn u32(&mut self) -> Result<u32, CheckpointFailure> {
        Ok(u32::from_le_bytes(self.take_array()?))
    }

    fn usize(&mut self) -> Result<usize, CheckpointFailure> {
        usize::try_from(u64::from_le_bytes(self.take_array()?))
            .map_err(|_| invalid("integer does not fit usize"))
    }

    fn string_bytes(&mut self) -> Result<&'a [u8], CheckpointFailure> {
        let len = self.usize()?;
        self.take(len)
    }

    fn string(&mut self) -> Result<&'a str, CheckpointFailure> {
        let bytes = self.string_bytes()?;
        std::str::from_utf8(bytes).map_err(|source| invalid_utf8(self.pos() - bytes.len(), source))
    }

    fn array(&mut self, kind: u32, count: usize) -> Result<(), CheckpointFailure> {
        if self.u32()? != kind || self.usize()? != count {
            return Err(invalid("unexpected GGUF array element type or count"));
        }
        Ok(())
    }

    fn strings(&mut self, count: usize) -> Result<Range<usize>, CheckpointFailure> {
        self.array(8, count)?;
        let start = self.pos();
        // Frame each string here; the tokenizer iterators validate UTF-8
        // when yielding the pieces to Text::new.
        for _ in 0..count {
            self.string_bytes()?;
        }
        Ok(start..self.pos())
    }
}

#[derive(Clone, Copy)]
enum MetadataValue {
    U32(u32),
    F32(f32),
    Str(&'static str),
    Tokens,
    Merges,
    TokenTypes,
    ChatTemplate,
    RopeSections,
    RecurrentLayers,
}

// Sorted by key. The lookup index is also the key's bit in the seen mask.
const METADATA_FIELDS: &[(&str, MetadataValue)] = {
    use MetadataValue::*;
    &[
        ("general.architecture", Str("qwen35")),
        ("general.file_type", U32(15)),
        ("general.name", Str("BotPsy 0.8B")),
        ("general.quantization_version", U32(2)),
        ("general.size_label", Str("752M")),
        ("general.type", Str("model")),
        ("quantize.imatrix.chunks_count", U32(481)),
        ("quantize.imatrix.entries_count", U32(186)),
        ("qwen35.attention.head_count", U32(8)),
        ("qwen35.attention.head_count_kv", U32(2)),
        ("qwen35.attention.key_length", U32(256)),
        ("qwen35.attention.layer_norm_rms_epsilon", F32(1e-6)),
        ("qwen35.attention.recurrent_layers", RecurrentLayers),
        ("qwen35.attention.value_length", U32(256)),
        ("qwen35.block_count", U32(24)),
        ("qwen35.context_length", U32(MAX_CONTEXT as u32)),
        ("qwen35.embedding_length", U32(1024)),
        ("qwen35.feed_forward_length", U32(3584)),
        ("qwen35.full_attention_interval", U32(4)),
        ("qwen35.rope.dimension_count", U32(64)),
        ("qwen35.rope.dimension_sections", RopeSections),
        ("qwen35.rope.freq_base", F32(1e7)),
        ("qwen35.ssm.conv_kernel", U32(4)),
        ("qwen35.ssm.group_count", U32(16)),
        ("qwen35.ssm.inner_size", U32(2048)),
        ("qwen35.ssm.state_size", U32(128)),
        ("qwen35.ssm.time_step_rank", U32(16)),
        ("tokenizer.chat_template", ChatTemplate),
        ("tokenizer.ggml.eos_token_id", U32(248_046)),
        ("tokenizer.ggml.merges", Merges),
        ("tokenizer.ggml.model", Str("gpt2")),
        ("tokenizer.ggml.padding_token_id", U32(248_044)),
        ("tokenizer.ggml.pre", Str("qwen35")),
        ("tokenizer.ggml.token_type", TokenTypes),
        ("tokenizer.ggml.tokens", Tokens),
    ]
};
const _: () = assert!(METADATA_COUNT <= u64::BITS as usize);

fn metadata(cursor: &mut Cursor<'_>) -> Result<TextOffsets, CheckpointFailure> {
    use MetadataValue::*;
    let mut seen = 0_u64;
    let (mut tokens, mut merges, mut template) = (None, None, None);
    for _ in 0..METADATA_COUNT {
        let key = cursor.string()?;
        let index = METADATA_FIELDS
            .binary_search_by_key(&key, |&(name, _)| name)
            .map_err(|_| invalid(format!("unknown metadata key {key}")))?;
        let bit = 1_u64 << index;
        if seen & bit != 0 {
            return Err(invalid(format!("duplicate metadata key {key}")));
        }
        seen |= bit;
        let kind = cursor.u32()?;
        let matches = match (METADATA_FIELDS[index].1, kind) {
            (Tokens, 9) => {
                tokens = Some(cursor.strings(VOCAB_SIZE)?);
                true
            }
            (Merges, 9) => {
                merges = Some(cursor.strings(MERGE_COUNT)?);
                true
            }
            (TokenTypes, 9) => {
                cursor.array(5, VOCAB_SIZE)?;
                cursor.take(4 * VOCAB_SIZE)?;
                true
            }
            (ChatTemplate, 8) => {
                let value = cursor.string_bytes()?;
                let end = cursor.pos();
                template = Some(end - value.len()..end);
                true
            }
            (RopeSections, 9) => {
                cursor.array(5, 4)?;
                [11, 11, 10, 0].map(u32::to_le_bytes).as_flattened() == cursor.take(16)?
            }
            (RecurrentLayers, 9) => {
                cursor.array(7, 24)?;
                cursor
                    .take(24)?
                    .iter()
                    .enumerate()
                    .all(|(i, &v)| v == u8::from(i % 4 != 3))
            }
            (U32(expected), 4) => cursor.u32()? == expected,
            (F32(expected), 6) => cursor.u32()? == expected.to_bits(),
            (Str(expected), 8) => cursor.string()? == expected,
            _ => false,
        };
        if !matches {
            return Err(invalid(format!(
                "unexpected metadata type or value for {key}"
            )));
        }
    }
    Ok(TextOffsets {
        tokens: tokens.ok_or_else(|| invalid("missing tokenizer tokens"))?,
        merges: merges.ok_or_else(|| invalid("missing tokenizer merges"))?,
        template: template.ok_or_else(|| invalid("missing tokenizer chat template"))?,
    })
}

struct Directory<'a>(HashMap<&'a str, Tensor, DefaultHashBuilder>);

impl<'a> Directory<'a> {
    fn read(cursor: &mut Cursor<'a>, tensor_len: usize) -> Result<Self, CheckpointFailure> {
        // The pinned digest is verified before parsing, so the index does not
        // need the standard map's collision-resistant hash.
        let mut entries = HashMap::with_hasher(DefaultHashBuilder::default());
        entries.try_reserve(TENSOR_COUNT)?;
        let mut ordered_end = Some(0);
        for _ in 0..TENSOR_COUNT {
            let name = cursor.string()?;
            let rank = cursor.u32()?;
            let (k, rows) = match rank {
                1 => (cursor.usize()?, 1),
                2 => (cursor.usize()?, cursor.usize()?),
                _ => return Err(invalid(format!("invalid rank for {name}"))),
            };
            // This checkpoint encodes single-row tensors as vectors. Once
            // checked, the row count uniquely determines the rank.
            if rank == 2 && rows == 1 {
                return Err(invalid(format!(
                    "unexpected rank 2 for single-row tensor {name}"
                )));
            }
            let kind = match cursor.u32()? {
                0 => Kind::F32,
                12 => Kind::Q4,
                14 => Kind::Q6,
                _ => return Err(invalid(format!("unsupported tensor type for {name}"))),
            };
            let offset = cursor.usize()?;
            if k == 0
                || k > 6144
                || rows == 0
                || rows > VOCAB_SIZE
                || k % kind.block_elements() != 0
                || offset % ALIGNMENT != 0
            {
                return Err(invalid(format!("invalid dimensions or offset for {name}")));
            }
            let stored_offset = u32::try_from(offset)
                .map_err(|_| invalid(format!("tensor {name} extends past EOF")))?;
            let tensor = Tensor::new(stored_offset, k as u16, rows as u32, kind);
            if entries.insert(name, tensor).is_some() {
                return Err(invalid(format!("duplicate tensor {name}")));
            }
            // Check bounds even after the directory falls out of offset order.
            let end = bounded_tensor_end(name, &tensor, tensor_len)?;
            ordered_end = ordered_end
                .filter(|&previous| offset >= previous)
                .map(|_| end);
        }
        if ordered_end.is_none() {
            // Exactly TENSOR_COUNT distinct entries were inserted, or we already returned.
            let mut tensors = entries.iter();
            let mut ranges: [_; TENSOR_COUNT] = std::array::from_fn(|_| {
                let (&name, tensor) = tensors.next().unwrap();
                (name, tensor)
            });
            reject_overlaps(&mut ranges)?;
        }
        Ok(Self(entries))
    }

    fn tensor(
        &mut self,
        name: &str,
        kind: Kind,
        k: usize,
        rows: usize,
    ) -> Result<Tensor, CheckpointFailure> {
        let tensor = self
            .0
            .remove(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        if (tensor.kind, tensor.k(), tensor.rows()) != (kind, k, rows) {
            return Err(invalid(format!(
                "incorrect tensor type or shape for {name}"
            )));
        }
        Ok(tensor)
    }

    fn layer(&mut self, idx: usize) -> Result<Layer, CheckpointFailure> {
        use Kind::{F32, Q4, Q6};
        let q6_gdn = Q6_LAYERS.contains(&idx);
        let q6_attention = matches!(idx, 11 | 23);
        const NAME_LEN: usize = "blk.23.post_attention_norm.weight".len();
        let mut name = [0; NAME_LEN];
        let mut spare = name.as_mut_slice();
        write!(spare, "blk.{idx}.").expect("GGUF layer prefix fits");
        let prefix_len = NAME_LEN - spare.len();
        let mut take = |suffix: &str, kind, k, rows| {
            let end = prefix_len + suffix.len();
            name[prefix_len..end].copy_from_slice(suffix.as_bytes());
            let name = std::str::from_utf8(&name[..end]).expect("GGUF layer name is valid UTF-8");
            self.tensor(name, kind, k, rows)
        };
        Ok(Layer {
            input_norm: take("attn_norm.weight", F32, 1024, 1)?,
            post_norm: take("post_attention_norm.weight", F32, 1024, 1)?,
            gate: take("ffn_gate.weight", Q4, 1024, 3584)?,
            up: take("ffn_up.weight", Q4, 1024, 3584)?,
            down: take(
                "ffn_down.weight",
                if q6_gdn || q6_attention { Q6 } else { Q4 },
                3584,
                1024,
            )?,
            mixer: if idx % 4 == 3 {
                Mixer::Attention(Attention {
                    q: take("attn_q.weight", Q4, 1024, 4096)?,
                    k: take("attn_k.weight", Q4, 1024, 512)?,
                    v: take(
                        "attn_v.weight",
                        if q6_attention { Q6 } else { Q4 },
                        1024,
                        512,
                    )?,
                    out: take("attn_output.weight", Q4, 2048, 1024)?,
                    q_norm: take("attn_q_norm.weight", F32, 256, 1)?,
                    k_norm: take("attn_k_norm.weight", F32, 256, 1)?,
                })
            } else {
                Mixer::Gdn(Gdn {
                    qkv: take("attn_qkv.weight", if q6_gdn { Q6 } else { Q4 }, 1024, 6144)?,
                    z: take("attn_gate.weight", Q4, 1024, 2048)?,
                    alpha: take("ssm_alpha.weight", Q4, 1024, 16)?,
                    beta: take("ssm_beta.weight", Q4, 1024, 16)?,
                    out: take("ssm_out.weight", Q4, 2048, 1024)?,
                    conv: take("ssm_conv1d.weight", F32, 4, 6144)?,
                    dt_bias: take("ssm_dt.bias", F32, 16, 1)?,
                    a: take("ssm_a", F32, 16, 1)?,
                    norm: take("ssm_norm.weight", F32, 128, 1)?,
                })
            },
        })
    }

    fn plan(mut self) -> Result<Plan, CheckpointFailure> {
        let embedding = self.tensor("token_embd.weight", Kind::Q6, 1024, VOCAB_SIZE)?;
        let final_norm = self.tensor("output_norm.weight", Kind::F32, 1024, 1)?;
        let mut layers = [self.layer(0)?; 24];
        for (idx, layer) in layers.iter_mut().enumerate().skip(1) {
            *layer = self.layer(idx)?;
        }
        if !self.0.is_empty() {
            return Err(invalid("unrecognized tensors in the GGUF directory"));
        }
        Ok(Plan {
            embedding,
            final_norm,
            layers,
        })
    }
}

fn bounded_tensor_end(
    name: &str,
    tensor: &Tensor,
    tensor_len: usize,
) -> Result<usize, CheckpointFailure> {
    let end = tensor.byte_range().end;
    if end > tensor_len {
        return Err(invalid(format!("tensor {name} extends past EOF")));
    }
    Ok(end)
}

fn reject_overlaps(tensors: &mut [(&str, &Tensor)]) -> Result<(), CheckpointFailure> {
    // Equal starts overlap; break ties by name so the error does not depend
    // on hash-map iteration order.
    tensors.sort_unstable_by_key(|&(name, tensor)| (tensor.offset, name));
    // Bounds were checked while reading the directory. In start order, any
    // overlap has a witness among neighboring nonempty ranges.
    for [(_, left), (name, right)] in tensors.array_windows::<2>() {
        if left.byte_range().end > right.offset() {
            return Err(invalid(format!("tensor {name} overlaps another tensor")));
        }
    }
    Ok(())
}

fn read_metadata(header: &[u8]) -> Result<(TextOffsets, Cursor<'_>), CheckpointFailure> {
    let mut cursor = Cursor::new(header);
    if cursor.take(4)? != b"GGUF" || cursor.u32()? != 3 {
        return Err(invalid("expected little-endian GGUF v3"));
    }
    if cursor.usize()? != TENSOR_COUNT || cursor.usize()? != METADATA_COUNT {
        return Err(invalid("unexpected GGUF metadata or tensor count"));
    }
    let text = metadata(&mut cursor)?;
    Ok((text, cursor))
}

fn read_plan(cursor: &mut Cursor<'_>, tensor_len: usize) -> Result<Plan, CheckpointFailure> {
    let directory = Directory::read(cursor, tensor_len)?;
    let padding = (ALIGNMENT - cursor.pos() % ALIGNMENT) % ALIGNMENT;
    if cursor.take(padding)?.iter().any(|&b| b != 0) {
        return Err(invalid("nonzero GGUF directory padding"));
    }
    if cursor.pos() != DATA_OFFSET {
        return Err(invalid("unexpected GGUF tensor data offset"));
    }
    directory.plan()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn metadata_header() -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3_u32.to_le_bytes());
        bytes.extend((TENSOR_COUNT as u64).to_le_bytes());
        bytes.extend((METADATA_COUNT as u64).to_le_bytes());
        bytes
    }

    fn write_string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }

    #[test]
    fn parser_rejects_invalid_or_truncated_metadata() {
        for (key, kind, message) in [
            (
                "general.file_type",
                4_u32,
                "unexpected metadata type or value",
            ),
            (
                "tokenizer.ggml.tokens",
                4,
                "unexpected metadata type or value",
            ),
            ("unknown.key", 4, "unknown metadata key"),
        ] {
            let mut bytes = metadata_header();
            write_string(&mut bytes, key);
            bytes.extend(kind.to_le_bytes());
            bytes.extend(14_u32.to_le_bytes());
            assert!(matches!(
                read_metadata(&bytes),
                Err(CheckpointFailure::InvalidMetadata(Cow::Owned(msg)))
                    if msg.contains(message) && msg.ends_with(key)
            ));
        }
        let mut bytes = metadata_header();
        write_string(&mut bytes, "general.file_type");
        bytes.extend(4_u32.to_le_bytes());
        bytes.extend([15, 0, 0]);
        assert!(matches!(
            read_metadata(&bytes),
            Err(CheckpointFailure::InvalidMetadata(Cow::Borrowed(
                "truncated GGUF header"
            )))
        ));
    }

    #[test]
    fn parser_rejects_duplicate_metadata_in_unsorted_input() {
        let mut bytes = metadata_header();
        // The input order need not match the schema's lexical order.
        write_string(&mut bytes, "tokenizer.ggml.pre");
        bytes.extend(8_u32.to_le_bytes());
        write_string(&mut bytes, "qwen35");
        write_string(&mut bytes, "general.file_type");
        bytes.extend(4_u32.to_le_bytes());
        bytes.extend(15_u32.to_le_bytes());
        write_string(&mut bytes, "tokenizer.ggml.pre");
        assert!(
            matches!(read_metadata(&bytes), Err(CheckpointFailure::InvalidMetadata(msg))
                if msg == "duplicate metadata key tokenizer.ggml.pre")
        );
    }

    #[test]
    fn checkpoint_modes_reject_directories_and_wrong_size_regular_files() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for error in [load(root).err(), load_text(root).err(), verify(root).err()] {
            assert!(matches!(error, Some(CheckpointFailure::NotRegularFile)));
        }
        let manifest = root.join("Cargo.toml");
        let expected = manifest.metadata().unwrap().len();
        for error in [
            load(&manifest).err(),
            load_text(&manifest).err(),
            verify(&manifest).err(),
        ] {
            assert!(
                matches!(error, Some(CheckpointFailure::WrongLength { actual }) if actual == expected)
            );
        }
    }

    #[test]
    fn rejecting_a_terminal_does_not_acquire_it() {
        use std::ffi::{CStr, OsStr};
        use std::os::fd::{FromRawFd, OwnedFd};
        use std::os::unix::{ffi::OsStrExt, process::CommandExt};
        use std::process::Command;

        const SLAVE: &str = "BOTPSY_TEST_CHECKPOINT_PTY";
        if let Some(path) = std::env::var_os(SLAVE) {
            let assert_no_terminal = || {
                let error = std::fs::File::open("/dev/tty").unwrap_err();
                assert_eq!(error.raw_os_error(), Some(libc::ENXIO));
            };
            assert_no_terminal();
            assert!(matches!(
                verify(Path::new(&path)),
                Err(CheckpointFailure::NotRegularFile)
            ));
            assert_no_terminal();
            return;
        }

        // Keep the master open while the verifier runs in a separate session.
        let fd = unsafe { libc::posix_openpt(libc::O_RDWR | libc::O_NOCTTY | libc::O_CLOEXEC) };
        assert!(fd >= 0, "allocate PTY: {}", io::Error::last_os_error());
        let _master = unsafe { OwnedFd::from_raw_fd(fd) };
        assert_eq!(unsafe { libc::grantpt(fd) }, 0);
        assert_eq!(unsafe { libc::unlockpt(fd) }, 0);
        let mut name = [0; 128];
        assert_eq!(
            unsafe { libc::ptsname_r(fd, name.as_mut_ptr(), name.len()) },
            0
        );
        let path = OsStr::from_bytes(unsafe { CStr::from_ptr(name.as_ptr()) }.to_bytes());

        let mut child = Command::new(std::env::current_exe().unwrap());
        child.env(SLAVE, path).args([
            "--exact",
            "artifact::tests::rejecting_a_terminal_does_not_acquire_it",
        ]);
        // setsid is async-signal-safe and isolates the probe from the test runner.
        unsafe {
            child.pre_exec(|| {
                if libc::setsid() < 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }
        let result = child.output().unwrap();
        assert!(
            result.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr),
        );
    }

    // Full load, tokenizer-only load, and integrity-only verification.
    const RETENTION_MODES: [(bool, bool); 3] = [(true, true), (true, false), (false, false)];

    fn snapshot_spec(data: &[u8], header_len: usize) -> SnapshotSpec {
        SnapshotSpec {
            header_len,
            tensor_len: data.len() - header_len,
            header_sha256: Sha256::digest(&data[..header_len]).into(),
            sha256: Sha256::digest(data).into(),
        }
    }

    fn snapshot_read(
        reader: &mut impl Read,
        spec: &SnapshotSpec,
        header: Option<&mut Vec<u8>>,
        tensors: Option<&mut Vec<u8>>,
    ) -> Result<(), CheckpointFailure> {
        snapshot(reader, spec, header, tensors, |reader, bytes, limit| {
            reader.take(limit as u64).read_to_end(bytes)?;
            Ok(())
        })
    }

    fn with_source<T>(contents: &[u8], read: impl FnOnce(&mut io::PipeReader) -> T) -> T {
        let (input, mut output) = io::pipe().unwrap();
        std::thread::scope(|scope| {
            scope.spawn(move || {
                for chunk in contents.chunks(4093) {
                    output.write_all(chunk).unwrap();
                }
            });
            // Close the read end before the scope waits for the writer, even on panic.
            let mut input = input;
            read(&mut input)
        })
    }

    #[test]
    fn wrong_header_is_rejected_before_tensor_bytes_are_read() {
        let spec = snapshot_spec(b"headerpayload", 6);
        for (keep_header, keep_tensors) in RETENTION_MODES {
            with_source(b"Headerpayload", |input| {
                let mut header = Vec::new();
                let mut tensors = Vec::new();
                assert!(matches!(
                    snapshot_fd(
                        input,
                        &spec,
                        keep_header.then_some(&mut header),
                        keep_tensors.then_some(&mut tensors)
                    ),
                    Err(CheckpointFailure::HeaderDigestMismatch)
                ));
                let mut remaining = [0; 7];
                input.read_exact(&mut remaining).unwrap();
                assert_eq!(&remaining, b"payload");
            });
        }
    }

    #[test]
    fn snapshot_reports_early_eof_and_rejects_trailing_data() {
        let data = b"content";
        let spec = snapshot_spec(data, 3);
        for (keep_header, keep_tensors) in RETENTION_MODES {
            for len in [0, 2, spec.header_len, data.len() - 1] {
                let short = &data[..len];
                with_source(short, |input| {
                    let mut header = Vec::new();
                    let mut tensors = Vec::new();
                    assert!(matches!(
                        snapshot_fd(input, &spec, keep_header.then_some(&mut header), keep_tensors.then_some(&mut tensors)),
                        Err(CheckpointFailure::Truncated { bytes_read }) if bytes_read == len
                    ));
                });
            }
            with_source(b"content!unread", |input| {
                let mut header = Vec::new();
                let mut tensors = Vec::new();
                assert!(matches!(
                    snapshot_fd(
                        input,
                        &spec,
                        keep_header.then_some(&mut header),
                        keep_tensors.then_some(&mut tensors)
                    ),
                    Err(CheckpointFailure::TrailingBytes)
                ));
                let mut remaining = [0; 6];
                input.read_exact(&mut remaining).unwrap();
                assert_eq!(&remaining, b"unread");
            });
        }
    }

    #[test]
    fn snapshot_retries_interruptions_and_preserves_explicit_read_errors() {
        // Even an I/O error of kind UnexpectedEof must not be mistaken for
        // the reader returning zero bytes, whether in the body or after it.
        struct FaultyEnd(bool);
        impl Read for FaultyEnd {
            fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
                if std::mem::replace(&mut self.0, true) {
                    Err(io::Error::new(io::ErrorKind::UnexpectedEof, "read fault"))
                } else {
                    Err(io::ErrorKind::Interrupted.into())
                }
            }
        }

        let data = b"header and payload";
        let spec = snapshot_spec(data, 6);
        for (keep_header, keep_tensors) in RETENTION_MODES {
            for len in [3, spec.header_len + 1, data.len()] {
                let mut input = (&data[..len]).chain(FaultyEnd(false));
                let mut header = Vec::new();
                let mut tensors = Vec::new();
                assert!(matches!(
                    snapshot_read(&mut input, &spec, keep_header.then_some(&mut header), keep_tensors.then_some(&mut tensors)),
                    Err(CheckpointFailure::Io(error))
                        if error.kind() == io::ErrorKind::UnexpectedEof && error.to_string() == "read fault"
                ));
            }
        }
    }

    #[test]
    fn snapshot_fd_preserves_read_errors_after_partial_input() {
        use std::os::unix::net::UnixStream;

        let data = b"header and payload";
        let spec = snapshot_spec(data, 6);
        for (keep_header, keep_tensors) in RETENTION_MODES {
            for len in [3, spec.header_len + 1, data.len()] {
                let (mut input, mut output) = UnixStream::pair().unwrap();
                input.set_nonblocking(true).unwrap();
                output.write_all(&data[..len]).unwrap();
                // The peer remains open, so exhausting available bytes is
                // an OS error, not EOF, even during the trailing-byte check.
                let mut header = Vec::new();
                let mut tensors = Vec::new();
                assert!(matches!(
                    snapshot_fd(
                        &mut input,
                        &spec,
                        keep_header.then_some(&mut header),
                        keep_tensors.then_some(&mut tensors),
                    ),
                    Err(CheckpointFailure::Io(error)) if error.raw_os_error() == Some(libc::EAGAIN)
                ));
            }
        }
    }

    #[test]
    fn snapshot_hashes_multiple_chunks_and_owns_the_bytes() {
        let header_len = 128 * 1024 + 23;
        let tensor_len = 1024 * 1024 + 17;
        let mut data = vec![0xa1; header_len + tensor_len];
        data[header_len - 1] = 0x5c;
        data[header_len] = 0xc5;
        *data.last_mut().unwrap() = 0x3b;
        let spec = snapshot_spec(&data, header_len);
        let mut tensors = Vec::new();
        let mut header = Vec::new();
        with_source(&data, |input| {
            snapshot_fd(input, &spec, Some(&mut header), Some(&mut tensors))
        })
        .unwrap();
        let mut text_only = Vec::new();
        with_source(&data, |input| {
            snapshot_fd(input, &spec, Some(&mut text_only), None)
        })
        .unwrap();
        with_source(&data, |input| snapshot_fd(input, &spec, None, None)).unwrap();
        assert_eq!(header, data[..header_len]);
        assert_eq!(text_only, header);
        assert_eq!(tensors, data[header_len..]);
        assert_eq!(tensors.capacity(), tensor_len);
        *data.last_mut().unwrap() ^= 0xff;
        for (keep_header, keep_tensors) in RETENTION_MODES {
            let short = &data[..data.len() - 1];
            let mut retained_header = Vec::new();
            let mut retained_tensors = Vec::new();
            assert!(matches!(
                with_source(short, |input| {
                    snapshot_fd(input, &spec, keep_header.then_some(&mut retained_header), keep_tensors.then_some(&mut retained_tensors))
                }),
                Err(CheckpointFailure::Truncated { bytes_read }) if bytes_read == data.len() - 1
            ));
            retained_header.clear();
            retained_tensors.clear();
            assert!(matches!(
                with_source(&data, |input| snapshot_fd(
                    input,
                    &spec,
                    keep_header.then_some(&mut retained_header),
                    keep_tensors.then_some(&mut retained_tensors)
                )),
                Err(CheckpointFailure::DigestMismatch)
            ));
        }
        data.fill(0);
        assert_eq!(header.last(), Some(&0x5c));
        assert_eq!(tensors.first(), Some(&0xc5));
        assert_eq!(tensors.last(), Some(&0x3b));
    }

    #[test]
    fn string_arrays_are_bounded_and_exclude_their_header() {
        let mut bytes = Vec::new();
        bytes.extend(8_u32.to_le_bytes());
        bytes.extend(1_u64.to_le_bytes());
        bytes.extend(2_u64.to_le_bytes());
        bytes.extend(b"hi");
        let range = Cursor::new(&bytes).strings(1).unwrap();
        assert_eq!(range, 12..22);
        assert_eq!(strings(&bytes, range, 1).next().unwrap().unwrap(), "hi");
        assert!(Cursor::new(&bytes).strings(2).is_err());
        assert!(Cursor::new(&bytes[..21]).strings(1).is_err());
        assert!(Cursor::new(&bytes).array(5, 1).is_err());
        bytes[21] = 0xff;
        let range = Cursor::new(&bytes).strings(1).unwrap();
        assert!(matches!(
            strings(&bytes, range, 1).next(),
            Some(Err(CheckpointFailure::InvalidMetadataUtf8 { offset: 21, source }))
                if source.valid_up_to() == 1 && source.error_len() == Some(1)
        ));
        bytes[12..20].fill(0xff);
        assert!(Cursor::new(&bytes).strings(1).is_err());
    }

    #[test]
    fn chat_template_reports_the_file_offset_of_an_incomplete_scalar() {
        let metadata = TextMetadata {
            header: b"other metadata:\nhello \xe2\x82".to_vec(),
            offsets: TextOffsets {
                tokens: 0..0,
                merges: 0..0,
                template: 16..24,
            },
        };
        let failure = metadata.template().unwrap_err();
        assert!(
            matches!(failure, CheckpointFailure::InvalidMetadataUtf8 { offset: 22, source }
                if source.valid_up_to() == 6 && source.error_len().is_none())
        );
        let source = std::error::Error::source(&failure).unwrap();
        assert!(source.is::<std::str::Utf8Error>());
    }

    #[test]
    fn vocabulary_iterator_preserves_original_spellings_and_count() {
        use crate::ORDINARY_VOCAB_SIZE;

        let mut header = Vec::new();
        header.extend(8_u32.to_le_bytes());
        header.extend((VOCAB_SIZE as u64).to_le_bytes());
        for id in 0..VOCAB_SIZE {
            let spelling = match id {
                0 => "Ġhello",
                ORDINARY_VOCAB_SIZE => "😀",
                id if id + 1 == ORDINARY_VOCAB_SIZE => "Ġ",
                _ => "a",
            };
            write_string(&mut header, spelling);
        }
        let tokens = Cursor::new(&header).strings(VOCAB_SIZE).unwrap();
        let metadata = TextMetadata {
            header,
            offsets: TextOffsets {
                tokens,
                merges: 0..0,
                template: 0..0,
            },
        };
        let mut tokens = metadata.tokens();
        assert_eq!(tokens.len(), VOCAB_SIZE);
        assert_eq!(tokens.next().unwrap().unwrap(), "Ġhello");
        assert_eq!(tokens.nth(ORDINARY_VOCAB_SIZE - 2).unwrap().unwrap(), "Ġ");
        assert_eq!(tokens.next().unwrap().unwrap(), "😀");
        assert_eq!(tokens.len(), VOCAB_SIZE - ORDINARY_VOCAB_SIZE - 1);
    }

    #[test]
    fn directory_checks_shapes_and_ranges_before_building_the_plan() {
        let tensor_len = TENSOR_COUNT * ALIGNMENT;
        let mut rows: [_; TENSOR_COUNT] = std::array::from_fn(|i| (i, i * ALIGNMENT));
        let read = |rows: &[(usize, usize)], first_tensor_rows: u64| {
            let mut bytes = Vec::new();
            for &(id, offset) in rows {
                let name = format!("tensor_{id}");
                bytes.extend((name.len() as u64).to_le_bytes());
                bytes.extend(name.as_bytes());
                let rank = if id == 0 { 2_u32 } else { 1 };
                bytes.extend(rank.to_le_bytes());
                bytes.extend(1_u64.to_le_bytes()); // Dimension
                if rank == 2 {
                    bytes.extend(first_tensor_rows.to_le_bytes());
                }
                bytes.extend(0_u32.to_le_bytes()); // F32
                bytes.extend((offset as u64).to_le_bytes());
            }
            Directory::read(&mut Cursor::new(&bytes), tensor_len).map(drop)
        };
        assert!(read(&rows, 2).is_ok());
        rows[1].0 = rows[2].0;
        assert!(matches!(
            read(&rows, 2),
            Err(CheckpointFailure::InvalidMetadata(msg)) if msg == "duplicate tensor tensor_2"
        ));
        rows[1].0 = 1;
        assert!(matches!(
            read(&rows, 1),
            Err(CheckpointFailure::InvalidMetadata(msg))
                if msg == "unexpected rank 2 for single-row tensor tensor_0"
        ));
        for invalid_offset in [tensor_len, 1_usize << 32] {
            rows[TENSOR_COUNT - 1].1 = invalid_offset;
            assert!(matches!(
                read(&rows, 2),
                Err(CheckpointFailure::InvalidMetadata(msg)) if msg.ends_with("extends past EOF")
            ));
        }
        rows[TENSOR_COUNT - 1].1 = tensor_len - ALIGNMENT;

        rows.swap(0, TENSOR_COUNT - 1);
        assert!(read(&rows, 2).is_ok());
        let (_, offset) = &mut rows[2];
        let old = std::mem::replace(offset, tensor_len);
        assert!(matches!(
            read(&rows[..3], 2),
            Err(CheckpointFailure::InvalidMetadata(msg)) if msg == "tensor tensor_2 extends past EOF"
        ));
        rows[2].1 = old;
        rows[1].1 = rows[2].1;
        assert!(matches!(
            read(&rows, 2),
            Err(CheckpointFailure::InvalidMetadata(msg)) if msg == "tensor tensor_2 overlaps another tensor"
        ));
    }

    #[test]
    fn tensor_lookup_preserves_one_and_two_digit_layer_names() {
        let norm = Tensor {
            offset: 0,
            k: 1024,
            rows: 1,
            kind: Kind::F32,
        };
        for (idx, input, post, missing) in [
            (
                9,
                "blk.9.attn_norm.weight",
                "blk.9.post_attention_norm.weight",
                "missing tensor blk.9.ffn_gate.weight",
            ),
            (
                23,
                "blk.23.attn_norm.weight",
                "blk.23.post_attention_norm.weight",
                "missing tensor blk.23.ffn_gate.weight",
            ),
        ] {
            let mut directory = Directory([(input, norm), (post, norm)].into_iter().collect());
            assert!(matches!(
                directory.layer(idx),
                Err(CheckpointFailure::InvalidMetadata(msg)) if msg == missing
            ));
            assert!(directory.0.is_empty());
        }
    }

    #[test]
    fn tensor_ranges_are_payload_relative_and_reject_overlap_or_out_of_bounds() {
        let baseline = Tensor {
            offset: 0,
            k: 256,
            rows: 1,
            kind: Kind::Q4,
        };
        assert_eq!(baseline.byte_len(), 144);
        assert_eq!(
            Tensor {
                kind: Kind::Q6,
                rows: 2,
                ..baseline
            }
            .byte_len(),
            420
        );
        assert_eq!(
            Tensor {
                kind: Kind::F32,
                ..baseline
            }
            .byte_len(),
            1024
        );
        let second = Tensor {
            offset: 160,
            ..baseline
        };
        assert!(reject_overlaps(&mut [("second", &second), ("first", &baseline)]).is_ok());
        let overlap = Tensor {
            offset: 128,
            ..baseline
        };
        assert!(reject_overlaps(&mut [("first", &baseline), ("overlap", &overlap)]).is_err());
        for mut same_start in [
            [("first", &baseline), ("second", &baseline)],
            [("second", &baseline), ("first", &baseline)],
        ] {
            assert!(matches!(
                reject_overlaps(&mut same_start),
                Err(CheckpointFailure::InvalidMetadata(msg)) if msg == "tensor second overlaps another tensor"
            ));
        }
        for offset in [192, u32::MAX] {
            let second = Tensor { offset, ..baseline };
            assert!(bounded_tensor_end("second", &second, 304).is_err());
        }
    }
}
