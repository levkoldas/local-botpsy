use std::collections::TryReserveError;
use std::hash::BuildHasher;
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::Arc;

use aho_corasick::{AhoCorasick, MatchKind};
use hashbrown::{DefaultHashBuilder, HashTable, hash_table::Entry};

use crate::{
    CheckpointError, CheckpointFailure, DecodeMode, EncodeMode, Error, ORDINARY_VOCAB_SIZE,
    VOCAB_SIZE,
    artifact::{self, TextMetadata},
};

const END_ADDED: usize = 248_077;
const PIECE_BITS: u32 = 24;
const MERGE_BITS: u32 = 18;
const PIECE_UTF8: u32 = 1 << (PIECE_BITS - 1);
const PIECE_MASK: u32 = PIECE_UTF8 - 1;
// Exact size after inverting the GPT-2 alphabet and copying the literal
// strings of the authenticated GGUF vocabulary.
const DECODED_PIECE_BYTES: usize = 1_846_157;
const _: () = assert!(DECODED_PIECE_BYTES <= PIECE_MASK as usize);

mod bpe;
use bpe::{OrdinaryBpe, ParsedMerges, Scratch};

/// The pinned BotPsy tokenizer and chat template. Clones share the same tables.
#[derive(Clone)]
pub struct Tokenizer(Arc<Text>);

impl Tokenizer {
    /// Verify the full pinned GGUF and load its tokenizer without building a
    /// tensor plan, retaining weights, or initializing a backend.
    /// File, integrity, and metadata failures return a [`CheckpointError`].
    pub fn open(path: &Path) -> Result<Self, CheckpointError> {
        artifact::load_text(path)
            .and_then(Self::from_metadata)
            .map_err(|failure| CheckpointError::at_path(path, failure))
    }

    pub(crate) fn from_metadata(metadata: TextMetadata) -> Result<Self, CheckpointFailure> {
        Text::new(metadata).map(|text| Self(Arc::new(text)))
    }

    /// The checkpoint's template, verbatim. The caller renders it.
    pub fn chat_template(&self) -> &str {
        &self.0.template
    }

    /// Encode a complete text segment without an implicit BOS.
    /// Reports output or working-buffer reservation failures as [`Error::EncodeAllocation`].
    pub fn encode(&self, text: &str, mode: EncodeMode) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::new();
        self.0
            .append_ids(text, mode, &mut ids, &mut Scratch::default())
            .map_err(Error::EncodeAllocation)?;
        Ok(ids)
    }

    /// Create an encoder with reusable scratch and shared ownership of the tokenizer tables.
    pub fn encoder(&self) -> Encoder {
        Encoder {
            text: Arc::clone(&self.0),
            scratch: Scratch::default(),
        }
    }

    /// Borrow the exact piece represented by one token, without allocating.
    ///
    /// Byte-level tokens may contain only part of a UTF-8 character.
    /// Control tokens are returned verbatim. For filtered or lossy text,
    /// use [`Self::decode`] or [`Self::decoder`].
    ///
    /// Returns [`Error::InvalidToken`] if `id` is outside the vocabulary.
    pub fn token_piece(&self, id: u32) -> Result<TokenPiece<'_>, Error> {
        self.0.piece(id)
    }

    /// Whether [`DecodeMode::SkipSpecial`] omits this token ID.
    ///
    /// This is independent of streaming UTF-8 buffering: a visible token can
    /// emit no text until a later push. Tool-call and thinking tags are visible.
    ///
    /// Returns [`Error::InvalidToken`] if `id` is outside the vocabulary.
    pub const fn is_hidden_control(&self, id: u32) -> Result<bool, Error> {
        if id >= VOCAB_SIZE as u32 {
            return Err(Error::InvalidToken(id));
        }
        Ok(is_hidden_control(id))
    }

    /// Decode a whole sequence, replacing invalid UTF-8 with U+FFFD.
    /// `SkipSpecial` omits hidden control tokens, not visible tool or thinking tags.
    pub fn decode(&self, ids: &[u32], mode: DecodeMode) -> Result<String, Error> {
        let mut out = String::new();
        self.decode_into(ids, mode, &mut out)?;
        Ok(out)
    }

    /// Replace `out` with decoded text, reusing its buffer and amortizing growth.
    /// Invalid UTF-8 is replaced with U+FFFD. An invalid token ID leaves `out` unchanged.
    /// If growing the buffer during multi-piece UTF-8 repair fails, `out` is emptied
    /// but keeps its buffer. Other reservation failures leave the text unchanged.
    /// Use [`Self::decoder`] when a UTF-8 character may span calls.
    pub fn decode_into(
        &self,
        ids: &[u32],
        mode: DecodeMode,
        out: &mut String,
    ) -> Result<(), Error> {
        self.0.decode_into(ids, mode, out)
    }

    /// Decode successive token batches with shared ownership of the tokenizer tables.
    pub fn decoder(&self, mode: DecodeMode) -> Decoder {
        Decoder {
            text: Arc::clone(&self.0),
            mode,
            tail: Utf8Tail::default(),
        }
    }
}

/// The decoded bytes of one vocabulary entry, borrowed from the tokenizer.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TokenPiece<'a> {
    bytes: &'a [u8],
    utf8: bool,
}

impl<'a> TokenPiece<'a> {
    /// The exact byte sequence, which may contain an incomplete UTF-8 character.
    pub const fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    /// Borrow the text if this piece is valid UTF-8 on its own.
    /// Uses the vocabulary's validity flag instead of scanning the bytes again.
    pub fn as_str(&self) -> Option<&'a str> {
        if self.utf8 {
            // SAFETY: the packed flag is set only for bytes known to be valid UTF-8.
            Some(unsafe { std::str::from_utf8_unchecked(self.bytes) })
        } else {
            None
        }
    }
}

/// Encodes independent text segments with reusable working memory.
///
/// The encoder can outlive the source [`Tokenizer`]. Scratch grows on demand
/// and is retained until [`Self::release_scratch`] or drop. No normalization
/// or merge crosses a call boundary.
pub struct Encoder {
    text: Arc<Text>,
    scratch: Scratch,
}

impl Encoder {
    /// Release this encoder's normalization and merge buffers, keeping its tokenizer.
    pub fn release_scratch(&mut self) {
        self.scratch = Scratch::default();
    }

    /// Append the segment's token IDs without an implicit BOS.
    /// On [`Error::EncodeAllocation`], leaves the existing IDs unchanged.
    pub fn encode_into(
        &mut self,
        text: &str,
        mode: EncodeMode,
        ids: &mut Vec<u32>,
    ) -> Result<(), Error> {
        let start = ids.len();
        if let Err(error) = self.text.append_ids(text, mode, ids, &mut self.scratch) {
            ids.truncate(start);
            return Err(Error::EncodeAllocation(error));
        }
        Ok(())
    }
}

struct Text {
    ordinary: OrdinaryBpe,
    added: AhoCorasick,
    // Compact ID-ordered table of decoded bytes. Individual pieces can be invalid UTF-8.
    pieces: Vec<u8>,
    offsets: PackedOffsets<PIECE_BITS>,
    template: String,
}

// Read two adjacent fixed-width fields with one little-endian load.
struct PackedOffsets<const BITS: u32>(Vec<u8>);

impl<const BITS: u32> PackedOffsets<BITS> {
    const MASK: u64 = (1 << BITS) - 1;

    fn padded_len(count: usize) -> usize {
        // Pad just enough for the last 64-bit read.
        (count - 2) * BITS as usize / 8 + size_of::<u64>()
    }

    fn with_capacity(count: usize) -> Result<Self, TryReserveError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(Self::padded_len(count))?;
        Ok(Self(bytes))
    }

    fn pair(&self, index: u32) -> Option<[u32; 2]> {
        let bit = index as usize * BITS as usize;
        let byte = bit / 8;
        // Successive fields start at least one byte later, so insufficient
        // padding also detects a lookup past the last pair.
        let bytes = self.0.get(byte..byte + size_of::<u64>())?;
        let word = u64::from_le_bytes(bytes.try_into().unwrap());
        let pair = word >> (bit % 8);
        Some([
            (pair & Self::MASK) as u32,
            ((pair >> BITS) & Self::MASK) as u32,
        ])
    }
}

impl PackedOffsets<MERGE_BITS> {
    fn pack(offsets: &[u32]) -> Result<Self, TryReserveError> {
        if offsets.len() < 2 {
            return Ok(Self(Vec::new()));
        }
        // Four 18-bit fields occupy nine complete bytes.
        let (groups, tail) = offsets.as_chunks::<4>();
        let mut packed = Self::with_capacity(offsets.len())?;
        for &[a, b, c, d] in groups {
            let word = u128::from(a)
                | (u128::from(b) << MERGE_BITS)
                | (u128::from(c) << (2 * MERGE_BITS))
                | (u128::from(d) << (3 * MERGE_BITS));
            packed.0.extend_from_slice(&word.to_le_bytes()[..9]);
        }
        let mut word = 0_u64;
        for (index, &offset) in tail.iter().enumerate() {
            word |= u64::from(offset) << (index as u32 * MERGE_BITS);
        }
        let tail_bytes = (tail.len() * MERGE_BITS as usize).div_ceil(8);
        packed
            .0
            .extend_from_slice(&word.to_le_bytes()[..tail_bytes]);
        packed.0.resize(Self::padded_len(offsets.len()), 0);
        Ok(packed)
    }
}

impl PackedOffsets<PIECE_BITS> {
    fn push_offset(&mut self, offset: u32) {
        self.0.extend_from_slice(&offset.to_le_bytes()[..3]);
    }

    fn push_piece(&mut self, start: usize, utf8: bool) {
        self.push_offset(start as u32 | if utf8 { PIECE_UTF8 } else { 0 });
    }

    fn finish_pieces(&mut self, end: usize) {
        self.push_offset(end as u32);
        // The final pair is six bytes; complete its eight-byte read.
        self.0.extend_from_slice(&[0, 0]);
    }

    fn piece_bounds(&self, id: u32) -> Option<(std::ops::Range<usize>, bool)> {
        let [start, end] = self.pair(id)?;
        let range = (start & PIECE_MASK) as usize..(end & PIECE_MASK) as usize;
        Some((range, start & PIECE_UTF8 != 0))
    }
}

fn index_vocabulary<'a>(
    bytes: &'a [u8],
    offsets: &'a PackedOffsets<PIECE_BITS>,
    count: usize,
) -> Result<([u32; 256], impl Fn(&[u8], Option<u32>) -> Option<u32> + 'a), CheckpointFailure> {
    // Use the decoder's packed pieces as keys. Single bytes have their own
    // direct map; the temporary hash table only indexes longer pieces.
    let mut byte_ids = [u32::MAX; 256];
    let mut ids = HashTable::new();
    let hasher = DefaultHashBuilder::default();
    let piece = move |id: u32| {
        let (range, _) = offsets.piece_bounds(id).expect("ordinary vocabulary ID");
        &bytes[range]
    };
    let hash_id = |&id: &u32| hasher.hash_one(piece(id));
    ids.try_reserve(count, hash_id)
        .map_err(CheckpointFailure::VocabularyIndexAllocation)?;
    for id in 0..count as u32 {
        let spelling = piece(id);
        let duplicate = if let [byte] = *spelling {
            std::mem::replace(&mut byte_ids[usize::from(byte)], id) != u32::MAX
        } else {
            match ids.entry(
                hasher.hash_one(spelling),
                |&other| piece(other) == spelling,
                hash_id,
            ) {
                Entry::Vacant(entry) => {
                    entry.insert(id);
                    false
                }
                Entry::Occupied(_) => true,
            }
        };
        if duplicate {
            return Err(CheckpointFailure::InvalidMetadata(
                format!("duplicate ordinary tokenizer piece at ID {id}").into(),
            ));
        }
    }
    let lookup = move |spelling: &[u8], hint: Option<u32>| {
        if let Some(id) = hint
            && id < count as u32
            && piece(id) == spelling
        {
            return Some(id);
        }
        ids.find(hasher.hash_one(spelling), |&id| piece(id) == spelling)
            .copied()
    };
    Ok((byte_ids, lookup))
}

impl Text {
    fn new(metadata: TextMetadata) -> Result<Self, CheckpointFailure> {
        let template = metadata.template()?;
        let bad_size = || {
            CheckpointFailure::InvalidMetadata(
                "decoded tokenizer vocabulary size differs from the pinned GGUF".into(),
            )
        };

        let mut added = [""; END_ADDED - ORDINARY_VOCAB_SIZE];
        let mut pieces = Vec::new();
        pieces.try_reserve_exact(DECODED_PIECE_BYTES)?;
        let mut offsets = PackedOffsets::with_capacity(VOCAB_SIZE + 1)?;
        for (id, piece) in metadata.tokens().enumerate() {
            let piece = piece?;
            if piece.is_empty() {
                return Err(CheckpointFailure::InvalidMetadata(
                    format!("empty tokenizer piece at ID {id}").into(),
                ));
            }
            let start = pieces.len();
            let remaining = DECODED_PIECE_BYTES - start;
            // The spelling length is an upper bound. Only count scalars
            // when an ordinary spelling cannot be bounded by that length.
            if piece.len() > remaining
                && (id >= ORDINARY_VOCAB_SIZE || piece.chars().count() > remaining)
            {
                return Err(bad_size());
            }
            let utf8 = if id < ORDINARY_VOCAB_SIZE {
                let spelling = append_gpt2_bytes(piece, &mut pieces).ok_or_else(|| {
                    CheckpointFailure::InvalidMetadata(
                        format!("non-GPT-2 byte symbol in tokenizer piece at ID {id}").into(),
                    )
                })?;
                matches!(spelling, Gpt2Spelling::Ascii)
                    || std::str::from_utf8(&pieces[start..]).is_ok()
            } else {
                pieces.extend_from_slice(piece.as_bytes());
                if id < END_ADDED {
                    added[id - ORDINARY_VOCAB_SIZE] = piece;
                }
                // The GGUF iterator validated this literal before we copied it.
                true
            };
            offsets.push_piece(start, utf8);
        }
        if pieces.len() != DECODED_PIECE_BYTES {
            return Err(bad_size());
        }
        offsets.finish_pieces(pieces.len());

        let (byte_ids, lookup) = index_vocabulary(&pieces, &offsets, ORDINARY_VOCAB_SIZE)?;
        let merges = ParsedMerges::parse(byte_ids, lookup, metadata.merges())?;
        let added = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(added)
            .map_err(CheckpointFailure::TokenizerMatcher)?;
        let mut chat_template = String::new();
        chat_template.try_reserve_exact(template.len())?;
        chat_template.push_str(template);

        // No built text data borrows the original header. Release it before
        // allocating the dense and sparse merge tables.
        drop(metadata);
        let ordinary = merges.build()?;
        Ok(Self {
            ordinary,
            added,
            pieces,
            offsets,
            template: chat_template,
        })
    }

    fn append_ids(
        &self,
        text: &str,
        mode: EncodeMode,
        ids: &mut Vec<u32>,
        scratch: &mut Scratch,
    ) -> Result<(), TryReserveError> {
        let mut cursor = 0;
        // Split the original text before NFC so added tokens never enter ordinary BPE.
        if mode == EncodeMode::Rendered {
            for m in self.added.find_iter(text) {
                self.ordinary
                    .encode_into(&text[cursor..m.start()], ids, scratch)?;
                ids.try_reserve(1)?;
                ids.push((ORDINARY_VOCAB_SIZE + m.pattern().as_usize()) as u32);
                cursor = m.end();
            }
        }
        self.ordinary.encode_into(&text[cursor..], ids, scratch)
    }

    fn decode_into(&self, ids: &[u32], mode: DecodeMode, out: &mut String) -> Result<(), Error> {
        let skip_special = mode == DecodeMode::SkipSpecial;
        if let [id] = *ids {
            if skip_special && is_hidden_control(id) {
                out.clear();
                return Ok(());
            }
            let piece = self.piece(id)?;
            let bytes = piece.as_bytes();
            // A lone non-ASCII byte is one invalid span in a complete decode.
            if let Some(text) = piece
                .as_str()
                .or_else(|| (bytes.len() == 1).then_some(REPLACEMENT_UTF8))
            {
                reserve_decode_output(out, text.len(), out.capacity() != 0)?;
                out.clear();
                out.push_str(text);
                return Ok(());
            }
            return replace_lossy_piece(bytes, out);
        }
        // Validate and size the complete replacement before modifying the destination.
        let mut all_utf8 = PIECE_UTF8;
        let size = ids.iter().try_fold(0usize, |size, &id| {
            if skip_special && is_hidden_control(id) {
                return Ok(size);
            }
            let [start, end] = self.offsets.pair(id).ok_or(Error::InvalidToken(id))?;
            all_utf8 &= start;
            // The UTF-8 tag is above every offset bit and cannot affect
            // their difference modulo the offset field's width.
            let len = (end.wrapping_sub(start) & PIECE_MASK) as usize;
            size.checked_add(len).ok_or(Error::DecodeSizeOverflow)
        })?;
        if size == 0 {
            out.clear();
            return Ok(());
        }
        let reuse_buffer = out.capacity() != 0;
        reserve_decode_output(out, size, reuse_buffer)?;
        let mut bytes = std::mem::take(out).into_bytes();
        bytes.clear();
        let mut spare = &mut bytes.spare_capacity_mut()[..size];
        let mut visible = ids
            .iter()
            .copied()
            .filter(|&id| !skip_special || !is_hidden_control(id));
        let mut valid_prefix = size;
        if all_utf8 == 0 {
            // Independently valid pieces end on a scalar boundary. Record
            // where the first fragment starts while copying, rather than
            // validating those complete pieces again.
            for id in visible.by_ref() {
                let offset = size - spare.len();
                let (rest, valid) = self.copy_piece(id, spare);
                spare = rest;
                if !valid {
                    valid_prefix = offset;
                    break;
                }
            }
        }
        for id in visible {
            (spare, _) = self.copy_piece(id, spare);
        }
        let initialized = size - spare.len();
        debug_assert_eq!(initialized, size);
        // SAFETY: Each successful copy initialized its part of the reserved
        // row. Only that prefix is exposed to UTF-8 validation and repair.
        unsafe { bytes.set_len(initialized) };
        let repair = if all_utf8 == 0
            && let Some((valid, invalid)) = first_invalid_utf8(&bytes[valid_prefix..])
        {
            repair_utf8(&mut bytes, valid_prefix + valid, invalid, reuse_buffer)
        } else {
            Ok(())
        };
        if repair.is_err() {
            bytes.clear();
        }
        // SAFETY: All pieces before the suffix are valid UTF-8, and the
        // suffix was either validated/repaired or the buffer was cleared.
        *out = unsafe { String::from_utf8_unchecked(bytes) };
        repair
    }

    #[inline]
    fn copy_piece<'a>(
        &self,
        id: u32,
        spare: &'a mut [MaybeUninit<u8>],
    ) -> (&'a mut [MaybeUninit<u8>], bool) {
        let (range, utf8) = self.offsets.piece_bounds(id).expect("validated token ID");
        let len = range.len();
        if len != 0 {
            // One fixed-width copy replaces the length dispatch for short
            // pieces. Bytes past the piece stay in the unfilled output and
            // are overwritten by later pieces before the output is exposed.
            if len <= 8
                && let Some(dest) = spare.first_chunk_mut::<8>()
                && let Some(src) = self.pieces.get(range.start..range.start + 8)
            {
                dest.write_copy_of_slice(src);
            } else {
                spare[..len].write_copy_of_slice(&self.pieces[range]);
            }
        }
        (&mut spare[len..], utf8)
    }

    fn piece(&self, id: u32) -> Result<TokenPiece<'_>, Error> {
        let (range, utf8) = self
            .offsets
            .piece_bounds(id)
            .ok_or(Error::InvalidToken(id))?;
        Ok(TokenPiece {
            bytes: &self.pieces[range],
            utf8,
        })
    }
}

const REPLACEMENT_UTF8: &str = "\u{fffd}";

#[cold]
fn replace_lossy_piece(bytes: &[u8], out: &mut String) -> Result<(), Error> {
    let chunks = bytes.utf8_chunks();
    // A piece is bounded by the packed offset range; tripling it fits usize.
    let extra: usize = chunks
        .clone()
        .map(|chunk| {
            let invalid = chunk.invalid().len();
            if invalid == 0 {
                0
            } else {
                REPLACEMENT_UTF8.len() - invalid
            }
        })
        .sum();
    reserve_decode_output(out, bytes.len() + extra, out.capacity() != 0)?;
    out.clear();
    for chunk in chunks {
        out.push_str(chunk.valid());
        if !chunk.invalid().is_empty() {
            out.push_str(REPLACEMENT_UTF8);
        }
    }
    Ok(())
}

#[inline]
fn reserve_decode_output(out: &mut String, size: usize, reuse_buffer: bool) -> Result<(), Error> {
    let additional = size.saturating_sub(out.len());
    if reuse_buffer {
        out.try_reserve(additional)
    } else {
        out.try_reserve_exact(additional)
    }
    .map_err(Error::DecodeAllocation)
}

#[inline]
fn append_text(out: &mut String, text: &str) -> Result<(), TryReserveError> {
    out.try_reserve(text.len())?;
    out.push_str(text);
    Ok(())
}

const ASCII_SCAN_BLOCK: usize = 2048;
const UTF8_SIMD_MIN: usize = 256;
const UTF8_SCALAR_PROBE: usize = 64;

// Whole blocks use the standard library's bulk check. Bound the rescan
// for the exact edge to one block, then find it from the byte high bits.
const ASCII_EDGE_BLOCK: usize = 128;
const ASCII_HIGH_BITS: u64 = u64::from_le_bytes([0x80; size_of::<u64>()]);

fn ascii_prefix_len(bytes: &[u8]) -> usize {
    let (blocks, tail) = bytes.as_chunks::<ASCII_EDGE_BLOCK>();
    for (i, block) in blocks.iter().enumerate() {
        if !block.is_ascii() {
            return i * ASCII_EDGE_BLOCK + ascii_prefix_in_block(block);
        }
    }
    blocks.len() * ASCII_EDGE_BLOCK + ascii_prefix_in_block(tail)
}

#[inline]
fn ascii_prefix_in_block(bytes: &[u8]) -> usize {
    const WORD: usize = size_of::<u64>();
    let (words, tail) = bytes.as_chunks::<WORD>();
    for (i, word) in words.iter().enumerate() {
        let high = u64::from_le_bytes(*word) & ASCII_HIGH_BITS;
        if high != 0 {
            return i * WORD + high.trailing_zeros() as usize / u8::BITS as usize;
        }
    }
    words.len() * WORD + tail.iter().take_while(|b| b.is_ascii()).count()
}

fn ascii_suffix_len(bytes: &[u8]) -> usize {
    let (tail, blocks) = bytes.as_rchunks::<ASCII_EDGE_BLOCK>();
    for (i, block) in blocks.iter().rev().enumerate() {
        if !block.is_ascii() {
            return i * ASCII_EDGE_BLOCK + ascii_suffix_in_block(block);
        }
    }
    blocks.len() * ASCII_EDGE_BLOCK + ascii_suffix_in_block(tail)
}

#[inline]
fn ascii_suffix_in_block(bytes: &[u8]) -> usize {
    const WORD: usize = size_of::<u64>();
    let (tail, words) = bytes.as_rchunks::<WORD>();
    for (i, word) in words.iter().rev().enumerate() {
        let high = u64::from_le_bytes(*word) & ASCII_HIGH_BITS;
        if high != 0 {
            return i * WORD + high.leading_zeros() as usize / u8::BITS as usize;
        }
    }
    words.len() * WORD + tail.iter().rev().take_while(|b| b.is_ascii()).count()
}

// Return the valid prefix length and size of the first lossy replacement span.
fn first_invalid_utf8(bytes: &[u8]) -> Option<(usize, usize)> {
    if bytes.len() < UTF8_SIMD_MIN {
        return std::str::from_utf8(bytes).err().map(|error| {
            let valid = error.valid_up_to();
            let invalid = error.error_len().unwrap_or(bytes.len() - valid);
            (valid, invalid)
        });
    }
    // Dense errors usually appear before a SIMD block could help. If the
    // scalar probe cuts a character, resume at its lead, not at the cut.
    let start = match std::str::from_utf8(&bytes[..UTF8_SCALAR_PROBE]) {
        Ok(_) => UTF8_SCALAR_PROBE,
        Err(error) => {
            let valid = error.valid_up_to();
            if let Some(invalid) = error.error_len() {
                return Some((valid, invalid));
            }
            valid
        }
    };
    simdutf8::compat::from_utf8(&bytes[start..])
        .err()
        .map(|error| {
            let valid = start + error.valid_up_to();
            let invalid = error.error_len().unwrap_or(bytes.len() - valid);
            (valid, invalid)
        })
}

fn repair_utf8(
    bytes: &mut Vec<u8>,
    start: usize,
    invalid: usize,
    reuse_buffer: bool,
) -> Result<(), Error> {
    const REPLACEMENT: &[u8] = REPLACEMENT_UTF8.as_bytes();
    let suffix = start + invalid;
    let mut extra = REPLACEMENT.len() - invalid;
    let mut last_error_end = suffix;
    let remaining = &bytes[suffix..];
    // Trimming the ASCII suffix may make the final bad scalar incomplete
    // without changing the length of its invalid span.
    let mut remaining = &remaining[..remaining.len() - ascii_suffix_len(remaining)];
    // Each invalid span adds at most two bytes, so the expansion fits
    // usize (a Vec<u8> cannot contain more than isize::MAX bytes).
    let mut simd_end = suffix;
    // Keep using SIMD across long valid spans. A nearby error switches
    // the rest to scalar chunks so dense errors don't repeat the probe.
    while remaining.len() >= UTF8_SIMD_MIN {
        let Some((valid, invalid)) = first_invalid_utf8(remaining) else {
            remaining = &[];
            break;
        };
        let consumed = valid + invalid;
        last_error_end += consumed;
        extra += REPLACEMENT.len() - invalid;
        remaining = &remaining[consumed..];
        if valid < UTF8_SCALAR_PROBE {
            break;
        }
        simd_end = last_error_end;
    }
    for chunk in remaining.utf8_chunks() {
        let invalid = chunk.invalid().len();
        if invalid == 0 {
            break;
        }
        last_error_end += chunk.valid().len() + invalid;
        extra += REPLACEMENT.len() - invalid;
    }
    if extra != 0 {
        // Keep one-shot output compact, even if a single bad byte needs extra space.
        if reuse_buffer {
            bytes.try_reserve(extra)
        } else {
            bytes.try_reserve_exact(extra)
        }
        .map_err(Error::DecodeAllocation)?;
        let end = bytes.len();
        // Append the part of the shifted suffix that lands in spare capacity
        // directly, rather than zeroing it before copying it. Initialize only
        // the gap that the subsequent repair will use for expansion.
        let append = extra.min(end - suffix);
        bytes.resize(end + extra - append, 0);
        bytes.extend_from_within(end - append..end);
        bytes.copy_within(suffix..end - append, suffix + extra);
    }

    // The gap between read and write is exactly the remaining expansion.
    // After the last invalid span they meet at the already shifted valid suffix.
    let write = start + REPLACEMENT.len();
    bytes[start..write].copy_from_slice(REPLACEMENT);
    let end = last_error_end + extra;
    let (read, write) = rewrite_utf8_spans::<true>(bytes, suffix + extra, write, simd_end + extra);
    let (_, write) = rewrite_utf8_spans::<false>(bytes, read, write, end);
    debug_assert_eq!(write, end);
    Ok(())
}

#[inline(always)]
fn rewrite_utf8_spans<const SIMD: bool>(
    bytes: &mut [u8],
    mut read: usize,
    mut write: usize,
    end: usize,
) -> (usize, usize) {
    const REPLACEMENT: &[u8] = REPLACEMENT_UTF8.as_bytes();
    while read < end {
        let (valid, invalid) = if SIMD {
            // The sizing pass ended this range at the end of a complete
            // invalid span. Truncating there preserves its replacement length.
            first_invalid_utf8(&bytes[read..end]).unwrap()
        } else {
            let chunk = bytes[read..].utf8_chunks().next().unwrap();
            (chunk.valid().len(), chunk.invalid().len())
        };
        debug_assert_ne!(invalid, 0);
        if valid != 0 && read != write {
            bytes.copy_within(read..read + valid, write);
        }
        read += valid + invalid;
        write += valid;
        bytes[write..write + REPLACEMENT.len()].copy_from_slice(REPLACEMENT);
        write += REPLACEMENT.len();
    }
    (read, write)
}

/// Incremental UTF-8 decoding of token batches from a single tokenizer.
///
/// This can outlive the source [`Tokenizer`]. After `finish`, the accumulated
/// output matches [`Tokenizer::decode`] on the concatenated IDs passed to `push`.
#[must_use = "pass token batches to push and finish the stream"]
pub struct Decoder {
    text: Arc<Text>,
    mode: DecodeMode,
    tail: Utf8Tail,
}

impl Decoder {
    /// Append the complete characters from this batch to `out`.
    /// On error, leaves the output text and pending UTF-8 bytes unchanged;
    /// the output buffer may still have grown.
    pub fn push(&mut self, ids: &[u32], out: &mut String) -> Result<(), Error> {
        let start = out.len();
        let mut tail = self.tail;
        let skip_special = self.mode == DecodeMode::SkipSpecial;
        let result = ids.iter().try_for_each(|&id| {
            if skip_special && is_hidden_control(id) {
                return Ok(());
            }
            let piece = self.text.piece(id)?;
            let append = if let Some(text) = piece.as_str() {
                tail.push_text(text, out)
            } else {
                tail.push(piece.as_bytes(), out)
            };
            append.map_err(Error::DecodeAllocation)
        });
        if result.is_ok() {
            self.tail = tail;
        } else {
            out.truncate(start);
        }
        result
    }

    /// End the current sequence, replacing an incomplete final character with U+FFFD.
    /// On success, another push starts a new sequence. On error, nothing is appended
    /// and the pending bytes stay available for a retry.
    pub fn finish(&mut self, out: &mut String) -> Result<(), Error> {
        if self.tail.len != 0 {
            append_text(out, REPLACEMENT_UTF8).map_err(Error::DecodeAllocation)?;
            self.tail.len = 0;
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Default)]
struct Utf8Tail {
    bytes: [u8; 4],
    // An incomplete UTF-8 sequence holds at most three bytes.
    len: u8,
}

impl Utf8Tail {
    #[inline]
    fn push_text(&mut self, text: &str, out: &mut String) -> Result<(), TryReserveError> {
        if self.len == 0 {
            return append_text(out, text);
        }
        if !text.is_empty() {
            // Valid UTF-8 never starts with a continuation byte. Finish the
            // pending invalid span and append the valid piece without rescanning it.
            out.try_reserve(REPLACEMENT_UTF8.len() + text.len())?;
            out.push_str(REPLACEMENT_UTF8);
            out.push_str(text);
            self.len = 0;
        }
        Ok(())
    }

    fn push(&mut self, mut bytes: &[u8], out: &mut String) -> Result<(), TryReserveError> {
        if self.len != 0 {
            let pending = usize::from(self.len);
            let copied = match bytes {
                [] => return Ok(()),
                [byte] => {
                    self.bytes[pending] = *byte;
                    1
                }
                _ => {
                    // A validated incomplete scalar starts with 2–4 one bits.
                    let width = self.bytes[0].leading_ones() as usize;
                    let copied = bytes.len().min(width - pending);
                    self.bytes[pending..pending + copied].copy_from_slice(&bytes[..copied]);
                    copied
                }
            };
            let end = pending + copied;
            let consumed = match std::str::from_utf8(&self.bytes[..end]) {
                Ok(scalar) => {
                    append_text(out, scalar)?;
                    copied
                }
                Err(error) => {
                    let Some(invalid) = error.error_len() else {
                        self.len = end as u8;
                        return Ok(());
                    };
                    append_text(out, REPLACEMENT_UTF8)?;
                    // The old prefix was valid; resume at the first offending byte.
                    invalid - pending
                }
            };
            self.len = 0;
            bytes = &bytes[consumed..];
        }

        // A lone legal lead starts an incomplete scalar. Other non-ASCII
        // bytes cannot start one, so neither case needs a UTF-8 validation scan.
        match *bytes {
            [lead @ 0xc2..=0xf4] => {
                self.bytes[0] = lead;
                self.len = 1;
                return Ok(());
            }
            [0x80..=0xc1 | 0xf5..=0xff] => return append_text(out, REPLACEMENT_UTF8),
            _ => {}
        }

        while !bytes.is_empty() {
            let error = match std::str::from_utf8(bytes) {
                Ok(valid) => return append_text(out, valid),
                Err(error) => error,
            };
            let (valid, suffix) = bytes.split_at(error.valid_up_to());
            // SAFETY: from_utf8 validated every byte before valid_up_to().
            let valid = unsafe { std::str::from_utf8_unchecked(valid) };
            let Some(invalid) = error.error_len() else {
                append_text(out, valid)?;
                self.bytes[..suffix.len()].copy_from_slice(suffix);
                self.len = suffix.len() as u8;
                return Ok(());
            };
            out.try_reserve(valid.len() + REPLACEMENT_UTF8.len())?;
            out.push_str(valid);
            out.push_str(REPLACEMENT_UTF8);
            bytes = &suffix[invalid..];
        }
        Ok(())
    }
}

pub(crate) const fn is_hidden_control(id: u32) -> bool {
    // Added tool, FIM, repository, and thinking tags between these ranges are visible.
    matches!(id, 248_044..=248_057 | 248_070..=248_076)
}

const GPT2_BYTES: [Option<u8>; 324] = {
    let mut table = [None; 324];
    let mut next_extra = 256;
    let mut b = 0;
    while b < 256 {
        let ch = if matches!(b, 0x21..=0x7e | 0xa1..=0xac | 0xae..=0xff) {
            b
        } else {
            let ch = next_extra;
            next_extra += 1;
            ch
        };
        table[ch] = Some(b as u8);
        b += 1;
    }
    table
};

#[derive(Debug, PartialEq)]
enum Gpt2Spelling {
    Ascii,
    // Inverted bytes can be valid UTF-8, but are not guaranteed to be.
    Remapped,
}

fn append_gpt2_bytes(spelling: &str, out: &mut Vec<u8>) -> Option<Gpt2Spelling> {
    let bytes = spelling.as_bytes();
    let Some((&first, tail)) = bytes.split_first() else {
        return Some(Gpt2Spelling::Ascii);
    };
    if tail.is_empty() {
        out.push(GPT2_BYTES[usize::from(first)]?);
        return Some(Gpt2Spelling::Ascii);
    }
    if (b'!'..=b'~').contains(&first) && tail.iter().all(|&byte| (b'!'..=b'~').contains(&byte)) {
        // Printable ASCII maps to itself; the space byte has a different spelling.
        out.extend_from_slice(bytes);
        return Some(Gpt2Spelling::Ascii);
    }
    // A leading GPT-2 space is common in both the vocabulary and the merge
    // operands. Bulk copy the printable tail and mark the result as ASCII.
    if let Some(tail) = bytes.strip_prefix("Ġ".as_bytes())
        && tail.iter().all(|&byte| (b'!'..=b'~').contains(&byte))
    {
        out.push(b' ');
        out.extend_from_slice(tail);
        return Some(Gpt2Spelling::Ascii);
    }
    let mut remaining = bytes;
    while let Some((&lead, tail)) = remaining.split_first() {
        if lead.is_ascii() {
            out.push(GPT2_BYTES[usize::from(lead)]?);
            remaining = tail;
        } else {
            // `spelling` is valid UTF-8 and every symbol is at most U+0143.
            // Any non-ASCII member has a two-byte spelling beginning with C2–C5.
            if lead > 0xc5 {
                return None;
            }
            let (&second, rest) = tail.split_first()?;
            let scalar = (usize::from(lead & 0x1f) << 6) | usize::from(second & 0x3f);
            out.push(GPT2_BYTES.get(scalar).copied().flatten()?);
            remaining = rest;
        }
    }
    Some(Gpt2Spelling::Remapped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::SplitDelimiterBehavior;
    use tokenizers::models::bpe::{BPE, Vocab};
    use tokenizers::normalizers::unicode::NFC;
    use tokenizers::pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    };

    #[test]
    fn packed_rows_preserve_the_last_pair_at_every_byte_alignment() {
        let offsets = [0, 255, 256, 65_535, 65_536, 131_071, 131_072, 262_143];
        for count in 0..=offsets.len() {
            let packed = PackedOffsets::pack(&offsets[..count]).unwrap();
            for (i, pair) in offsets[..count].array_windows::<2>().enumerate() {
                assert_eq!(packed.pair(i as u32), Some(*pair));
            }
            assert_eq!(packed.pair(count.saturating_sub(1) as u32), None);
        }
    }

    #[test]
    fn duplicate_vocab_spelling_does_not_alias_ids() {
        for (pieces, offsets) in [
            (b"shortlongershort".as_slice(), [0, 5, 11, 16]),
            (b"\xffa\xff".as_slice(), [0, 1, 2, 3]),
        ] {
            let mut packed = PackedOffsets::with_capacity(offsets.len()).unwrap();
            for &[start, end] in offsets.array_windows::<2>() {
                packed.push_piece(start, std::str::from_utf8(&pieces[start..end]).is_ok());
            }
            packed.finish_pieces(pieces.len());
            assert!(matches!(
                index_vocabulary(pieces, &packed, offsets.len() - 1),
                Err(CheckpointFailure::InvalidMetadata(msg)) if msg == "duplicate ordinary tokenizer piece at ID 2"
            ));
        }
    }

    #[test]
    fn gpt2_alphabet_inverts_all_256_byte_symbols() {
        let mut seen = [false; 256];
        for ch in ByteLevel::alphabet() {
            let byte = GPT2_BYTES[ch as usize].unwrap() as usize;
            assert!(!seen[byte]);
            seen[byte] = true;
        }
        assert!(seen.into_iter().all(|seen| seen));
        for (ch, byte) in [
            ('!', b'!'),
            ('ÿ', 255),
            ('Ā', 0),
            ('Ċ', b'\n'),
            ('Ġ', b' '),
            ('ġ', 127),
            ('Ń', 173),
        ] {
            assert_eq!(GPT2_BYTES[ch as usize], Some(byte));
        }
    }

    #[test]
    fn gpt2_spelling_conversion_distinguishes_ascii_output_from_remapped_bytes() {
        let mut out = Vec::new();
        for (spelling, expected, kind) in [
            ("", b"".as_slice(), Gpt2Spelling::Ascii),
            ("~", b"~", Gpt2Spelling::Ascii),
            ("!ascii_~", b"!ascii_~", Gpt2Spelling::Ascii),
            ("Ġ", b" ", Gpt2Spelling::Ascii),
            ("Ġhello!", b" hello!", Gpt2Spelling::Ascii),
            ("ĠcafeÃ©Ċ", b" cafe\xc3\xa9\n", Gpt2Spelling::Remapped),
            ("Ã", b"\xc3", Gpt2Spelling::Remapped),
        ] {
            out.clear();
            assert_eq!(append_gpt2_bytes(spelling, &mut out), Some(kind));
            assert_eq!(out, expected);
        }
        for spelling in [
            " ",
            "\u{7f}",
            "\0",
            "two words",
            "a\t",
            "Ġx ",
            "foo😀",
            "a\u{144}",
        ] {
            out.clear();
            assert!(append_gpt2_bytes(spelling, &mut out).is_none());
        }
    }

    #[test]
    fn raw_byte_merges_match_hugging_face() {
        // Most byte values differ from IDs, as they do in the publisher vocabulary.
        let mut vocab: Vocab = ByteLevel::alphabet()
            .into_iter()
            .map(|ch| {
                let byte = GPT2_BYTES[ch as usize].unwrap();
                (ch.to_string(), u32::from(byte.wrapping_mul(197)))
            })
            .collect();
        let pairs = [
            ("Ã", "©"),
            ("w", "'"),
            ("'", "S"),
            ("1", "2"),
            ("Ġ", "A"),
            ("a", "a"),
            ("a", "b"),
            ("b", "a"),
            ("aa", "b"),
            ("b", "aa"),
            ("ab", "ab"),
            ("a", "ba"),
            ("ab", "a"),
            ("aa", "aa"),
            ("aaaa", "a"),
            ("aaaa", "aaaa"),
            ("aa", "a"),
            ("aaaaaaaa", "aa"),
            // Introduce a higher-priority edge during a wave of x-x merges.
            ("xx", "x"),
            ("x", "x"),
            // A second new prefix edge can also jump ahead of the wave.
            ("yy", "yy"),
            ("y", "y"),
        ];
        for (rank, (left, right)) in pairs.into_iter().enumerate() {
            let id = vocab.len() as u32;
            vocab.entry(format!("{left}{right}")).or_insert(id);
            if rank == 0 {
                // Ordinary vocabulary IDs need not be consecutive merge results.
                vocab.insert("zz".into(), vocab.len() as u32);
            }
        }
        let mut spellings = vec![""; vocab.len()];
        for (piece, &id) in &vocab {
            spellings[id as usize] = piece;
        }
        let mut pieces = Vec::new();
        let mut offsets = PackedOffsets::with_capacity(spellings.len() + 1).unwrap();
        for piece in spellings {
            let start = pieces.len();
            append_gpt2_bytes(piece, &mut pieces).unwrap();
            offsets.push_piece(start, std::str::from_utf8(&pieces[start..]).is_ok());
        }
        offsets.finish_pieces(pieces.len());
        let merges = pairs.map(|(left, right)| format!("{left} {right}"));
        let (byte_ids, lookup) = index_vocabulary(&pieces, &offsets, vocab.len()).unwrap();
        let merge_spellings = merges.iter().map(|pair| Ok(pair.as_str()));
        let ordinary = ParsedMerges::parse(byte_ids, lookup, merge_spellings)
            .unwrap()
            .build()
            .unwrap();
        let mut reference = tokenizers::Tokenizer::new(
            BPE::builder()
                .cache_capacity(0)
                .vocab_and_merges(
                    vocab,
                    pairs.map(|(l, r)| (l.to_owned(), r.to_owned())).into(),
                )
                .build()
                .unwrap(),
        );
        reference.with_normalizer(Some(NFC)).unwrap();
        let split = Split::new(
            SplitPattern::Regex(r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+".to_owned()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .unwrap();
        reference.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, true, false).into(),
        ])));
        let mut ids = Vec::new();
        let mut scratch = Scratch::default();
        let mut check = |input: &str| {
            ids.clear();
            ordinary.encode_into(input, &mut ids, &mut scratch).unwrap();
            let expected = reference.encode_fast(input, false).unwrap();
            assert_eq!(ids, expected.get_ids(), "{input:?}");
        };
        for input in [
            "",
            "café 中文 😀 가",
            "q\u{301} e\u{301}",
            "ÅΩ",
            "e\u{301} é 😀 文",
            "e\u{315}\u{300} 가",
            "हि  \u{93F}ह!़ह",
            "w'S ab 12 A",
            "\r\n  A\t\n ...\r\n ",
            "def abc(a):\n    return 'a'\n",
            "  's\t\u{202f}   'S \u{a0}é\u{2009}Ⅳ \u{85}\r\n\t文",
            "<|im_start|>literal <tool_call>\u{0000}",
        ] {
            check(input);
        }
        for byte in 0..=0x7f {
            check(std::str::from_utf8(&[byte]).unwrap());
        }
        for offset in 120..132 {
            // These marks cannot compose, but their descending classes require reordering.
            check(&format!("{}\u{315}\u{316}", "a".repeat(offset)));
            // The first non-ASCII window may start with a mark that composes
            // with the last ASCII starter in the previous window.
            check(&format!(
                "{}e\u{301}{}",
                "a".repeat(offset),
                "z".repeat(128)
            ));
        }
        // The starter just before a block boundary can compose with the mark
        // at the start of the first non-ASCII block.
        for offset in ASCII_SCAN_BLOCK - 1..=ASCII_SCAN_BLOCK + 1 {
            let prefix = "x".repeat(offset - 1);
            check(&format!("{prefix}e\u{301} café"));
            check(&format!("{prefix}e😀 café"));
            let ascii = "abba 's \r\n\t";
            let mut spaced = ascii.repeat(ASCII_SCAN_BLOCK.div_ceil(ascii.len()));
            spaced.truncate(offset - 1);
            check(&format!("{spaced}e\u{301} ab {spaced}"));
        }
        // Retain both NFC composition and the space-prefixed A merge at
        // boundaries where most of the input can bypass normalization.
        let phrase = " A  'S\r\n\tabba A";
        let edge = phrase.repeat(2 * ASCII_SCAN_BLOCK / phrase.len() + 1);
        for pad in 0..=phrase.len() {
            let left = &edge[pad..];
            let right = &edge[..edge.len() - pad];
            check(&format!("{left}e\u{301} A{right}"));
            check(&format!("{left}q\u{315}\u{316} A{right}"));
        }
        // Without a nearby safe cut, the long word must stay one pre-token.
        let word = "ab".repeat(ASCII_SCAN_BLOCK);
        check(&format!("e\u{301}{word}"));

        // ASCII on either side must not prevent composition with its final
        // starter, leading-mark reordering, or Hangul composition in the middle.
        let ascii = "word ".repeat(129);
        for middle in [
            "e\u{301}",
            "\u{315}\u{316}",
            "\u{1100}\u{1161}\u{11a8}",
            "😀Å",
        ] {
            check(&format!("{ascii}{middle}"));
            check(&format!("{middle}{ascii}"));
            check(&format!("{ascii}e{middle}{ascii}"));
        }
        // Sub-block ASCII edges use the same boundaries as the Unicode
        // splitter, including an ASCII word that starts inside a mixed span.
        check(&format!("{ascii}中文word 'S  A{ascii}"));
        check(&format!("{ascii}cafe\u{301}word\r\n A{ascii}"));
        // Put a four-byte scalar across the first chunk boundary and leave
        // multiple ASCII chunks between it and the decomposed suffix.
        check(&format!("{}😀{ascii}e\u{301}{ascii}", "x".repeat(127)));
        // Preserve composition of an ASCII starter at the final byte of
        // an interior block, as well as canonical ordering on either side.
        for offset in 382..=385 {
            let mut mixed = String::from("Å");
            mixed.push_str(&"z".repeat(offset - mixed.len() - 1));
            mixed.push_str("e\u{301}\u{315}\u{316}");
            mixed.push_str(&ascii);
            mixed.push_str("क़");
            check(&mixed);
        }
        // Short runs between multibyte scalars can begin or end mid-block.
        // Preserve both composition and expansion after their last starter.
        for pad in 0..8 {
            check(&format!(
                "Å{}ab!e\u{301}\u{315}\u{316}xyz q\u{315}\u{316}😀hi\u{344}",
                "z".repeat(pad)
            ));
        }
        // Two long ASCII interiors around NFC composition and Unicode
        // whitespace. Keep real pre-token boundaries at every block alignment.
        let motif = " A 'S\r\n\tabba A 42!\x0b";
        let interior = motif.repeat(3 * ASCII_SCAN_BLOCK / motif.len() + 2);
        for trim in 0..motif.len() {
            let left = &interior[trim..];
            let right = &interior[..interior.len() - trim];
            check(&format!(
                "e\u{301}{left}q\u{315}\u{316}\u{a0}{right}e\u{301}文"
            ));
            check(&format!("é{left}가{right}文"));
        }
        // A long ASCII run without a safe word cut still belongs to the
        // Unicode pre-token it touches.
        check(&format!("é{}e\u{301}文", "ab".repeat(2 * ASCII_SCAN_BLOCK)));
        for len in 29..=143 {
            for byte in ["a", "x", "y", "z"] {
                check(&byte.repeat(len));
            }
        }
        for len in [255, 256, 257, 8_191, 8_192, 8_193] {
            check(&"a".repeat(len));
        }
        // Overlapping pairs, including multiple decompositions of the same merged ID.
        let mut bytes = [b'a'; 10];
        for len in 1..=bytes.len() {
            for pattern in 0..(1 << len) {
                for (bit, byte) in bytes[..len].iter_mut().enumerate() {
                    *byte = b'a' + ((pattern >> bit) & 1) as u8;
                }
                check(std::str::from_utf8(&bytes[..len]).unwrap());
            }
        }
        for left in ["", " ", "\t", "\r\n", "AA", "a", "文", "'S", "\0"] {
            for right in ["", " ", "   ", "\n", " A", "aA", "42", "思", "😀"] {
                check(&format!("{left}{right}"));
            }
        }
    }

    #[test]
    fn published_special_ranges_do_not_hide_visible_added_tags_or_fillers() {
        let text = byte_text();
        let skipped: Vec<_> = (0..VOCAB_SIZE as u32)
            .filter(|&id| text.is_hidden_control(id).unwrap())
            .collect();
        assert_eq!(
            skipped,
            [
                248_044, 248_045, 248_046, 248_047, 248_048, 248_049, 248_050, 248_051, 248_052,
                248_053, 248_054, 248_055, 248_056, 248_057, 248_070, 248_071, 248_072, 248_073,
                248_074, 248_075, 248_076,
            ]
        );
        for id in [VOCAB_SIZE as u32, u32::MAX] {
            assert!(matches!(
                text.is_hidden_control(id),
                Err(Error::InvalidToken(actual)) if actual == id
            ));
        }
    }

    fn byte_text() -> Tokenizer {
        byte_text_with_last_piece("[PAD248319]")
    }

    fn byte_text_with_last_piece(last: &str) -> Tokenizer {
        // Include a synthetic added token that overlaps a shorter one and is not NFC.
        let patterns = ["<|endoftext|>", "<|im_start|>", "<|im_start|>e\u{301}"];
        let mut pieces: Vec<u8> = (0..=255).collect();
        let mut offsets: Vec<u32> = (0..=256).collect();
        for piece in [
            b"A\xe2\x82".as_slice(),
            b"\xacB\xf0\x9f",
            b"\x9f!?\xf0",
            "中文".as_bytes(),
            b"::",
        ] {
            pieces.extend_from_slice(piece);
            offsets.push(pieces.len() as u32);
        }
        // Repeat offsets for unused model rows; tool tags and fillers use their real IDs.
        // Put the added tokens beyond the first 64 KiB of the blob.
        offsets.resize(ORDINARY_VOCAB_SIZE, pieces.len() as u32);
        pieces.resize(65_536, b'z');
        for (id, literal) in (ORDINARY_VOCAB_SIZE..).zip(patterns).chain([
            (crate::TOOL_CALL_START_ID as usize, "<tool_call>"),
            (crate::TOOL_CALL_END_ID as usize, "</tool_call>"),
            (248_319, last),
        ]) {
            offsets.resize(id + 1, pieces.len() as u32);
            pieces.extend_from_slice(literal.as_bytes());
            offsets.push(pieces.len() as u32);
        }
        let added = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(patterns)
            .unwrap();
        let mut packed = PackedOffsets::with_capacity(offsets.len()).unwrap();
        for &[start, end] in offsets.array_windows::<2>() {
            let piece = &pieces[start as usize..end as usize];
            packed.push_piece(start as usize, std::str::from_utf8(piece).is_ok());
        }
        packed.finish_pieces(*offsets.last().unwrap() as usize);
        Tokenizer(Arc::new(Text {
            ordinary: OrdinaryBpe::from_fixture(
                std::array::from_fn(|i| i as u32),
                |bytes| (bytes == b"::").then_some(260),
                [Ok(": :")].into_iter(),
            )
            .unwrap(),
            added,
            pieces,
            offsets: packed,
            template: String::new(),
        }))
    }

    #[test]
    fn ordinary_and_rendered_encode() {
        let text = byte_text();
        let prompt = "a<|im_start|>b[PAD248319]";
        let ordinary: Vec<u32> = prompt.bytes().map(u32::from).collect();
        let rendered: Vec<u32> = [u32::from(b'a'), 248_045]
            .into_iter()
            .chain(b"b[PAD248319]".iter().copied().map(u32::from))
            .collect();
        assert_eq!(text.encode(prompt, EncodeMode::Ordinary).unwrap(), ordinary);
        assert_eq!(text.encode(prompt, EncodeMode::Rendered).unwrap(), rendered);

        let prompt = "<|im_start|>e\u{301}<|im_start|>😀";
        assert_eq!(
            text.encode(prompt, EncodeMode::Rendered).unwrap(),
            [248_046, 248_045, 0xf0, 0x9f, 0x98, 0x80]
        );
        assert_eq!(
            text.encode(prompt, EncodeMode::Ordinary).unwrap(),
            "<|im_start|>é<|im_start|>😀"
                .bytes()
                .map(u32::from)
                .collect::<Vec<_>>()
        );
        assert!(text.encode("", EncodeMode::Rendered).unwrap().is_empty());
    }

    #[test]
    fn decode_reassembles_utf8_after_filtering_ids() {
        let text = byte_text();
        assert_eq!(
            text.decode(&[0xf0, 0x9f, 0x98, 0x80], DecodeMode::All)
                .unwrap(),
            "😀"
        );
        assert_eq!(
            text.decode(&[0xf0, 0x9f, 248_045, 0x98, 0x80], DecodeMode::SkipSpecial)
                .unwrap(),
            "😀"
        );
        assert_eq!(text.decode(&[0xf0, 0x9f], DecodeMode::All).unwrap(), "�");
        assert_eq!(
            text.decode(&[0xf0, 0x9f, u32::from(b'!'), 0x80], DecodeMode::All)
                .unwrap(),
            "�!�"
        );
        assert!(
            text.decode(&[248_045, 248_046], DecodeMode::SkipSpecial)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            text.decode(
                &[248_045, crate::TOOL_CALL_START_ID, crate::TOOL_CALL_END_ID],
                DecodeMode::SkipSpecial,
            )
            .unwrap(),
            "<tool_call></tool_call>"
        );
        assert_eq!(
            text.decode(
                &[260, 248_045, 256, 257, 0x98, 261, 0x80, 259],
                DecodeMode::SkipSpecial,
            )
            .unwrap(),
            "::A€B😀中文"
        );
        assert_eq!(
            text.decode(
                &[259, 248_045, crate::TOOL_CALL_START_ID],
                DecodeMode::SkipSpecial
            )
            .unwrap(),
            "中文<tool_call>"
        );
        assert_eq!(
            text.decode(&[248_045, 248_319], DecodeMode::All).unwrap(),
            "<|im_start|>[PAD248319]"
        );
        assert!(matches!(
            text.decode(&[248_045, 248_320], DecodeMode::SkipSpecial),
            Err(Error::InvalidToken(248_320))
        ));
    }

    #[test]
    fn token_piece_borrows_text_only_for_complete_utf8() {
        let tokenizer = byte_text();
        let left = tokenizer.token_piece(256).unwrap();
        let right = tokenizer.token_piece(257).unwrap();
        assert_eq!(left.as_bytes(), b"A\xe2\x82");
        assert_eq!(right.as_bytes(), b"\xacB\xf0\x9f");
        assert_eq!(left.as_str(), None);
        assert_eq!(right.as_str(), None);
        for (id, spelling) in [
            (259, "中文"),
            (248_045, "<|im_start|>"),
            (248_319, "[PAD248319]"),
        ] {
            let piece = tokenizer.token_piece(id).unwrap();
            assert_eq!(piece.as_bytes(), spelling.as_bytes());
            assert_eq!(piece.as_str(), Some(spelling));
        }
        for id in [VOCAB_SIZE as u32, u32::MAX] {
            assert!(matches!(
                tokenizer.token_piece(id),
                Err(Error::InvalidToken(actual)) if actual == id
            ));
        }
    }

    #[test]
    fn complete_single_piece_decode_matches_lossy_utf8_and_reuses_output() {
        let text = byte_text();
        let mut out = String::with_capacity(32);
        let buffer = out.as_ptr();
        // The byte alphabet includes both legal leads and immediate errors.
        // The three longer pieces include valid text between invalid spans.
        for id in 0..=258 {
            let bytes = text.token_piece(id).unwrap().as_bytes();
            let expected = String::from_utf8_lossy(bytes);
            assert_eq!(text.decode(&[id], DecodeMode::All).unwrap(), expected);
            text.decode_into(&[id], DecodeMode::All, &mut out).unwrap();
            assert_eq!(out, expected, "piece {id}");
            assert_eq!(out.as_ptr(), buffer);
        }
    }

    #[test]
    fn decode_into_replaces_text_only_after_validating_the_ids() {
        let text = byte_text();
        let mut out = String::from("keep this € on error");
        let buffer = out.as_ptr();
        for (first, mode, invalid) in [
            (u32::from(b'X'), DecodeMode::All, VOCAB_SIZE as u32),
            (0xff, DecodeMode::All, VOCAB_SIZE as u32),
            (248_045, DecodeMode::SkipSpecial, u32::MAX),
        ] {
            assert!(matches!(
                text.decode_into(&[first, invalid], mode, &mut out),
                Err(Error::InvalidToken(id)) if id == invalid
            ));
            assert_eq!(out, "keep this € on error");
            assert_eq!(out.as_ptr(), buffer);
        }
        text.decode_into(
            &[0xe2, 248_045, 0x82, 0xac],
            DecodeMode::SkipSpecial,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, "€");
        text.decode_into(&[b'X' as u32, 0xf0, 0x9f], DecodeMode::All, &mut out)
            .unwrap();
        assert_eq!(out, "X�");
        text.decode_into(&[248_045], DecodeMode::SkipSpecial, &mut out)
            .unwrap();
        assert!(out.is_empty());
    }

    #[test]
    fn ascii_edges_stop_at_each_byte_across_words_and_blocks() {
        const BLOCK: usize = ASCII_EDGE_BLOCK;
        let mut data = [b'a'; 2 * BLOCK + 16];
        for offset in 0..8 {
            for len in [0, 1, 7, 8, 9, BLOCK - 1, BLOCK, BLOCK + 1, 2 * BLOCK + 8] {
                let bytes = &mut data[offset..offset + len];
                assert_eq!(ascii_prefix_len(bytes), len);
                assert_eq!(ascii_suffix_len(bytes), len);
                for i in 0..len {
                    bytes[i] = 0x80 | (i % 128) as u8;
                    assert_eq!(ascii_prefix_len(bytes), i, "prefix of {len} at {offset}");
                    assert_eq!(
                        ascii_suffix_len(bytes),
                        len - 1 - i,
                        "suffix of {len} at {offset}"
                    );
                    bytes[i] = b'a';
                }
            }
        }
    }

    #[test]
    fn bulk_decode_repairs_invalid_utf8_around_valid_text() {
        let text = byte_text();
        let mut output = String::new();
        for bytes in [
            b"a\xf0\x9f\x98b".as_slice(), // An invalid chunk that does not expand.
            b"head\xff\xf0\x9f\x98 valid \xc3\xa9\xe2\x82tail\x80",
            b"\xff\xff\xff", // Expansion larger than the original byte count.
            b"\xed\xa0\x80\xf4\x90\x80\x80\xe2\x82",
            b"\xff a \xe2\x82 \xc3\xa9 untouched after the final error",
        ] {
            let ids: Vec<_> = bytes.iter().copied().map(u32::from).collect();
            text.decode_into(&ids, DecodeMode::All, &mut output)
                .unwrap();
            assert_eq!(output, String::from_utf8_lossy(bytes));
        }
    }

    #[test]
    fn bulk_decode_reuses_capacity_when_expansion_overlaps_the_suffix() {
        let text = byte_text();
        let mut output = String::with_capacity(128);
        let buffer = output.as_ptr();
        for bytes in [
            // Expansion shorter than, equal to, and longer than the suffix,
            // followed by an incomplete final character with no suffix.
            b"\xf0\x9f\x98a\xc3\xa9\xfftail".as_slice(),
            b"\xff\xc3\xa9",
            b"\xffa",
            b"tail\xe2\x82",
        ] {
            let ids: Vec<_> = bytes.iter().copied().map(u32::from).collect();
            text.decode_into(&ids, DecodeMode::All, &mut output)
                .unwrap();
            assert_eq!(output, String::from_utf8_lossy(bytes));
            assert_eq!(output.as_ptr(), buffer);
        }
    }

    #[test]
    fn bulk_decode_preserves_long_ascii_prefixes_and_split_scalars() {
        let text = byte_text();
        let mut output = String::new();
        for offset in [
            ASCII_SCAN_BLOCK - 1,
            ASCII_SCAN_BLOCK,
            ASCII_SCAN_BLOCK + 1,
            2 * ASCII_SCAN_BLOCK + 3,
        ] {
            let mut bytes = vec![b'a'; offset];
            for suffix in [
                b"\xf0\x9f\x98\x80".as_slice(),
                b"\xf0\x9f",
                b"\xc3\xa9\xff between \xe2\x82",
            ] {
                bytes.truncate(offset);
                bytes.extend_from_slice(suffix);
                let ids: Vec<_> = bytes.iter().copied().map(u32::from).collect();
                text.decode_into(&ids, DecodeMode::All, &mut output)
                    .unwrap();
                assert_eq!(output, String::from_utf8_lossy(&bytes), "offset {offset}");
            }
        }
    }

    #[test]
    fn bulk_decode_joins_and_repairs_fragments_after_valid_unicode_prefix() {
        let text = byte_text();
        let mut ids = vec![259; 400];
        ids.extend([248_045, 0xe2, 248_045, 0x82, 0xac, 0xf0, 0x9f]);
        let prefix = "中文".repeat(400);
        let mut out = String::new();
        text.decode_into(&ids, DecodeMode::SkipSpecial, &mut out)
            .unwrap();
        assert_eq!(out, format!("{prefix}€�"));
        text.decode_into(&ids, DecodeMode::All, &mut out).unwrap();
        assert_eq!(out, format!("{prefix}<|im_start|>�<|im_start|>���"));
    }

    #[test]
    fn bulk_decode_short_pieces_at_both_buffer_boundaries() {
        let tokenizer = byte_text_with_last_piece("é");
        let ids = [
            VOCAB_SIZE as u32 - 1,
            u32::from(b'a'),
            0xf0,
            248_045,
            0x9f,
            0x98,
            0x80,
            259,
            u32::from(b'!'),
            u32::from(b'?'),
        ];
        assert_eq!(
            tokenizer.decode(&ids, DecodeMode::SkipSpecial).unwrap(),
            "éa😀中文!?"
        );
    }

    #[test]
    fn bulk_decode_preserves_long_unicode_suffixes_after_split_and_invalid_scalars() {
        let text = byte_text();
        let unicode = 259;
        // The first emoji starts the checked suffix. The second straddles
        // its scalar-probe boundary after 59 valid ASCII bytes.
        let mut ids = vec![0xf0, 0x9f, 0x98, 0x80];
        ids.extend(std::iter::repeat_n(u32::from(b'a'), 59));
        ids.extend([0xf0, 0x9f, 0x98, 0x80]);
        for middle in [&[][..], &[0xff][..], &[0xff, 0xe2, 0x82, unicode, 0x80][..]] {
            let mut ids = ids.clone();
            ids.extend(middle);
            ids.extend(std::iter::repeat_n(unicode, 700));
            let raw: Vec<u8> = ids
                .iter()
                .flat_map(|&id| text.token_piece(id).unwrap().as_bytes().iter().copied())
                .collect();
            let expected = String::from_utf8_lossy(&raw);
            let mut reused = String::with_capacity(expected.len());
            let buffer = reused.as_ptr();
            text.decode_into(&ids, DecodeMode::All, &mut reused)
                .unwrap();
            assert_eq!(reused, expected);
            assert_eq!(reused.as_ptr(), buffer);
            assert_eq!(text.decode(&ids, DecodeMode::All).unwrap(), expected);
        }
    }

    #[test]
    fn bulk_decode_repairs_sparse_errors_before_and_after_a_dense_cluster() {
        let text = byte_text();
        let valid = "🙂é中文".repeat(300);
        let mut bytes = b"head\xff".to_vec();
        for invalid in [
            b"\xe2\x82".as_slice(),
            b"\xf0\x9f\x98",
            b"\xf5\xc2X\x80",
            b"\xe2\x82",
        ] {
            bytes.extend_from_slice(valid.as_bytes());
            bytes.extend_from_slice(invalid);
        }
        let tail_start = bytes.len();
        let mut reused = String::with_capacity(tail_start + ASCII_SCAN_BLOCK + 32);
        let buffer = reused.as_ptr();
        for tail in [
            0,
            7,
            8,
            ASCII_EDGE_BLOCK - 1,
            ASCII_EDGE_BLOCK,
            ASCII_SCAN_BLOCK + 1,
        ] {
            bytes.truncate(tail_start);
            bytes.extend(std::iter::repeat_n(b'z', tail));
            let ids: Vec<_> = bytes.iter().copied().map(u32::from).collect();
            let expected = String::from_utf8_lossy(&bytes);
            assert_eq!(text.decode(&ids, DecodeMode::All).unwrap(), expected);
            text.decode_into(&ids, DecodeMode::All, &mut reused)
                .unwrap();
            assert_eq!(reused, expected);
            assert_eq!(reused.as_ptr(), buffer);
        }
    }

    #[test]
    fn bulk_decode_preserves_ascii_after_a_malformed_final_scalar() {
        let text = byte_text();
        let mut output = String::new();

        let mut bytes = b"\xff".to_vec();
        bytes.extend(std::iter::repeat_n(b'a', ASCII_SCAN_BLOCK + 1));
        bytes.extend_from_slice(b"\xf0\x9f\x98");
        bytes.extend(std::iter::repeat_n(b'b', 2 * ASCII_SCAN_BLOCK));
        bytes.extend_from_slice(b"\xe2\x82");
        for tail in [
            0,
            ASCII_SCAN_BLOCK - 1,
            ASCII_SCAN_BLOCK,
            2 * ASCII_SCAN_BLOCK + 1,
        ] {
            let start = bytes.len();
            bytes.extend(std::iter::repeat_n(b'c', tail));
            let ids: Vec<_> = bytes.iter().copied().map(u32::from).collect();
            text.decode_into(&ids, DecodeMode::All, &mut output)
                .unwrap();
            assert_eq!(output, String::from_utf8_lossy(&bytes));
            bytes.truncate(start);
        }
    }

    #[test]
    fn incremental_decode_matches_complete_decode_at_every_partition() {
        let text = byte_text();
        let ids = [
            256, 257, 248_045, 0x98, 0x80, 0xe0, 0x80, 0xe2, 0x82, 259, 0xc3, 0xa9,
        ];
        for (mode, marker) in [
            (DecodeMode::All, b"<|im_start|>".as_slice()),
            (DecodeMode::SkipSpecial, b""),
        ] {
            let raw = [
                b"A\xe2\x82\xacB\xf0\x9f".as_slice(),
                marker,
                b"\x98\x80\xe0\x80\xe2\x82",
                "中文é".as_bytes(),
            ]
            .concat();
            let expected = String::from_utf8_lossy(&raw);
            assert_eq!(text.decode(&ids, mode).unwrap(), expected);
            for split_mask in 0..(1 << (ids.len() - 1)) {
                let mut decoder = text.decoder(mode);
                let mut output = String::new();
                let mut start = 0;
                for end in 1..ids.len() {
                    if split_mask & (1 << (end - 1)) != 0 {
                        decoder.push(&ids[start..end], &mut output).unwrap();
                        start = end;
                    }
                }
                decoder.push(&ids[start..], &mut output).unwrap();
                decoder.finish(&mut output).unwrap();
                assert_eq!(output, expected, "mode {mode:?}, splits {split_mask:b}");
            }
        }
    }

    #[test]
    fn streaming_tool_marker_follows_pending_utf8_replacement() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::SkipSpecial);
        let mut output = String::new();
        decoder.push(&[0xe2], &mut output).unwrap();
        assert!(output.is_empty());
        assert!(!text.is_hidden_control(0xe2).unwrap());
        decoder.push(&[248_045], &mut output).unwrap();
        assert!(output.is_empty());
        assert!(text.is_hidden_control(248_045).unwrap());
        decoder
            .push(&[crate::TOOL_CALL_START_ID], &mut output)
            .unwrap();
        assert_eq!(output, "�<tool_call>");
    }

    #[test]
    fn incremental_decode_handles_every_lone_byte_and_incomplete_lead() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::All);
        let mut output = String::new();
        for lead in 0..=u8::MAX {
            output.clear();
            decoder.push(&[u32::from(lead)], &mut output).unwrap();
            let raw = [lead];
            let incomplete = matches!(
                std::str::from_utf8(&raw),
                Err(error) if error.error_len().is_none()
            );
            let expected = String::from_utf8_lossy(&raw);
            assert_eq!(
                output,
                if incomplete { "" } else { &expected },
                "{lead:02x}"
            );
            decoder.finish(&mut output).unwrap();
            assert_eq!(output, expected, "{lead:02x}");
        }
    }

    #[test]
    fn incremental_decode_distinguishes_invalid_bytes_from_incomplete_characters() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::All);
        let mut output = String::new();
        for prefix in [b"\xc2".as_slice(), b"\xe0", b"\xe0\xa0", b"\xf4\x8f\xbf"] {
            for next in 0..=u8::MAX {
                let suffix = [next, b'A', 0xe2, 0x82];
                let bytes: Vec<_> = prefix.iter().chain(&suffix).copied().collect();
                let ids: Vec<_> = bytes.iter().copied().map(u32::from).collect();
                output.clear();
                decoder.push(&ids[..prefix.len()], &mut output).unwrap();
                assert!(output.is_empty());
                decoder.push(&ids[prefix.len()..], &mut output).unwrap();
                assert_eq!(output, String::from_utf8_lossy(&bytes[..bytes.len() - 2]));
                decoder.finish(&mut output).unwrap();
                assert_eq!(output, String::from_utf8_lossy(&bytes));
            }
        }
    }

    #[test]
    fn incremental_decode_reprocesses_bytes_after_an_invalid_split_scalar() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::All);
        let mut output = String::new();
        decoder.push(&[0xf0], &mut output).unwrap();
        decoder.push(&[258], &mut output).unwrap();
        assert_eq!(output, "�!?");
        decoder.push(&[0x9f, 0x98, 0x80], &mut output).unwrap();
        decoder.finish(&mut output).unwrap();
        assert_eq!(output, "�!?😀");
    }

    #[test]
    fn incremental_decode_preserves_tail_and_output_on_invalid_id() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::SkipSpecial);
        let mut output = String::from("prefix ");
        decoder.push(&[0xe2, 0x82], &mut output).unwrap();
        assert_eq!(output, "prefix ");
        // Test rollback after both completing and rejecting the pending scalar.
        for next in [0xac, 259] {
            for invalid in [VOCAB_SIZE as u32, u32::MAX] {
                assert!(matches!(
                    decoder.push(&[next, 248_045, b'X' as u32, 0xf0, invalid], &mut output),
                    Err(Error::InvalidToken(id)) if id == invalid
                ));
                assert_eq!(output, "prefix ");
            }
        }
        decoder.push(&[0xac, 0xf0, 0x9f], &mut output).unwrap();
        assert_eq!(output, "prefix €");
        decoder.finish(&mut output).unwrap();
        assert_eq!(output, "prefix €�");
    }

    #[test]
    fn failed_streaming_push_does_not_leave_a_new_incomplete_scalar() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::SkipSpecial);
        let mut output = String::from("€");
        assert!(matches!(
            decoder.push(&[248_045, 256, u32::MAX], &mut output),
            Err(Error::InvalidToken(u32::MAX))
        ));
        assert_eq!(output, "€");
        decoder.push(&[0xac], &mut output).unwrap();
        decoder.finish(&mut output).unwrap();
        assert_eq!(output, "€�");
    }

    #[test]
    fn finish_reuses_the_decoder_without_carrying_an_incomplete_character() {
        let text = byte_text();
        let mut decoder = text.decoder(DecodeMode::All);
        let mut first = String::new();
        decoder.push(&[0xe2, 0x82], &mut first).unwrap();
        decoder.finish(&mut first).unwrap();
        assert_eq!(first, "�");

        let mut second = String::new();
        decoder.push(&[0xac, b'X' as u32], &mut second).unwrap();
        decoder.finish(&mut second).unwrap();
        assert_eq!(second, "�X");
    }

    #[test]
    fn assistant_preview_preserves_utf8_boundaries() {
        use crate::Stop;
        use crate::chat::{AssistantPreview, AssistantStream, Thinking};

        let text = byte_text();
        for (separator, before_suffix, expected) in [
            (&[][..], "x", "xéy�"),
            (&[248_068, 248_069][..], "x�", "x��y�"),
        ] {
            let mut stream = AssistantStream::new(Thinking::Disabled);
            let mut decoder = text.decoder(DecodeMode::SkipSpecial);
            let mut output = String::new();
            for (index, mut batch) in [
                &[u32::from(b'x'), 0xc3][..],
                separator,
                &[248_045, 0xa9, u32::from(b'y'), 0xc3, 248_046],
            ]
            .into_iter()
            .enumerate()
            {
                while let Some(event) = stream.advance(&mut batch).unwrap() {
                    match event {
                        AssistantPreview::Text(ids) => decoder.push(ids, &mut output).unwrap(),
                        AssistantPreview::Boundary => decoder.finish(&mut output).unwrap(),
                        AssistantPreview::Reasoning(_) | AssistantPreview::ToolMarkup(_) => {
                            panic!("unexpected payload from an empty reasoning block")
                        }
                    }
                }
                if index == 1 {
                    assert_eq!(output, before_suffix);
                }
            }
            decoder.finish(&mut output).unwrap();
            stream.finish(Stop::EndOfSequence).unwrap();
            assert_eq!(output, expected);
        }
    }

    #[test]
    fn encoder_keeps_segments_independent_when_reused() {
        let text = byte_text();
        let mut encoder = text.encoder();
        let mut ids = vec![1];
        for (segment, mode) in [
            ("<|im_start|>", EncodeMode::Rendered),
            ("<|im_start|>", EncodeMode::Ordinary),
            ("", EncodeMode::Rendered),
            ("e", EncodeMode::Ordinary),
            ("\u{301}", EncodeMode::Ordinary),
        ] {
            encoder.encode_into(segment, mode, &mut ids).unwrap();
        }
        assert_eq!(&ids[..2], &[1, 248_045]);
        assert_eq!(
            text.decode(&ids[2..], DecodeMode::All).unwrap(),
            "<|im_start|>e\u{301}"
        );

        ids.clear();
        encoder
            .encode_into("e\u{301}", EncodeMode::Ordinary, &mut ids)
            .unwrap();
        assert_eq!(text.decode(&ids, DecodeMode::All).unwrap(), "é");
    }

    #[test]
    fn encode_applies_neither_bpe_nor_added_matching_across_segments() {
        let text = byte_text();
        let mut encoder = text.encoder();
        let mut ids = Vec::new();
        let marker = "<|im_start|>";
        assert_eq!(text.encode("::", EncodeMode::Ordinary).unwrap(), [260]);
        assert_eq!(
            text.encode(marker, EncodeMode::Rendered).unwrap(),
            [248_045]
        );
        for first_mode in [EncodeMode::Ordinary, EncodeMode::Rendered] {
            ids.clear();
            encoder.encode_into(":", first_mode, &mut ids).unwrap();
            encoder
                .encode_into(":", EncodeMode::Rendered, &mut ids)
                .unwrap();
            assert_eq!(ids, [u32::from(b':'); 2]);

            ids.clear();
            encoder.encode_into("<|im_", first_mode, &mut ids).unwrap();
            encoder
                .encode_into("start|>", EncodeMode::Rendered, &mut ids)
                .unwrap();
            assert!(ids.iter().copied().eq(marker.bytes().map(u32::from)));
        }
    }

    #[test]
    fn encoder_preserves_nfc_expansion_between_ascii_edges_after_releasing_scratch() {
        let text = byte_text();
        let mut encoder = text.encoder();
        let head = "prefix ".repeat(35);
        let tail = " suffix".repeat(128);
        let input = format!("{head}e\u{301}😀\u{344}{tail}");
        let expected = format!("{head}é😀\u{308}\u{301}{tail}");
        assert!(expected.len() > input.len());

        let mut ids = Vec::new();
        for _ in 0..2 {
            encoder
                .encode_into(&input, EncodeMode::Ordinary, &mut ids)
                .unwrap();
            assert_eq!(text.decode(&ids, DecodeMode::All).unwrap(), expected);
            encoder.release_scratch();
            ids.clear();
        }
    }

    #[test]
    fn encoder_checks_combining_marks_after_ascii_windows() {
        let tokenizer = byte_text();
        let mut encoder = tokenizer.encoder();
        let mut ids = Vec::new();
        // Vary alignment so the decomposed accent falls before, across, and
        // after NFC scan boundaries in a mixed Unicode/ASCII input.
        for len in 250..=255 {
            let head = "a".repeat(len);
            let tail = " suffix".repeat(25);
            for input in [format!("é{head}é{tail}"), format!("é{head}e\u{301}{tail}")] {
                ids.clear();
                encoder
                    .encode_into(&input, EncodeMode::Ordinary, &mut ids)
                    .unwrap();
                let expected = format!("é{head}é{tail}");
                assert!(ids.iter().copied().eq(expected.bytes().map(u32::from)));
            }
        }
    }

    #[test]
    fn text_streams_outlive_their_tokenizer_and_can_move_to_a_worker() {
        let (mut encoder, mut decoder) = {
            let tokenizer = byte_text();
            (
                tokenizer.encoder(),
                tokenizer.decoder(DecodeMode::SkipSpecial),
            )
        };
        let decoded = std::thread::spawn(move || {
            let mut ids = Vec::new();
            encoder
                .encode_into("<|im_start|>", EncodeMode::Rendered, &mut ids)
                .unwrap();
            encoder
                .encode_into("e\u{301} 😀", EncodeMode::Ordinary, &mut ids)
                .unwrap();
            let mut output = String::new();
            for id in ids {
                decoder.push(&[id], &mut output).unwrap();
            }
            decoder.finish(&mut output).unwrap();
            output
        })
        .join()
        .unwrap();
        assert_eq!(decoded, "é 😀");
    }

    #[test]
    fn tokenizer_can_encode_during_thread_teardown() {
        struct EncodeOnDrop(Tokenizer, std::sync::mpsc::Sender<Vec<u32>>);

        impl Drop for EncodeOnDrop {
            fn drop(&mut self) {
                self.1
                    .send(self.0.encode("café 文", EncodeMode::Ordinary).unwrap())
                    .unwrap();
            }
        }

        thread_local! {
            static ON_EXIT: std::cell::OnceCell<EncodeOnDrop> = const { std::cell::OnceCell::new() };
        }

        let tokenizer = byte_text();
        let (send, receive) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            // Register the consumer before warming the tokenizer's search cache.
            ON_EXIT.with(|slot| assert!(slot.set(EncodeOnDrop(tokenizer.clone(), send)).is_ok()));
            tokenizer.encode("warm", EncodeMode::Ordinary).unwrap();
        })
        .join()
        .unwrap();
        let expected: Vec<u32> = "café 文".bytes().map(u32::from).collect();
        assert_eq!(receive.try_recv().unwrap(), expected);
    }
}
