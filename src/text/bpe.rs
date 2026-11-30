use std::cell::OnceCell;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, TryReserveError, binary_heap::PeekMut};
use std::ops::Range;
use std::sync::LazyLock;

use regex::Regex;
use unicode_normalization_alignments::{IsNormalized, UnicodeNormalization, is_nfc_quick};

use super::{
    ASCII_HIGH_BITS, ASCII_SCAN_BLOCK, MERGE_BITS as FIELD_BITS, PackedOffsets, append_gpt2_bytes,
    append_text, ascii_prefix_len, ascii_suffix_in_block, ascii_suffix_len,
};
use crate::{CheckpointFailure, VOCAB_SIZE, artifact::MERGE_COUNT};

// Adapted from llama.cpp's Qwen35 split. Handle whitespace lookahead below
// and batch ASCII digits; encoding still treats each digit as its own piece.
const SPLIT: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|[0-9]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+";
static QWEN_REGEX: LazyLock<Result<Regex, regex::Error>> = LazyLock::new(|| Regex::new(SPLIT));
thread_local! {
    static THREAD_SPLIT: OnceCell<Regex> = const { OnceCell::new() };
}
const NONE: usize = usize::MAX;
const BYTE_IDS: usize = 256;
const FIELD_MASK: u64 = (1 << FIELD_BITS) - 1;
// The exclusive end of the last merge row must also fit.
const _: () = assert!(VOCAB_SIZE <= 1 << FIELD_BITS && MERGE_COUNT < 1 << FIELD_BITS);

#[derive(Clone, Copy)]
struct Merge {
    rank: u32,
    id: u32,
}

impl Merge {
    const MISSING: Self = Self {
        rank: u32::MAX,
        id: 0,
    };

    fn packed(self) -> u64 {
        (u64::from(self.rank) << FIELD_BITS) | u64::from(self.id)
    }
}

// Pack the pinned vocabulary's result ID delta with its rank.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct ByteMerge(u32);

impl ByteMerge {
    const MISSING: Self = Self(u32::MAX);
    const MAX_DELTA: u32 = u32::MAX >> FIELD_BITS;

    fn new(merge: Merge) -> Option<Self> {
        let delta = merge.id.checked_sub(merge.rank)?;
        if delta > Self::MAX_DELTA || merge.rank >= MERGE_COUNT as u32 {
            return None;
        }
        Some(Self((delta << FIELD_BITS) | merge.rank))
    }

    fn available(self) -> Option<Merge> {
        if self == Self::MISSING {
            return None;
        }
        let rank = self.0 & FIELD_MASK as u32;
        Some(Merge {
            rank,
            id: rank + (self.0 >> FIELD_BITS),
        })
    }
}

// Right ID, rank and merged ID need 54 bits. Keeping the right ID
// first lets row lookup and sorting compare one 32-bit load.
#[repr(transparent)]
struct Edge([u8; 7]);
const _: () = assert!(FIELD_BITS == 18);

impl Edge {
    fn new(right: u32, rank: u32, id: u32) -> Self {
        let bits = (u64::from(right) << (2 * FIELD_BITS)) | Merge { rank, id }.packed();
        let [_, a, b, c, d, e, f, g] = bits.to_be_bytes();
        Self([a, b, c, d, e, f, g])
    }

    fn right(&self) -> u32 {
        let [a, b, c, d, ..] = self.0;
        u32::from_be_bytes([a, b, c, d]) >> 12
    }

    fn merge(&self) -> Merge {
        let [_, _, c, d, e, f, g] = self.0;
        // The trailing word contains the ID and the low 14 bits of rank.
        let low = u32::from_be_bytes([d, e, f, g]);
        Merge {
            rank: (u32::from(c & 0xf) << 14) | (low >> FIELD_BITS),
            id: low & FIELD_MASK as u32,
        }
    }
}

// Rank is the index in the original merge list, not a fourth field.
struct PendingEdge(u64);

impl PendingEdge {
    fn new(left: u32, right: u32, id: u32) -> Self {
        Self(
            (u64::from(left) << (2 * FIELD_BITS))
                | (u64::from(right) << FIELD_BITS)
                | u64::from(id),
        )
    }

    fn pair(&self) -> (u32, u32) {
        (
            (self.0 >> (2 * FIELD_BITS)) as u32,
            ((self.0 >> FIELD_BITS) & FIELD_MASK) as u32,
        )
    }

    fn id(&self) -> u32 {
        (self.0 & FIELD_MASK) as u32
    }
}

struct Ranks {
    // Indexed by raw byte, not vocabulary ID, so seeding does not remap input.
    bytes: Vec<ByteMerge>,
    // High IDs use 32-ID bitmaps. The high word counts rows represented
    // in earlier blocks, including the dense low-ID prefix.
    row_blocks: Vec<u64>,
    offsets: PackedOffsets<FIELD_BITS>,
    // Rows are in left-ID order, with edges ordered by right ID.
    edges: Vec<Edge>,
}

impl Ranks {
    // Keep common low-ID probes on the direct offset path.
    const DIRECT_ROWS: u32 = 32_768;
    const ROW_BLOCK: usize = u32::BITS as usize;

    fn new(
        pending: Vec<PendingEdge>,
        sparse_rows: usize,
        byte_values: &[u8; BYTE_IDS],
    ) -> Result<Self, CheckpointFailure> {
        const { assert!((Ranks::DIRECT_ROWS as usize).is_multiple_of(Ranks::ROW_BLOCK)) };
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(BYTE_IDS * BYTE_IDS)?;
        bytes.resize(BYTE_IDS * BYTE_IDS, ByteMerge::MISSING);
        let mut offsets = Vec::new();
        offsets.try_reserve_exact(sparse_rows + 1)?;
        offsets.resize(sparse_rows + 1, 0);
        for (rank, entry) in pending.iter().enumerate() {
            let (left, right) = entry.pair();
            if is_byte_pair(left, right) {
                let slot =
                    raw_byte_pair_slot(byte_values[left as usize], byte_values[right as usize]);
                if bytes[slot] != ByteMerge::MISSING {
                    return Err(duplicate_merge(left, right));
                }
                let merge = Merge {
                    rank: rank as u32,
                    id: entry.id(),
                };
                bytes[slot] = ByteMerge::new(merge).ok_or_else(|| {
                    CheckpointFailure::InvalidMetadata(
                        format!("raw byte merge at rank {rank} does not fit its packed entry")
                            .into(),
                    )
                })?;
            } else {
                offsets[left as usize] += 1;
            }
        }
        let mut total = 0;
        for count in &mut offsets {
            total += *count;
            *count = total;
        }

        // Scatter backwards from each row's exclusive end. The cursors become
        // the final row starts, with the trailing offset still at the total.
        let mut edges = Vec::new();
        edges.try_reserve_exact(total as usize)?;
        {
            let slots = &mut edges.spare_capacity_mut()[..total as usize];
            for (rank, entry) in pending.into_iter().enumerate() {
                let (left, right) = entry.pair();
                if !is_byte_pair(left, right) {
                    let cursor = &mut offsets[left as usize];
                    *cursor -= 1;
                    slots[*cursor as usize].write(Edge::new(right, rank as u32, entry.id()));
                }
            }
        }
        // SAFETY: The counting and scatter passes visit exactly the same
        // sparse entries. Each row starts at its exclusive end and writes one
        // distinct slot per counted entry, filling the reserved prefix.
        unsafe { edges.set_len(total as usize) };

        let direct = sparse_rows.min(Self::DIRECT_ROWS as usize);
        let mut row_blocks = Vec::new();
        row_blocks.try_reserve_exact((sparse_rows - direct).div_ceil(Self::ROW_BLOCK))?;
        let mut populated = direct;
        for base in (0..sparse_rows).step_by(Self::ROW_BLOCK) {
            let prefix = populated as u64;
            let mut mask = 0_u32;
            for left in base..(base + Self::ROW_BLOCK).min(sparse_rows) {
                let start = offsets[left];
                let end = offsets[left + 1];
                if start == end {
                    continue;
                }
                if base >= direct {
                    mask |= 1 << (left - base);
                    // Compact starts in place. The write never passes the read.
                    offsets[populated] = start;
                    populated += 1;
                }
                let row = &mut edges[start as usize..end as usize];
                if row.len() < 2 {
                    continue;
                }
                row.sort_unstable_by_key(Edge::right);
                if let Some([edge, _]) = row
                    .array_windows::<2>()
                    .find(|[left, right]| left.right() == right.right())
                {
                    return Err(duplicate_merge(left as u32, edge.right()));
                }
            }
            if base >= direct {
                row_blocks.push((prefix << u32::BITS) | u64::from(mask));
            }
        }
        offsets[populated] = total;
        offsets.truncate(populated + 1);
        Ok(Self {
            bytes,
            row_blocks,
            offsets: PackedOffsets::pack(&offsets)?,
            edges,
        })
    }

    fn byte_pair(&self, left: u8, right: u8) -> Option<Merge> {
        self.bytes[raw_byte_pair_slot(left, right)].available()
    }

    fn merged_pair(&self, left: u32, right: u32) -> Option<Merge> {
        debug_assert!(!is_byte_pair(left, right));
        let row = if left < Self::DIRECT_ROWS {
            left
        } else {
            let left = left - Self::DIRECT_ROWS;
            let &block = self.row_blocks.get((left / u32::BITS) as usize)?;
            let mask = block as u32;
            let bit = 1 << (left % u32::BITS);
            if mask & bit == 0 {
                return None;
            }
            (block >> u32::BITS) as u32 + (mask & (bit - 1)).count_ones()
        };
        let [start, end] = self.offsets.pair(row)?;
        let edges = &self.edges[start as usize..end as usize];
        let edge = if edges.len() <= 4 {
            edges.iter().find(|edge| edge.right() == right)?
        } else {
            let edge = edges.get(edges.partition_point(|edge| edge.right() < right))?;
            if edge.right() != right {
                return None;
            }
            edge
        };
        Some(edge.merge())
    }
}

fn is_byte_pair(left: u32, right: u32) -> bool {
    (left | right) < BYTE_IDS as u32
}

fn raw_byte_pair_slot(left: u8, right: u8) -> usize {
    // Use the byte order of supported hosts so the scanner can load a pair once.
    usize::from(u16::from_le_bytes([left, right]))
}

fn duplicate_merge(left: u32, right: u32) -> CheckpointFailure {
    CheckpointFailure::InvalidMetadata(
        format!("duplicate tokenizer merge for IDs {left} and {right}").into(),
    )
}

pub(super) struct OrdinaryBpe {
    byte_ids: [u8; BYTE_IDS],
    ranks: Ranks,
    max_merge_width: u16,
    split: &'static Regex,
}

/// Validated token IDs in source rank order, independent of the GGUF header.
pub(super) struct ParsedMerges {
    byte_ids: [u8; BYTE_IDS],
    byte_values: [u8; BYTE_IDS],
    pending: Vec<PendingEdge>,
    sparse_rows: usize,
    max_merge_width: u16,
    split: &'static Regex,
}

impl ParsedMerges {
    pub(super) fn parse<'a>(
        byte_ids: [u32; BYTE_IDS],
        lookup_multi: impl Fn(&[u8], Option<u32>) -> Option<u32>,
        merges: impl ExactSizeIterator<Item = Result<&'a str, CheckpointFailure>>,
    ) -> Result<Self, CheckpointFailure> {
        let mut ids = [0; BYTE_IDS];
        // The vocabulary index assigns one distinct ID to each byte.
        let mut values = [0; BYTE_IDS];
        for (byte, (slot, id)) in ids.iter_mut().zip(byte_ids).enumerate() {
            *slot = u8::try_from(id).map_err(|_| {
                let message = if id == u32::MAX {
                    format!("missing tokenizer byte {byte}")
                } else {
                    format!("token ID {id} for byte {byte} is outside the byte vocabulary")
                };
                CheckpointFailure::InvalidMetadata(message.into())
            })?;
            values[usize::from(*slot)] = byte as u8;
        }
        let split = QWEN_REGEX
            .as_ref()
            .map_err(|source| CheckpointFailure::TokenizerPattern(source.clone()))?;
        // The validated byte map is authoritative for one-byte operands;
        // only longer spellings need the temporary vocabulary hash table.
        let lookup_longer = |bytes: &[u8], hint| {
            lookup_multi(bytes, hint)
                .filter(|&id| (BYTE_IDS as u32..VOCAB_SIZE as u32).contains(&id))
        };
        let lookup = |bytes: &[u8]| match *bytes {
            [byte] => Some(u32::from(ids[usize::from(byte)])),
            _ => lookup_longer(bytes, None),
        };
        let mut pending = Vec::new();
        pending.try_reserve_exact(merges.len())?;
        let mut joined = Vec::new();
        let mut sparse_rows = 0;
        let mut max_merge_width = 2;
        let mut next_id = BYTE_IDS as u32;
        for (rank, pair) in merges.enumerate() {
            let invalid = || {
                CheckpointFailure::InvalidMetadata(
                    format!("invalid tokenizer merge at rank {rank}").into(),
                )
            };
            let (left, right) = pair?
                .split_once(' ')
                .filter(|(left, right)| !left.is_empty() && !right.is_empty())
                .ok_or_else(invalid)?;
            // One alphabet scalar yields one byte, but the GGUF spells it
            // with one or two UTF-8 bytes. Check the decoded width only if
            // the spelling length cannot prove the links fit.
            const MAX_WIDTH: usize = u16::MAX as usize;
            let encoded_len = left.len() + right.len();
            let capacity = if encoded_len <= MAX_WIDTH {
                encoded_len
            } else {
                if encoded_len > 2 * MAX_WIDTH {
                    return Err(invalid());
                }
                let decoded_len = left.chars().count() + right.chars().count();
                if decoded_len > MAX_WIDTH {
                    return Err(invalid());
                }
                decoded_len
            };
            joined.clear();
            joined.try_reserve(capacity)?;
            append_gpt2_bytes(left, &mut joined).ok_or_else(invalid)?;
            let boundary = joined.len();
            append_gpt2_bytes(right, &mut joined).ok_or_else(invalid)?;
            max_merge_width = max_merge_width.max(joined.len() as u16);
            let left_id = lookup(&joined[..boundary]).ok_or_else(invalid)?;
            let right_id = lookup(&joined[boundary..]).ok_or_else(invalid)?;
            // Almost every pinned merge forms the piece after the preceding
            // result. The lookup checks the bytes before accepting the hint.
            let id = lookup_longer(&joined, Some(next_id)).ok_or_else(invalid)?;
            next_id = id + 1;
            if !is_byte_pair(left_id, right_id) {
                sparse_rows = sparse_rows.max(left_id as usize + 1);
            }
            pending.push(PendingEdge::new(left_id, right_id, id));
        }
        Ok(Self {
            byte_ids: ids,
            byte_values: values,
            pending,
            sparse_rows,
            max_merge_width,
            split,
        })
    }

    pub(super) fn build(self) -> Result<OrdinaryBpe, CheckpointFailure> {
        Ok(OrdinaryBpe {
            byte_ids: self.byte_ids,
            ranks: Ranks::new(self.pending, self.sparse_rows, &self.byte_values)?,
            max_merge_width: self.max_merge_width,
            split: self.split,
        })
    }
}

impl OrdinaryBpe {
    #[cfg(test)]
    pub(super) fn from_fixture<'a>(
        byte_ids: [u32; BYTE_IDS],
        lookup_multi: impl Fn(&[u8]) -> Option<u32>,
        merges: impl ExactSizeIterator<Item = Result<&'a str, CheckpointFailure>>,
    ) -> Result<Self, CheckpointFailure> {
        ParsedMerges::parse(byte_ids, |bytes, _| lookup_multi(bytes), merges)?.build()
    }

    fn byte_id(&self, byte: u8) -> u8 {
        self.byte_ids[usize::from(byte)]
    }

    pub(super) fn encode_into(
        &self,
        text: &str,
        ids: &mut Vec<u32>,
        scratch: &mut Scratch,
    ) -> Result<(), TryReserveError> {
        let bytes = text.as_bytes();
        if bytes.len() <= 1 {
            // A one-byte string is ASCII, already NFC, and one pre-token.
            return merge_short(bytes, self, ids);
        }
        let Scratch { normalized, word } = scratch;
        let mut emit = |span: &str| match span.as_bytes() {
            // No other alternative can start with a number. A single
            // ASCII digit can use the usual one-byte piece path.
            bytes @ [b'0'..=b'9', _, ..] => {
                ids.try_reserve(bytes.len())?;
                ids.extend(bytes.iter().map(|&byte| u32::from(self.byte_id(byte))));
                Ok(())
            }
            bytes => word.merge(bytes, self, ids),
        };
        let ascii_prefix = ascii_prefix_len(bytes);
        if ascii_prefix == text.len() {
            return for_each_ascii_span(text, emit);
        }
        // Emit already-stable pre-tokens from the original ASCII prefix,
        // so a later NFC change does not copy them into normalization scratch.
        let rest = split_ascii_prefix(text, ascii_prefix, &mut emit)?;
        let ascii_prefix = ascii_prefix - (text.len() - rest.len());
        let mut encode =
            |split: &Regex| for_each_mixed_span(rest, ascii_prefix, split, normalized, &mut emit);
        // Cloning shares the compiled pattern but gives this thread its own search cache.
        match THREAD_SPLIT.try_with(|local| encode(local.get_or_init(|| self.split.clone()))) {
            Ok(result) => result,
            // Encoding is also allowed from destructors running after this cache was dropped.
            Err(_) => encode(self.split),
        }
    }
}

fn for_each_mixed_span(
    text: &str,
    ascii_prefix: usize,
    split: &Regex,
    normalized: &mut String,
    mut emit: impl FnMut(&str) -> Result<(), TryReserveError>,
) -> Result<(), TryReserveError> {
    let bytes = text.as_bytes();
    let non_ascii_end = bytes.len() - ascii_suffix_len(&bytes[ascii_prefix..]);
    let mut start = 0;
    let mut prefix = ascii_prefix;
    for island in ascii_interiors(&bytes[ascii_prefix..non_ascii_end]) {
        let left = ascii_prefix + island.start;
        let right = ascii_prefix + island.end;
        let end = left - start - ascii_suffix_len(&bytes[start + prefix..left]);
        for_each_mixed_part(
            &text[start..left],
            prefix..end,
            split,
            normalized,
            &mut emit,
        )?;
        for_each_ascii_span(&text[left..right], &mut emit)?;
        start = right;
        prefix = ascii_prefix_len(&bytes[start..non_ascii_end]);
    }
    for_each_mixed_part(
        &text[start..],
        prefix..non_ascii_end - start,
        split,
        normalized,
        &mut emit,
    )
}

fn for_each_mixed_part(
    text: &str,
    non_ascii: Range<usize>,
    split: &Regex,
    normalized: &mut String,
    mut emit: impl FnMut(&str) -> Result<(), TryReserveError>,
) -> Result<(), TryReserveError> {
    // ASCII starters reset the combining class. The quick check still sees
    // any mark that could compose with the last ASCII byte of the prefix.
    let end = non_ascii.end;
    if is_definitely_nfc(&text[non_ascii.clone()]) {
        return for_each_span(text, split, text.len() - end, emit);
    }
    let (middle, suffix) = split_ascii_suffix(text, end);
    normalize(middle, non_ascii, normalized)?;
    for_each_span(normalized, split, middle.len() - end, &mut emit)?;
    for_each_ascii_span(suffix, emit)
}

fn is_definitely_nfc(mut text: &str) -> bool {
    const WINDOW_BYTES: usize = 128;
    while text.len() > WINDOW_BYTES {
        // ASCII resets the combining class to zero. Quick_Check will
        // still detect Maybe if the next character can compose backward.
        if text.as_bytes()[..WINDOW_BYTES].is_ascii() {
            text = &text[WINDOW_BYTES..];
            continue;
        }
        let end = text.floor_char_boundary(WINDOW_BYTES);
        let prefix = &text[..end];
        // Bound the amount of work Quick_Check does after encountering Maybe.
        if is_nfc_quick(prefix.chars()) != IsNormalized::Yes {
            return false;
        }
        // Recheck the final scalar with its next neighbor, preserving combining-class order.
        let last = prefix.char_indices().next_back().unwrap().0;
        text = &text[last..];
    }
    text.is_ascii() || is_nfc_quick(text.chars()) == IsNormalized::Yes
}

fn normalize(text: &str, non_ascii: Range<usize>, out: &mut String) -> Result<(), TryReserveError> {
    const BLOCK: usize = size_of::<u32>();
    fn append_nfc(text: &str, out: &mut String) -> Result<(), TryReserveError> {
        for (ch, _) in text.nfc() {
            let width = ch.len_utf8();
            if width > out.capacity() - out.len() {
                out.try_reserve(width)?;
            }
            out.push(ch);
        }
        Ok(())
    }

    let input_len = text.len();
    // The final ASCII byte may be a starter for the first combining mark.
    let low = non_ascii.start.saturating_sub(1);
    let (prefix, rest) = text.split_at(low);
    let (text, suffix) = rest.split_at(non_ascii.end - low);

    out.clear();
    out.try_reserve(input_len)?;
    out.push_str(prefix);
    let bytes = text.as_bytes();
    let blocks = bytes.as_chunks::<BLOCK>().0;
    let mut next = 0;
    let mut start = 0;
    while let Some(remaining) = blocks.get(next..) {
        let Some(i) = remaining.iter().position(|block| block.is_ascii()) else {
            break;
        };
        // Find short islands with packed probes, then recover the exact
        // edges. The preceding block, if any, did not pass the ASCII test.
        let at = (next + i) * BLOCK;
        let low = at - ascii_suffix_in_block(&bytes[at.saturating_sub(BLOCK).max(start)..at]);
        let end = at + BLOCK;
        let high = end + ascii_prefix_len(&bytes[end..]);
        // ASCII never combines backward. Keep its last starter with any
        // following combining marks, and resume after the non-ASCII block.
        let copy_end = high - 1;
        append_nfc(&text[start..low], out)?;
        append_text(out, &text[low..copy_end])?;
        start = copy_end;
        next = high / BLOCK + 1;
    }
    append_nfc(&text[start..], out)?;
    append_text(out, suffix)
}

const ASCII_BOUNDARY_SEARCH: usize = 128;

fn ascii_pretoken_boundary([left, right]: &[u8; 2]) -> bool {
    // In ASCII, a match containing a letter can only continue with letters.
    // Digits are independent in Qwen's grammar, but keep the batched run intact.
    match left {
        b'A'..=b'Z' | b'a'..=b'z' => !right.is_ascii_alphabetic(),
        b'0'..=b'9' => !right.is_ascii_digit(),
        _ => false,
    }
}

fn ascii_interiors(bytes: &[u8]) -> impl Iterator<Item = Range<usize>> + '_ {
    let blocks = bytes.as_chunks::<ASCII_SCAN_BLOCK>().0;
    // The caller starts the region at the first non-ASCII byte.
    let mut next = blocks.iter().enumerate().skip(1);
    std::iter::from_fn(move || {
        loop {
            let (start, _) = next.find(|(_, block)| block.is_ascii())?;
            let end = next
                .find(|(_, block)| !block.is_ascii())
                .map_or(blocks.len(), |(i, _)| i);
            let low = start * ASCII_SCAN_BLOCK;
            let high = end * ASCII_SCAN_BLOCK;
            // Both cuts are between ASCII starters and end a letter or
            // digit span. Neither NFC nor whitespace lookahead crosses them.
            let Some(left) = bytes[low..low + ASCII_BOUNDARY_SEARCH]
                .array_windows::<2>()
                .position(ascii_pretoken_boundary)
            else {
                continue;
            };
            let tail = high - ASCII_BOUNDARY_SEARCH;
            if let Some(right) = bytes[tail..high]
                .array_windows::<2>()
                .rposition(ascii_pretoken_boundary)
            {
                return Some(low + left + 1..tail + right + 1);
            }
        }
    })
}

fn split_ascii_prefix<'a>(
    text: &'a str,
    ascii_prefix: usize,
    emit: impl FnMut(&'a str) -> Result<(), TryReserveError>,
) -> Result<&'a str, TryReserveError> {
    if ascii_prefix == 0 {
        return Ok(text);
    }
    // Normalization can change the ASCII starter immediately before
    // non-ASCII input. All but the last byte of the known prefix are stable.
    let bound = ascii_prefix - 1;
    let low = bound.saturating_sub(ASCII_BOUNDARY_SEARCH);
    let cut = text.as_bytes()[low..bound]
        .array_windows::<2>()
        .rposition(ascii_pretoken_boundary);
    match cut {
        Some(index) => {
            let (prefix, rest) = text.split_at(low + index + 1);
            for_each_ascii_span(prefix, emit)?;
            Ok(rest)
        }
        None => Ok(text),
    }
}

fn split_ascii_suffix(text: &str, start: usize) -> (&str, &str) {
    let bytes = text.as_bytes();
    let end = (start + ASCII_BOUNDARY_SEARCH).min(bytes.len());
    // Both sides of the cut are ASCII starters, so NFC cannot move or
    // compose anything across it. No boundary in this window means no cut.
    let cut = bytes[start..end]
        .array_windows::<2>()
        .position(ascii_pretoken_boundary)
        .map_or(bytes.len(), |index| start + index + 1);
    text.split_at(cut)
}

#[inline]
fn in_ascii_class<const LETTERS: bool>(byte: u8) -> bool {
    if LETTERS {
        byte.is_ascii_alphabetic()
    } else {
        byte.is_ascii_digit()
    }
}

#[inline]
fn ascii_class_prefix<const LETTERS: bool>(bytes: &[u8]) -> usize {
    // A scalar probe keeps short words off the word-at-a-time path.
    const PROBE: usize = 8;
    for (i, &byte) in bytes.iter().enumerate() {
        if !in_ascii_class::<LETTERS>(byte) {
            return i;
        }
        if i == PROBE - 1 {
            return PROBE + long_ascii_class_prefix::<LETTERS>(&bytes[PROBE..]);
        }
    }
    bytes.len()
}

#[inline(never)]
fn long_ascii_class_prefix<const LETTERS: bool>(bytes: &[u8]) -> usize {
    const LANES: usize = size_of::<u64>();
    let floor = u64::from_le_bytes([if LETTERS { b'a' } else { b'0' }; LANES]);
    let ceiling_shift = u64::from_le_bytes([0x7f - if LETTERS { b'z' } else { b'9' }; LANES]);
    // ASCII letters differ by bit 5. Folding it places both cases in one
    // range; punctuation outside the two letter ranges stays outside it.
    let fold = u64::from_le_bytes([if LETTERS { 0x20 } else { 0 }; LANES]);
    let (groups, tail) = bytes.as_chunks::<LANES>();
    for (i, group) in groups.iter().enumerate() {
        let word = u64::from_le_bytes(*group) | fold;
        // An in-range byte causes neither a carry nor a borrow and keeps
        // bit 7 clear. The first out-of-range byte sets bit 7 in at least
        // one term; carries and borrows can only affect later bytes.
        let invalid =
            (word | word.wrapping_sub(floor) | word.wrapping_add(ceiling_shift)) & ASCII_HIGH_BITS;
        if invalid != 0 {
            return i * LANES + invalid.trailing_zeros() as usize / u8::BITS as usize;
        }
    }
    groups.len() * LANES
        + tail
            .iter()
            .position(|&byte| !in_ascii_class::<LETTERS>(byte))
            .unwrap_or(tail.len())
}

const fn ascii_lanes(byte: u8) -> u64 {
    u64::from_le_bytes([byte; size_of::<u64>()])
}

// Only bit 7 of each lane is meaningful. The input lanes are ASCII:
// additions cannot carry across lanes, and setting bit 7 before subtraction
// prevents borrowing from the neighboring lane.
#[inline]
fn ascii_eq_mask(word: u64, byte: u8) -> u64 {
    !((word ^ ascii_lanes(byte)) + !ASCII_HIGH_BITS)
}

#[inline]
fn ascii_range_mask(word: u64, lo: u8, hi: u8) -> u64 {
    ((word | ASCII_HIGH_BITS) - ascii_lanes(lo)) & !(word + ascii_lanes(0x7f - hi))
}

#[inline]
fn ascii_space_mask(word: u64) -> u64 {
    ascii_eq_mask(word, b' ') | ascii_range_mask(word, b'\t', b'\r')
}

#[inline]
fn is_qwen_ascii_space(byte: u8) -> bool {
    // Unicode White_Space includes vertical tab, unlike Rust's ASCII helper.
    matches!(byte, b' ' | b'\t'..=b'\r')
}

#[inline]
fn is_qwen_newline(byte: u8) -> bool {
    matches!(byte, b'\n' | b'\r')
}

#[inline]
fn ascii_space_prefix(first: u8, rest: &[u8]) -> (usize, usize) {
    const PROBE: usize = 8;
    let mut end = 1;
    let mut last_newline = usize::from(is_qwen_newline(first));
    for &byte in rest.iter().take(PROBE - 1) {
        if !is_qwen_ascii_space(byte) {
            return (end, last_newline);
        }
        end += 1;
        if is_qwen_newline(byte) {
            last_newline = end;
        }
    }
    if end == PROBE {
        long_ascii_space_prefix(rest, end, last_newline)
    } else {
        (end, last_newline)
    }
}

#[inline(never)]
fn long_ascii_space_prefix(rest: &[u8], mut end: usize, mut last_newline: usize) -> (usize, usize) {
    const LANES: usize = size_of::<u64>();
    const LOW_ONES: u64 = ascii_lanes(1);
    // `rest` omits the first byte, unlike the returned offsets.
    let mut remaining = &rest[end - 1..];
    while let Some((group, tail)) = remaining.split_first_chunk::<LANES>() {
        let word = u64::from_le_bytes(*group);
        if !ascii_space_mask(word) & ASCII_HIGH_BITS != 0 {
            break;
        }
        // Of the six whitespace bytes, only LF (010) and CR (101) alternate
        // in both adjacent pairs of their three low bits.
        let transitions = word ^ (word >> 1);
        let newlines = transitions & (transitions >> 1) & LOW_ONES;
        if newlines != 0 {
            last_newline = end + (newlines.bit_width() as usize).div_ceil(8);
        }
        end += LANES;
        remaining = tail;
    }
    for &byte in remaining {
        if !is_qwen_ascii_space(byte) {
            break;
        }
        end += 1;
        if is_qwen_newline(byte) {
            last_newline = end;
        }
    }
    (end, last_newline)
}

#[inline]
fn is_qwen_ascii_punct(byte: u8) -> bool {
    !byte.is_ascii_alphanumeric() && !is_qwen_ascii_space(byte)
}

#[inline]
fn in_ascii_punct_run<const PUNCT: bool>(byte: u8) -> bool {
    if PUNCT {
        is_qwen_ascii_punct(byte)
    } else {
        is_qwen_newline(byte)
    }
}

#[inline]
fn ascii_punct_run_prefix<const PUNCT: bool>(bytes: &[u8]) -> usize {
    // Short delimiters and CRLFs never need the packed loop.
    const PROBE: usize = 4;
    for (i, &byte) in bytes.iter().enumerate() {
        if !in_ascii_punct_run::<PUNCT>(byte) {
            return i;
        }
        if i == PROBE - 1 {
            return PROBE + long_ascii_punct_run_prefix::<PUNCT>(&bytes[PROBE..]);
        }
    }
    bytes.len()
}

#[inline(never)]
fn long_ascii_punct_run_prefix<const PUNCT: bool>(bytes: &[u8]) -> usize {
    const LANES: usize = size_of::<u64>();
    let (groups, tail) = bytes.as_chunks::<LANES>();
    for (i, group) in groups.iter().enumerate() {
        let word = u64::from_le_bytes(*group);
        let stop = if PUNCT {
            ascii_range_mask(word | ascii_lanes(0x20), b'a', b'z')
                | ascii_range_mask(word, b'0', b'9')
                | ascii_space_mask(word)
        } else {
            !(ascii_eq_mask(word, b'\n') | ascii_eq_mask(word, b'\r'))
        } & ASCII_HIGH_BITS;
        if stop != 0 {
            return i * LANES + stop.trailing_zeros() as usize / u8::BITS as usize;
        }
    }
    groups.len() * LANES
        + tail
            .iter()
            .position(|&byte| !in_ascii_punct_run::<PUNCT>(byte))
            .unwrap_or(tail.len())
}

// ASCII specialization of SPLIT, including Qwen's whitespace lookahead.
// Enter only for ASCII input at known match boundaries.
fn for_each_ascii_span<'a>(
    mut text: &'a str,
    mut emit: impl FnMut(&'a str) -> Result<(), TryReserveError>,
) -> Result<(), TryReserveError> {
    debug_assert!(text.is_ascii());
    let is_letter = |b: u8| b.is_ascii_alphabetic();

    while let Some((&first, rest)) = text.as_bytes().split_first() {
        let contraction = if first == b'\'' {
            match rest {
                [b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D', ..] => 2,
                [b'r' | b'R' | b'v' | b'V', b'e' | b'E', ..] | [b'l' | b'L', b'l' | b'L', ..] => 3,
                _ => 0,
            }
        } else {
            0
        };
        let len = if is_letter(first) {
            1 + ascii_class_prefix::<true>(rest)
        } else if contraction != 0 {
            contraction
        } else if first.is_ascii_digit() {
            1 + ascii_class_prefix::<false>(rest)
        } else if !is_qwen_newline(first) && rest.first().is_some_and(u8::is_ascii_alphabetic) {
            // One non-letter, non-number prefix is part of the word.
            1 + ascii_class_prefix::<true>(rest)
        } else if is_qwen_ascii_punct(first)
            || (first == b' ' && rest.first().copied().is_some_and(is_qwen_ascii_punct))
        {
            let punct_end = 1 + ascii_punct_run_prefix::<true>(rest);
            punct_end + ascii_punct_run_prefix::<false>(&text.as_bytes()[punct_end..])
        } else {
            let (end, last_newline) = ascii_space_prefix(first, rest);
            if last_newline != 0 {
                last_newline
            } else if end < text.len() && end > 1 {
                end - 1
            } else {
                end
            }
        };
        let (piece, tail) = text.split_at(len);
        emit(piece)?;
        text = tail;
    }
    Ok(())
}

fn for_each_span<'a>(
    mut text: &'a str,
    split: &Regex,
    ascii_tail: usize,
    mut emit: impl FnMut(&'a str) -> Result<(), TryReserveError>,
) -> Result<(), TryReserveError> {
    // The final alternatives in Qwen's pattern are `\s+(?!\S)|\s+`.
    // Away from EOF the first matches all but the last scalar of a whitespace
    // run, provided at least two scalars remain. Re-scan the last scalar so
    // a higher-priority branch can consume it with the next word or punctuation.
    // The earlier newline branch takes precedence and is never shortened.
    // Switch to the ASCII scanner only at an emitted match boundary,
    // including shortened whitespace matches.
    'remaining: loop {
        for hit in split.find_iter(text) {
            let piece = hit.as_str();
            if hit.end() < text.len()
                && let Some(last) = piece.chars().next_back()
                && last.is_whitespace()
                && !matches!(last, '\r' | '\n')
                && piece.len() > last.len_utf8()
            {
                // Only the final `\s+` alternative can end in non-CR/LF whitespace.
                let end = hit.end() - last.len_utf8();
                emit(&text[hit.start()..end])?;
                if text.len() - end <= ascii_tail {
                    return for_each_ascii_span(&text[end..], emit);
                }
                text = &text[end..];
                continue 'remaining;
            }
            emit(piece)?;
            if text.len() - hit.end() <= ascii_tail {
                return for_each_ascii_span(&text[hit.end()..], emit);
            }
        }
        return Ok(());
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn tokenizer_requires_every_byte_to_have_an_id_in_the_byte_vocabulary() {
        for (id, message) in [
            (u32::MAX, "missing tokenizer byte 97"),
            (
                256,
                "token ID 256 for byte 97 is outside the byte vocabulary",
            ),
        ] {
            let mut byte_ids = std::array::from_fn(|i| i as u32);
            byte_ids[97] = id;
            assert!(matches!(
                OrdinaryBpe::from_fixture(byte_ids, |_| None, std::iter::empty()),
                Err(CheckpointFailure::InvalidMetadata(actual)) if actual == message
            ));
        }
    }

    #[test]
    fn duplicate_merge_pairs_are_rejected_in_both_tables() {
        let byte_ids = std::array::from_fn(|i| i as u32);
        let vocab = HashMap::from([("a", 97), ("b", 98), ("ab", 256), ("abb", 257)]);
        for (pairs, message) in [
            (
                ["a b", "a b", "ab b"],
                "duplicate tokenizer merge for IDs 97 and 98",
            ),
            (
                ["a b", "ab b", "ab b"],
                "duplicate tokenizer merge for IDs 256 and 98",
            ),
        ] {
            assert!(matches!(
                OrdinaryBpe::from_fixture(
                    byte_ids,
                    |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
                    pairs.into_iter().map(Ok),
                ),
                Err(CheckpointFailure::InvalidMetadata(actual)) if actual == message
            ));
        }
    }

    #[test]
    fn raw_byte_pairs_preserve_packed_ranks_and_ids() {
        let values = std::array::from_fn(|i| i as u8);
        let mut ranks = Ranks::new(Vec::new(), 0, &values).unwrap();
        assert!(ranks.byte_pair(255, 255).is_none());
        let slot = raw_byte_pair_slot(255, 255);
        for (rank, id) in [(0, 256), (12345, 12345 + ByteMerge::MAX_DELTA)] {
            ranks.bytes[slot] = ByteMerge::new(Merge { rank, id }).unwrap();
            let merge = ranks.byte_pair(255, 255).unwrap();
            assert_eq!((merge.rank, merge.id), (rank, id));
        }
        let wide = PendingEdge::new(255, 255, ByteMerge::MAX_DELTA + 1);
        assert!(matches!(
            Ranks::new(vec![wide], 0, &values),
            Err(CheckpointFailure::InvalidMetadata(message))
                if message == "raw byte merge at rank 0 does not fit its packed entry"
        ));
    }

    #[test]
    fn sparse_merge_entries_preserve_full_width_ranks_and_ids() {
        for (rank, id) in [
            (0, VOCAB_SIZE as u32 - 1),
            (MERGE_COUNT as u32 - 1, 256),
            (MERGE_COUNT as u32 - 1, VOCAB_SIZE as u32 - 1),
            (1 << 15, 1 << 17),
        ] {
            let right = VOCAB_SIZE as u32 - 2;
            let edge = Edge::new(right, rank, id);
            let merge = edge.merge();
            assert_eq!((edge.right(), merge.rank, merge.id), (right, rank, id));
        }
    }

    #[test]
    fn merge_spellings_allow_only_one_literal_separator() {
        let byte_ids = std::array::from_fn(|i| i as u32);
        let vocab = HashMap::from([("a", 97), ("b", 98), ("ab", 256)]);
        for malformed in ["a  b", "a b ", "a b c", " a", "a ", "ab"] {
            assert!(matches!(
                OrdinaryBpe::from_fixture(
                    byte_ids,
                    |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
                    ["a b", malformed].into_iter().map(Ok),
                ),
                Err(CheckpointFailure::InvalidMetadata(msg)) if msg == "invalid tokenizer merge at rank 1"
            ));
        }
    }

    #[test]
    fn sparse_rows_preserve_ranks_and_ids_across_interleaved_inputs() {
        let cutoff = Ranks::DIRECT_ROWS;
        let entries = [
            (402, 255, 610),
            (0, 615, 616),
            (97, 98, 617),
            (402, 0, 618),
            (397, 255, 619),
            (402, 130, 620),
            (398, 255, 621),
            (0, 402, 622),
            (31, 615, 623),
            (32, 615, 624),
            (33, 615, 625),
            (34, 615, 626),
            (64, 615, 627),
            (402, VOCAB_SIZE as u32 - 2, VOCAB_SIZE as u32 - 1),
            (402, 1 << 17, 629),
            (cutoff - 1, 255, 630),
            (cutoff, 255, 631),
            (cutoff + 31, 255, 632),
            (cutoff + 32, 255, 633),
            (VOCAB_SIZE as u32 - 1, 255, 628),
        ];
        let pending = entries
            .iter()
            .map(|&(left, right, id)| PendingEdge::new(left, right, id))
            .collect();
        let values = std::array::from_fn(|i| i as u8);
        let ranks = Ranks::new(pending, VOCAB_SIZE, &values).unwrap();
        for (rank, (left, right, id)) in entries.into_iter().enumerate() {
            let merged = if is_byte_pair(left, right) {
                ranks.byte_pair(left as u8, right as u8)
            } else {
                ranks.merged_pair(left, right)
            }
            .unwrap();
            assert_eq!((merged.rank, merged.id), (rank as u32, id));
        }
        for (left, right) in [
            (1, 615),
            (30, 615),
            (35, 615),
            (63, 615),
            (200, 402),
            (397, 0),
            (399, 255),
            (402, 1),
            (402, (1 << 17) - 1),
            (402, VOCAB_SIZE as u32 - 1),
            (403, 255),
            (cutoff - 2, 255),
            (cutoff + 1, 255),
            (cutoff + 33, 255),
            (VOCAB_SIZE as u32, 255),
        ] {
            assert!(ranks.merged_pair(left, right).is_none());
        }
    }

    #[test]
    fn sparse_row_resolves_boundary_hits_and_misses_during_encoding() {
        let byte_ids = std::array::from_fn(|i| i as u32);
        let abb = VOCAB_SIZE as u32 - 6;
        let vocab = HashMap::from([
            ("a", 97),
            ("b", 98),
            ("c", 99),
            ("d", 100),
            ("e", 101),
            ("f", 102),
            ("h", 104),
            ("ab", 256),
            ("abb", abb),
            ("abbb", abb + 1),
            ("abbc", abb + 2),
            ("abbd", abb + 3),
            ("abbf", abb + 4),
            ("abbh", abb + 5),
        ]);
        let pairs = ["abb h", "abb d", "a b", "abb b", "ab b", "abb f", "abb c"];
        let bpe = OrdinaryBpe::from_fixture(
            byte_ids,
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            pairs.into_iter().map(Ok),
        )
        .unwrap();
        let mut ids = Vec::new();
        let mut scratch = Scratch::default();
        bpe.encode_into("abba abbb abbc abbe abbh abbi", &mut ids, &mut scratch)
            .unwrap();
        assert_eq!(
            ids,
            [
                abb,
                97,
                32,
                abb + 1,
                32,
                abb + 2,
                32,
                abb,
                101,
                32,
                abb + 5,
                32,
                abb,
                105
            ]
        );
    }

    #[test]
    fn four_byte_pieces_follow_all_initial_pair_positions_and_break_ties_leftmost() {
        let vocab = HashMap::from([
            ("ab", 256),
            ("cd", 257),
            ("abcd", 258),
            ("bc", 259),
            ("wx", 260),
            ("vw", 261),
            ("wxy", 262),
            ("vwx", 263),
            ("op", 264),
            ("nop", 265),
            ("mn", 266),
            ("aaa", 267),
            ("aa", 268),
        ]);
        let pairs = [
            "a b", "c d", "ab cd", "b c", "w x", "v w", "wx y", "v wx", "o p", "n op", "m n",
            "aa a", "a a",
        ];
        let bpe = OrdinaryBpe::from_fixture(
            std::array::from_fn(|i| i as u32),
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            pairs.into_iter().map(Ok),
        )
        .unwrap();
        let mut ids = Vec::new();
        let mut scratch = Scratch::default();
        let cases: [(&str, &[u32]); 6] = [
            ("abcd", &[258]),      // The disjoint a+b and c+d can merge again.
            ("vwxy", &[118, 262]), // The first merge is the middle pair.
            ("mnop", &[109, 265]), // The new n+op outranks the unaffected m+n.
            ("aaaa", &[267, 97]),  // The leftmost a+a exposes the better aa+a.
            ("qrst", &[113, 114, 115, 116]),
            ("zabc", &[122, 256, 99]),
        ];
        for (input, expected) in cases {
            ids.clear();
            bpe.encode_into(input, &mut ids, &mut scratch).unwrap();
            assert_eq!(ids, expected, "{input}");
        }
    }

    #[test]
    fn merge_links_cross_wide_tokens_at_large_absolute_positions() {
        let byte_ids = std::array::from_fn(|i| i as u32);
        let powers: Vec<_> = (0..=9).map(|power| "a".repeat(1 << power)).collect();
        let largest = powers.last().unwrap();
        let combined = format!("{largest}bc");
        let mut vocab = HashMap::from([("a", 97), ("b", 98), ("c", 99)]);
        let mut pairs = Vec::new();
        for (rank, pair) in powers.windows(2).enumerate() {
            vocab.insert(pair[1].as_str(), 256 + rank as u32);
            pairs.push(format!("{0} {0}", pair[0]));
        }
        vocab.insert("bc", 265);
        pairs.push("b c".into());
        vocab.insert(combined.as_str(), 266);
        pairs.push(format!("{largest} bc"));
        let bpe = OrdinaryBpe::from_fixture(
            byte_ids,
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            pairs.iter().map(|s| Ok(s.as_str())),
        )
        .unwrap();
        // The final "b c" merge must find its 512-byte predecessor, even
        // though both symbols are beyond byte position u16::MAX.
        let input = largest.repeat(129) + "bc";
        let mut ids = Vec::new();
        bpe.encode_into(&input, &mut ids, &mut Scratch::default())
            .unwrap();
        assert_eq!(ids.len(), 129);
        assert!(ids[..128].iter().all(|&id| id == vocab[largest.as_str()]));
        assert_eq!(ids[128], vocab[combined.as_str()]);
    }

    #[test]
    fn single_seed_grows_by_rank_without_allocating_word_scratch() {
        let vocab = HashMap::from([
            ("ab", 256),
            ("xab", 257),
            ("aby", 258),
            ("xaby", 259),
            ("xxaby", 260),
        ]);
        let bpe = OrdinaryBpe::from_fixture(
            std::array::from_fn(|i| u32::from((i as u8).wrapping_add(1))),
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            ["ab y", "x ab", "x aby", "x xaby", "a b"]
                .into_iter()
                .map(Ok),
        )
        .unwrap();
        let mut scratch = Scratch::default();
        let cases: [(&str, &[u32]); 3] = [
            ("abcdefghij", &[256, 100, 101, 102, 103, 104, 105, 106, 107]),
            (
                "fffffffffxab",
                &[103, 103, 103, 103, 103, 103, 103, 103, 103, 257],
            ),
            ("zxxabyaaaaa", &[123, 260, 98, 98, 98, 98, 98]),
        ];
        for (input, expected) in cases {
            let mut ids = Vec::new();
            bpe.encode_into(input, &mut ids, &mut scratch).unwrap();
            assert_eq!(ids.as_slice(), expected, "{input}");
        }

        let prefix = usize::from(u16::MAX) + 1;
        let mut input = "f".repeat(prefix);
        input.push_str("xab");
        let mut ids = Vec::with_capacity(prefix + 1);
        bpe.encode_into(&input, &mut ids, &mut scratch).unwrap();
        assert_eq!(ids.len(), prefix + 1);
        assert!(ids[..prefix].iter().all(|&id| id == 103));
        assert_eq!(ids[prefix], 257);
        assert_eq!(scratch.word.symbols.capacity(), 0);
        assert_eq!(scratch.word.queue.capacity(), 0);
    }

    #[test]
    fn separated_merges_keep_rank_and_do_not_stage_inert_gaps() {
        const GAP: usize = 65_536;
        let vocab = HashMap::from([
            ("ab", 256),
            ("xab", 257),
            ("zab", 258),
            ("xabzab", 259),
            ("abg", 260),
        ]);
        let bpe = OrdinaryBpe::from_fixture(
            std::array::from_fn(|i| i as u32),
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            ["a b", "x ab", "z ab", "xab zab", "ab g"]
                .into_iter()
                .map(Ok),
        )
        .unwrap();
        let pad = "g".repeat(GAP);
        let input = format!("{pad}xabzab{pad}ab{pad}xab{pad}xabzab");
        let mut ids = Vec::new();
        let mut scratch = Scratch::default();
        bpe.encode_into(&input, &mut ids, &mut scratch).unwrap();

        let mut expected = Vec::new();
        for (raw, merged) in [(GAP, 259), (GAP, 260), (GAP - 1, 257), (GAP, 259)] {
            expected.extend(std::iter::repeat_n(u32::from(b'g'), raw));
            expected.push(merged);
        }
        assert_eq!(ids, expected);
        assert!(
            scratch.word.symbols.capacity() <= 64,
            "isolated merge neighborhoods retained {} symbol slots",
            scratch.word.symbols.capacity()
        );
    }

    #[test]
    fn seed_neighborhoods_preserve_competing_growth_at_the_cut() {
        let vocab = HashMap::from([
            ("ab", 256),
            ("abg", 257),
            ("abgg", 258),
            ("abggg", 259),
            ("abgggg", 260),
            ("cd", 261),
            ("gcd", 262),
            ("ggcd", 263),
            ("gggcd", 264),
            ("ggggcd", 265),
        ]);
        let bpe = OrdinaryBpe::from_fixture(
            std::array::from_fn(|i| i as u32),
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            [
                "a b", "c d", "ab g", "abg g", "abgg g", "abggg g", "g cd", "g gcd", "g ggcd",
                "g gggcd",
            ]
            .into_iter()
            .map(Ok),
        )
        .unwrap();
        let prefix = "q".repeat(31);
        let mut scratch = Scratch::default();
        for (gap, right) in [(7, 264), (8, 265)] {
            let mut ids = Vec::new();
            let input = format!("{prefix}ab{}cd", "g".repeat(gap));
            bpe.encode_into(&input, &mut ids, &mut scratch).unwrap();
            assert_eq!(ids.len(), prefix.len() + 2);
            assert!(ids[..prefix.len()].iter().all(|&id| id == u32::from(b'q')));
            // At seven gap bytes both sides can reach the middle byte,
            // so the lower-ranked left side gets it. At eight they are disjoint.
            assert_eq!(ids[prefix.len()..], [260, right]);
        }
    }

    #[test]
    fn ranked_piece_rejects_grown_neighbors_and_merges_equal_ranks_leftmost() {
        let vocab = HashMap::from([
            ("a", 97),
            ("b", 98),
            ("c", 99),
            ("bc", 256),
            ("ab", 257),
            ("abc", 258),
            ("abcabc", 259),
            ("abcabcabc", 260),
        ]);
        let bpe = OrdinaryBpe::from_fixture(
            std::array::from_fn(|i| i as u32),
            |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
            ["b c", "a b", "a bc", "abc abc", "abcabc abc"]
                .into_iter()
                .map(Ok),
        )
        .unwrap();
        let mut ids = Vec::new();
        let mut scratch = Scratch::default();
        // "b c" invalidates the queued "a b" without deleting its left symbol.
        // The two "abc abc" candidates then overlap; only the left one leads to ID 260.
        let word = "abcabcabca";
        for len in [word.len(), SHORT_PIECE, SHORT_PIECE + 1] {
            let padding = len - word.len();
            let input = format!("{}{}", "z".repeat(padding), word);
            ids.clear();
            bpe.encode_into(&input, &mut ids, &mut scratch).unwrap();
            assert!(ids[..padding].iter().all(|&id| id == u32::from(b'z')));
            assert_eq!(ids[padding..], [260, 97], "{input}");
        }
    }

    #[test]
    fn ranked_piece_orders_both_new_edges_against_pending_merges() {
        let vocab = HashMap::from([
            ("ab", 256),
            ("xab", 257),
            ("abc", 258),
            ("cy", 259),
            ("bc", 260),
            ("de", 261),
            ("xy", 262),
        ]);
        let cases: [(&str, &str, &[u32]); 2] = [
            ("x ab", "ab c", &[257, 259, 261, 262]),
            (
                "ab c",
                "x ab",
                &[u32::from(b'x'), 258, u32::from(b'y'), 261, 262],
            ),
        ];
        for (first, second, expected) in cases {
            let bpe = OrdinaryBpe::from_fixture(
                std::array::from_fn(|i| i as u32),
                |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
                ["a b", first, "c y", second, "b c", "d e", "x y"]
                    .into_iter()
                    .map(Ok),
            )
            .unwrap();
            let word = "xabcydexy";
            let mut ids = Vec::new();
            let mut scratch = Scratch::default();
            for len in [word.len(), SHORT_PIECE, SHORT_PIECE + 1] {
                let padding = len - word.len();
                let pad = "z".repeat(padding);
                for (input, start) in [
                    (format!("{word}{pad}"), 0),
                    (format!("{pad}{word}"), padding),
                ] {
                    ids.clear();
                    bpe.encode_into(&input, &mut ids, &mut scratch).unwrap();
                    assert_eq!(ids.len(), expected.len() + padding, "{input}");
                    let (prefix, rest) = ids.split_at(start);
                    let (word, suffix) = rest.split_at(expected.len());
                    assert_eq!(word, expected, "{input}: {first} before {second}");
                    assert!(prefix.iter().chain(suffix).all(|&id| id == u32::from(b'z')));
                }
            }
        }
    }

    #[test]
    fn merge_rejects_an_output_wider_than_its_links_can_hold() {
        let part = "a".repeat(1 << 15);
        let output = part.repeat(2);
        let pair = format!("{part} {part}");
        let vocab = HashMap::from([(part.as_str(), 256), (output.as_str(), 257)]);
        let byte_ids = std::array::from_fn(|i| i as u32);
        assert!(matches!(
            OrdinaryBpe::from_fixture(
                byte_ids,
                |p| vocab.get(std::str::from_utf8(p).unwrap()).copied(),
                [Ok(pair.as_str())].into_iter(),
            ),
            Err(CheckpointFailure::InvalidMetadata(message)) if message == "invalid tokenizer merge at rank 0"
        ));
    }

    #[test]
    fn merge_width_counts_decoded_bytes_of_multibyte_spellings() {
        let count = usize::from(u16::MAX) - 2;
        let spelling = "Ġ".repeat(count);
        let raw = " ".repeat(count);
        let build = |right: &str| {
            let pair = format!("{spelling} {right}");
            let output = format!("{raw}{right}");
            let vocab = HashMap::from([
                (raw.as_bytes(), 256),
                (right.as_bytes(), 257),
                (output.as_bytes(), 258),
            ]);
            OrdinaryBpe::from_fixture(
                std::array::from_fn(|i| i as u32),
                |p| vocab.get(p).copied(),
                [Ok(pair.as_str())].into_iter(),
            )
        };
        let bpe = build("aa").unwrap();
        let merge = bpe.ranks.merged_pair(256, 257).unwrap();
        assert_eq!((merge.rank, merge.id), (0, 258));
        assert!(matches!(
            build("aaa"),
            Err(CheckpointFailure::InvalidMetadata(message)) if message == "invalid tokenizer merge at rank 0"
        ));
    }

    #[test]
    fn splits_whitespace_without_losing_higher_priority_matches() {
        let split = QWEN_REGEX.as_ref().unwrap();
        let check = |text, expected: &[&str]| {
            let mut pieces = Vec::new();
            for_each_span(text, split, 0, |piece| {
                pieces.push(piece);
                Ok(())
            })
            .unwrap();
            assert_eq!(pieces, expected);
        };
        check("   's", &["  ", " '", "s"]);
        check("\t\u{202f}文", &["\t", "\u{202f}文"]);
        check(" \n  z", &[" \n", " ", " z"]);
        check("  \r\n \t", &["  \r\n", " \t"]);
        check("  \t1", &["  ", "\t", "1"]);
        check(" \u{202f}", &[" \u{202f}"]);

        let text = format!("{}'s", " ".repeat(1_000_000));
        check(&text, &[&text[..999_999], " '", "s"]);
    }

    #[test]
    fn ascii_split_preserves_regex_boundaries() {
        let split = QWEN_REGEX.as_ref().unwrap();
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        let mut check = |bytes: &[u8]| {
            let input = str::from_utf8(bytes).unwrap();
            expected.clear();
            actual.clear();
            for_each_span(input, split, 0, |piece| {
                expected.push(piece.len());
                Ok(())
            })
            .unwrap();
            for_each_ascii_span(input, |piece| {
                actual.push(piece.len());
                Ok(())
            })
            .unwrap();
            assert_eq!(actual, expected, "{input:?}");
            assert_eq!(actual.iter().sum::<usize>(), input.len());
        };
        // Exhaust combinations of splitting classes and contraction prefixes.
        const ALPHABET: &[u8] = b"ArLVe012'! \t\r\n\x0b\x0c";
        for &a in ALPHABET {
            for &b in ALPHABET {
                for &c in ALPHABET {
                    for &d in ALPHABET {
                        check(&[a, b, c, d]);
                    }
                }
            }
        }
        for byte in 0..=127 {
            check(&[byte, b'a', byte, b'0', byte, b'!', byte, b'\n', byte]);
        }
        // Cross the scalar probe, each lane of a packed word, and its tail.
        for boundary in 1..44 {
            let mut digits = std::array::from_fn::<_, 44, _>(|i| b'0' + (i % 10) as u8);
            let mut letters =
                std::array::from_fn::<_, 44, _>(|i| b"aBcDeFgHiJkLmNoPqRsTuVwXyZ"[i % 26]);
            for byte in 0..=127 {
                digits[boundary] = byte;
                check(&digits);
                letters[boundary] = byte;
                check(&letters);
            }
        }
        // Interrupt packed whitespace with every ASCII byte. Move the
        // preceding CR/LF across the scalar probe, packed lanes and tail.
        let mut whitespace = std::array::from_fn::<_, 44, _>(|i| b" \t\x0b\x0c"[i % 4]);
        check(&whitespace);
        whitespace[41..].copy_from_slice(b"'s!");
        for boundary in 1..41 {
            let (before, at) = (whitespace[boundary - 1], whitespace[boundary]);
            for newline in [b'\r', b'\n'] {
                whitespace[boundary - 1] = newline;
                for byte in 0..=127 {
                    whitespace[boundary] = byte;
                    check(&whitespace);
                }
            }
            whitespace[boundary - 1] = before;
            whitespace[boundary] = at;
        }

        // A punctuation match may absorb CR/LF, but not other whitespace.
        // Interrupt each sub-run in the probe, every packed lane, and the tail.
        for first in [b'#', b' '] {
            let mut punct = std::array::from_fn::<_, 44, _>(|i| b"#_\x00\x7f"[i % 4]);
            punct[0] = first;
            let mut suffix = std::array::from_fn::<_, 44, _>(|i| b"\r\n"[i % 2]);
            suffix[..3].copy_from_slice(&[first, b'#', b'!']);
            check(&punct);
            check(&suffix);
            for i in 3..44 {
                let (p, s) = (punct[i], suffix[i]);
                for byte in 0..=127 {
                    punct[i] = byte;
                    suffix[i] = byte;
                    check(&punct);
                    check(&suffix);
                }
                punct[i] = p;
                suffix[i] = s;
            }
        }
    }

    #[test]
    fn mixed_split_preserves_regex_boundaries() {
        let split = QWEN_REGEX.as_ref().unwrap();
        let mut expected = Vec::new();
        let mut actual = Vec::new();
        let words = "word 's 7 ab\t!\r\n".repeat(256);
        for offset in ASCII_SCAN_BLOCK - 2..=ASCII_SCAN_BLOCK + 2 {
            let edge = &words[..offset];
            for middle in [
                "e\u{301}\u{315}\u{316}abc",
                "q \u{202f}\r\n\u{85}  's",
                "\u{93f}ह!़ह",
                "x٧7Ⅳ32😀\r\n",
                "\u{a0}    ",
            ] {
                for (left, right) in [(edge, edge), ("", edge), (edge, "")] {
                    let input = format!("{left}{middle}{right}");
                    let record = |spans: &mut Vec<usize>, piece: &str| {
                        spans.push(piece.len());
                        Ok(())
                    };
                    expected.clear();
                    actual.clear();
                    for_each_span(&input, split, 0, |piece| record(&mut expected, piece)).unwrap();
                    let prefix = ascii_prefix_len(input.as_bytes());
                    let rest =
                        split_ascii_prefix(&input, prefix, |p| record(&mut actual, p)).unwrap();
                    for_each_span(rest, split, ascii_suffix_len(rest.as_bytes()), |piece| {
                        record(&mut actual, piece)
                    })
                    .unwrap();
                    assert_eq!(actual, expected, "offset {offset}, middle {middle:?}");
                    assert_eq!(actual.iter().sum::<usize>(), input.len());
                }
            }
        }
    }

    #[test]
    fn mixed_structured_text_matches_full_nfc_and_regex() {
        let split = QWEN_REGEX.as_ref().unwrap();
        let mut scratch = String::new();
        for motif in [
            "field12(foo),bar(456);",
            "'Re(x)\r\n7'vE(_);",
            "label\x0b709,",
        ] {
            let ascii = motif.repeat((3 * ASCII_SCAN_BLOCK).div_ceil(motif.len()));
            for offset in 0..motif.len() {
                let ascii = &ascii[offset..];
                for (left, right) in [
                    ("", "e\u{301}文"),
                    ("é", "文"),
                    ("\u{344}", "e\u{301}文"),
                    ("e\u{301}", ""),
                ] {
                    let input = format!("{left}{ascii}{right}");
                    let normalized: String = input.nfc().map(|(c, _)| c).collect();
                    let mut reference = Vec::new();
                    for_each_span(&normalized, split, 0, |piece| {
                        reference.push(piece);
                        Ok(())
                    })
                    .unwrap();
                    let mut expected = reference.into_iter();
                    let mut emit = |piece: &str| {
                        assert_eq!(expected.next(), Some(piece), "{motif:?} at {offset}");
                        Ok(())
                    };
                    let prefix = ascii_prefix_len(input.as_bytes());
                    let rest = split_ascii_prefix(&input, prefix, &mut emit).unwrap();
                    let prefix = prefix - (input.len() - rest.len());
                    for_each_mixed_span(rest, prefix, split, &mut scratch, emit).unwrap();
                    assert!(expected.next().is_none());
                }
            }
        }
    }

    #[test]
    fn batches_ascii_digits_without_merging_across_numbers() {
        let byte_ids = std::array::from_fn(|i| u32::from((i as u8).wrapping_add(1)));
        let vocab = HashMap::from([
            (b"70".as_slice(), 256),
            ("٧".as_bytes(), 257),
            ("٧٧".as_bytes(), 258),
        ]);
        let bpe = OrdinaryBpe::from_fixture(
            byte_ids,
            |bytes| vocab.get(bytes).copied(),
            ["7 0", "Ù §", "Ù§ Ù§"].into_iter().map(Ok),
        )
        .unwrap();

        let digits = "70".repeat(8_192);
        let text = format!(" {digits}٧٧70");
        let mut spans = Vec::new();
        for_each_span(&text, bpe.split, 0, |span| {
            spans.push(span);
            Ok(())
        })
        .unwrap();
        assert_eq!(spans, [" ", digits.as_str(), "٧", "٧", "70"]);

        let mut ids = vec![u32::MAX];
        bpe.encode_into(&text, &mut ids, &mut Scratch::default())
            .unwrap();
        let mut expected = vec![u32::MAX, byte_ids[b' ' as usize]];
        expected.extend(digits.bytes().map(|byte| byte_ids[usize::from(byte)]));
        expected.extend([257, 257, byte_ids[b'7' as usize], byte_ids[b'0' as usize]]);
        assert_eq!(ids, expected);
    }
}

#[derive(Default)]
pub(super) struct Scratch {
    normalized: String,
    word: Word,
}

struct Symbol {
    id: u32,
    // Positions remain usize; only distances between adjacent starts are
    // narrow. Width zero marks deleted symbols; previous_width zero marks
    // the left edge of the span.
    previous_width: u16,
    width: u16,
}

#[derive(Eq, Ord, PartialEq, PartialOrd)]
struct QueuedMerge {
    // A rank names a single concatenation, so its ID and width are constant.
    // Ordering by this key and then by position is ordering by rank then position.
    key: u64,
    left: usize,
}

impl QueuedMerge {
    fn new(left: usize, merge: Merge, width: u16) -> Self {
        Self {
            key: (u64::from(merge.rank) << (u16::BITS + FIELD_BITS))
                | (u64::from(merge.id) << u16::BITS)
                | u64::from(width),
            left,
        }
    }

    fn width(&self) -> u16 {
        self.key as u16
    }

    fn id(&self) -> u32 {
        ((self.key >> u16::BITS) & FIELD_MASK) as u32
    }
}

#[derive(Default)]
struct Word {
    symbols: Vec<Symbol>,
    // Lowest merge rank first, then the leftmost occurrence of that pair.
    queue: BinaryHeap<Reverse<QueuedMerge>>,
}

const SHORT_PIECE: usize = 16;

#[derive(Clone, Copy)]
struct ShortSymbol {
    id: u32,
    next: Merge,
}

fn merge_short(bytes: &[u8], bpe: &OrdinaryBpe, ids: &mut Vec<u32>) -> Result<(), TryReserveError> {
    match *bytes {
        [] => return Ok(()),
        [byte] => {
            ids.try_reserve(1)?;
            ids.push(u32::from(bpe.byte_id(byte)));
            return Ok(());
        }
        [left, right] => {
            if let Some(merge) = bpe.ranks.byte_pair(left, right) {
                ids.try_reserve(1)?;
                ids.push(merge.id);
            } else {
                ids.try_reserve(2)?;
                ids.extend_from_slice(&[
                    u32::from(bpe.byte_id(left)),
                    u32::from(bpe.byte_id(right)),
                ]);
            }
            return Ok(());
        }
        [a, b, c] => {
            let ab = bpe.ranks.byte_pair(a, b).unwrap_or(Merge::MISSING);
            let bc = bpe.ranks.byte_pair(b, c).unwrap_or(Merge::MISSING);
            if ab.rank == Merge::MISSING.rank && bc.rank == Merge::MISSING.rank {
                ids.try_reserve(3)?;
                ids.extend([a, b, c].map(|byte| u32::from(bpe.byte_id(byte))));
                return Ok(());
            }
            // The lower rank wins, with the left pair first on ties. Only
            // one adjacent pair can remain after that merge.
            let [left, right] = if ab.rank <= bc.rank {
                [ab.id, u32::from(bpe.byte_id(c))]
            } else {
                [u32::from(bpe.byte_id(a)), bc.id]
            };
            return finish_short_pair([left, right], &bpe.ranks, ids);
        }
        [a, b, c, d] => return merge_four([a, b, c, d], bpe, ids),
        _ => {}
    }

    let first = bytes
        .array_windows::<2>()
        .enumerate()
        .find_map(|(i, &[left, right])| Some((i, bpe.ranks.byte_pair(left, right)?)));
    let Some((first, mut best)) = first else {
        ids.try_reserve(bytes.len())?;
        ids.extend(bytes.iter().map(|&byte| u32::from(bpe.byte_id(byte))));
        return Ok(());
    };

    // At most fifteen adjacent pairs: quadratic rank scanning stays bounded.
    // Only the two new neighbors need another lookup after each merge.
    let mut symbols = [ShortSymbol {
        id: 0,
        next: Merge::MISSING,
    }; SHORT_PIECE];
    let mut len = bytes.len();
    for (symbol, &byte) in symbols.iter_mut().zip(bytes) {
        symbol.id = u32::from(bpe.byte_id(byte));
    }
    let refresh = |symbols: &mut [ShortSymbol], left: usize| {
        symbols[left].next = symbols.get(left + 1).map_or(Merge::MISSING, |right| {
            bpe.ranks
                .merged_pair(symbols[left].id, right.id)
                .unwrap_or(Merge::MISSING)
        });
    };
    let mut left = first;
    symbols[first].next = best;
    for i in first + 1..len - 1 {
        symbols[i].next = bpe
            .ranks
            .byte_pair(bytes[i], bytes[i + 1])
            .unwrap_or(Merge::MISSING);
        if symbols[i].next.rank < best.rank {
            (left, best) = (i, symbols[i].next);
        }
    }
    while best.rank != Merge::MISSING.rank {
        symbols[left].id = best.id;
        symbols.copy_within(left + 2..len, left + 1);
        len -= 1;
        refresh(&mut symbols[..len], left);
        if left > 0 {
            refresh(&mut symbols[..len], left - 1);
        }
        best = Merge::MISSING;
        for (i, symbol) in symbols[..len - 1].iter().enumerate() {
            // Strict comparison keeps the leftmost occurrence of equal ranks.
            if symbol.next.rank < best.rank {
                (left, best) = (i, symbol.next);
            }
        }
    }
    ids.try_reserve(len)?;
    ids.extend(symbols[..len].iter().map(|symbol| symbol.id));
    Ok(())
}

#[inline]
fn merge_four(
    bytes: [u8; 4],
    bpe: &OrdinaryBpe,
    ids: &mut Vec<u32>,
) -> Result<(), TryReserveError> {
    let [a, b, c, d] = bytes;
    let byte_pair = |x, y| bpe.ranks.byte_pair(x, y).unwrap_or(Merge::MISSING);
    let ab = byte_pair(a, b);
    let bc = byte_pair(b, c);
    let cd = byte_pair(c, d);
    let id = |byte| u32::from(bpe.byte_id(byte));
    let pair = |x, y| bpe.ranks.merged_pair(x, y).unwrap_or(Merge::MISSING);
    // Resolve the leftmost minimum. An outer merge leaves the opposite
    // byte pair unchanged; only look up edges touching the new symbol.
    let ([x, y, z], xy, yz) = if ab.rank <= bc.rank.min(cd.rank) {
        if ab.rank == Merge::MISSING.rank {
            ids.try_reserve(4)?;
            ids.extend_from_slice(&bytes.map(id));
            return Ok(());
        }
        let y = id(c);
        ([ab.id, y, id(d)], pair(ab.id, y), cd)
    } else if bc.rank <= cd.rank {
        let (x, z) = (id(a), id(d));
        ([x, bc.id, z], pair(x, bc.id), pair(bc.id, z))
    } else {
        let y = id(b);
        ([id(a), y, cd.id], ab, pair(y, cd.id))
    };
    let last = if xy.rank <= yz.rank {
        if xy.rank == Merge::MISSING.rank {
            ids.try_reserve(3)?;
            ids.extend_from_slice(&[x, y, z]);
            return Ok(());
        }
        [xy.id, z]
    } else {
        [x, yz.id]
    };
    finish_short_pair(last, &bpe.ranks, ids)
}

#[inline]
fn finish_short_pair(
    pair: [u32; 2],
    ranks: &Ranks,
    ids: &mut Vec<u32>,
) -> Result<(), TryReserveError> {
    if let Some(merged) = ranks.merged_pair(pair[0], pair[1]) {
        ids.try_reserve(1)?;
        ids.push(merged.id);
    } else {
        ids.try_reserve(2)?;
        ids.extend_from_slice(&pair);
    }
    Ok(())
}

fn repeated_byte(bytes: &[u8]) -> Option<u8> {
    let (blocks, tail) = bytes.as_chunks::<32>();
    let byte = blocks.first()?[0];
    let expected = [byte; 32];
    (blocks.iter().all(|block| *block == expected) && tail.iter().all(|&b| b == byte))
        .then_some(byte)
}

impl Word {
    fn merge(
        &mut self,
        bytes: &[u8],
        bpe: &OrdinaryBpe,
        ids: &mut Vec<u32>,
    ) -> Result<(), TryReserveError> {
        if bytes.len() <= SHORT_PIECE {
            merge_short(bytes, bpe, ids)
        } else if let Some(byte) = repeated_byte(bytes)
            && Self::merge_uniform(byte, bytes.len(), bpe, ids)?
        {
            Ok(())
        } else {
            self.merge_large(bytes, bpe, ids)
        }
    }

    // Compress a prefix of identical tokens into a count. Each doubling
    // can leave at most one smaller token at the head of the suffix.
    fn merge_uniform(
        byte: u8,
        mut copies: usize,
        bpe: &OrdinaryBpe,
        ids: &mut Vec<u32>,
    ) -> Result<bool, TryReserveError> {
        enum Pair {
            Prefix,
            Boundary,
            Suffix(usize),
        }

        let lookup = |left, right| {
            if is_byte_pair(left, right) {
                bpe.ranks.byte_pair(byte, byte)
            } else {
                bpe.ranks.merged_pair(left, right)
            }
        };
        let mut token = u32::from(bpe.byte_id(byte));
        // A merged token fits u16 bytes, so there can be fewer than
        // u16::BITS doublings, regardless of the input length.
        let mut suffix = [0; u16::BITS as usize];
        let mut len = 0;
        loop {
            let mut best = Merge::MISSING;
            let mut pair = Pair::Prefix;
            if copies >= 2
                && let Some(merge) = lookup(token, token)
            {
                best = merge;
            }
            if copies != 0
                && len != 0
                && let Some(merge) = lookup(token, suffix[0])
                && merge.rank < best.rank
            {
                (best, pair) = (merge, Pair::Boundary);
            }
            for (i, &[left, right]) in suffix[..len].array_windows::<2>().enumerate() {
                if let Some(merge) = lookup(left, right)
                    && merge.rank < best.rank
                {
                    (best, pair) = (merge, Pair::Suffix(i));
                }
            }
            if best.rank == Merge::MISSING.rank {
                ids.try_reserve(copies + len)?;
                ids.extend(std::iter::repeat_n(token, copies));
                ids.extend_from_slice(&suffix[..len]);
                return Ok(true);
            }

            match pair {
                Pair::Prefix => {
                    // A wave produces U...U T...T. Before its last pair,
                    // new U-T and U-U edges could preempt the wave. On a
                    // dictionary with such ranks, resume with the full heap
                    // from the original bytes; no IDs have been emitted.
                    let preempts =
                        |right| lookup(best.id, right).is_some_and(|merge| merge.rank < best.rank);
                    if (copies >= 4 && preempts(token)) || (copies >= 6 && preempts(best.id)) {
                        return Ok(false);
                    }
                    if copies % 2 != 0 {
                        suffix.copy_within(..len, 1);
                        suffix[0] = token;
                        len += 1;
                    }
                    copies /= 2;
                    token = best.id;
                }
                Pair::Boundary => {
                    copies -= 1;
                    suffix[0] = best.id;
                }
                Pair::Suffix(i) => {
                    suffix[i] = best.id;
                    suffix.copy_within(i + 2..len, i + 1);
                    len -= 1;
                }
            }
        }
    }

    fn merge_single_seed(
        bytes: &[u8],
        mut start: usize,
        mut id: u32,
        bpe: &OrdinaryBpe,
        ids: &mut Vec<u32>,
    ) -> Result<(), TryReserveError> {
        let mut end = start + 2;
        // All other pairs of unmerged bytes were misses. Only the two
        // edges of this growing symbol can ever become candidates.
        loop {
            let left = start.checked_sub(1).and_then(|pos| {
                bpe.ranks
                    .merged_pair(u32::from(bpe.byte_id(bytes[pos])), id)
            });
            let right = bytes
                .get(end)
                .and_then(|&byte| bpe.ranks.merged_pair(id, u32::from(bpe.byte_id(byte))));
            match (left, right) {
                (Some(left), right) if right.is_none_or(|right| left.rank <= right.rank) => {
                    id = left.id;
                    start -= 1;
                }
                (_, Some(right)) => {
                    id = right.id;
                    end += 1;
                }
                _ => break,
            }
        }
        ids.try_reserve(bytes.len() - (end - start) + 1)?;
        let byte_id = |&byte| u32::from(bpe.byte_id(byte));
        ids.extend(bytes[..start].iter().map(byte_id));
        ids.push(id);
        ids.extend(bytes[end..].iter().map(byte_id));
        Ok(())
    }

    fn merge_large(
        &mut self,
        bytes: &[u8],
        bpe: &OrdinaryBpe,
        ids: &mut Vec<u32>,
    ) -> Result<(), TryReserveError> {
        // A failed reservation may leave entries from the previous piece.
        self.queue.clear();
        let ranks = &bpe.ranks;
        // Each slot is a u16, so a fixed-size view needs no per-pair bounds check.
        let table = ranks
            .bytes
            .first_chunk::<{ BYTE_IDS * BYTE_IDS }>()
            .unwrap();
        let mut pairs = bytes
            .array_windows::<2>()
            .enumerate()
            .filter_map(|(left, &[a, b])| {
                let pair = table[raw_byte_pair_slot(a, b)].available()?;
                Some((left, pair))
            });
        let max_width = usize::from(bpe.max_merge_width);
        let reach = max_width - 2;
        let join_gap = max_width + reach;
        let mut next = pairs.next();
        let mut emitted = 0;
        while let Some((first, merge)) = next {
            next = pairs.next();
            if next.is_none_or(|(left, _)| left - first >= join_gap) {
                let end = if next.is_none() {
                    bytes.len()
                } else {
                    first + max_width
                };
                Self::merge_single_seed(&bytes[emitted..end], first - emitted, merge.id, bpe, ids)?;
                emitted = end;
                continue;
            }

            // Every merged symbol contains an initial byte pair. A result
            // covering one at p..p+2 fits in [p-reach, p+max_width), so
            // disjoint neighborhoods cannot affect each other's rank order.
            let start = first.saturating_sub(reach);
            let mut seeds = std::mem::take(&mut self.queue).into_vec();
            let mut seed = (first, merge);
            let last = loop {
                let (left, candidate) = seed;
                if let Err(error) = seeds.try_reserve(1) {
                    seeds.clear();
                    self.queue = BinaryHeap::from(seeds);
                    return Err(error);
                }
                seeds.push(Reverse(QueuedMerge::new(left - start, candidate, 2)));
                let Some(adjacent) = next.filter(|&(at, _)| at - left < join_gap) else {
                    break left;
                };
                seed = adjacent;
                next = pairs.next();
            };
            let end = (last + max_width).min(bytes.len());
            // Reuse the allocation and heapify in linear time.
            self.queue = BinaryHeap::from(seeds);
            self.merge_seeded(&bytes[emitted..end], start - emitted, bpe, ids)?;
            emitted = end;
        }
        let tail = &bytes[emitted..];
        ids.try_reserve(tail.len())?;
        ids.extend(tail.iter().map(|&byte| u32::from(bpe.byte_id(byte))));
        Ok(())
    }

    fn merge_seeded(
        &mut self,
        bytes: &[u8],
        skip: usize,
        bpe: &OrdinaryBpe,
        ids: &mut Vec<u32>,
    ) -> Result<(), TryReserveError> {
        let (raw_prefix, bytes) = bytes.split_at(skip);

        self.symbols.clear();
        self.symbols.try_reserve(bytes.len())?;
        self.symbols
            .extend(bytes.iter().enumerate().map(|(index, &byte)| Symbol {
                id: u32::from(bpe.byte_id(byte)),
                previous_width: (index != 0) as u16,
                width: 1,
            }));
        let mut len = bytes.len();
        loop {
            let Some(mut root) = self.queue.peek_mut() else {
                break;
            };
            let merge = &root.0;
            let left = merge.left;
            let width = merge.width();
            let left_width = self.symbols[left].width;
            // A live pair can only grow. If the left symbol was not deleted and
            // its current pair covers the same span, both symbols are unchanged.
            if left_width == 0 || left_width >= width {
                PeekMut::pop(root);
                continue;
            }
            let right = left + usize::from(left_width);
            // right is inside the queued span, which was inside the input.
            if self.symbols[right].width != width - left_width {
                PeekMut::pop(root);
                continue;
            }
            let previous_width = usize::from(self.symbols[left].previous_width);
            let previous = if previous_width == 0 {
                NONE
            } else {
                left - previous_width
            };
            self.symbols[left].id = merge.id();
            self.symbols[left].width = width;
            self.symbols[right].width = 0;
            len -= 1;
            if let Some(next) = self.symbols.get_mut(left + usize::from(width)) {
                next.previous_width = width;
            }
            // Reuse the consumed root for the better new edge. Only a
            // second edge needs a separate insertion.
            let before = Self::candidate(&self.symbols, previous, bpe);
            let after = Self::candidate(&self.symbols, left, bpe);
            let (replacement, extra) = match (before, after) {
                (None, None) => {
                    PeekMut::pop(root);
                    continue;
                }
                (Some(edge), None) | (None, Some(edge)) => (edge, None),
                (Some(a), Some(b)) if a <= b => (a, Some(b)),
                (Some(a), Some(b)) => (b, Some(a)),
            };
            *root = Reverse(replacement);
            drop(root);
            if let Some(edge) = extra {
                self.queue.try_reserve(1)?;
                self.queue.push(Reverse(edge));
            }
        }
        ids.try_reserve(raw_prefix.len() + len)?;
        ids.extend(raw_prefix.iter().map(|&byte| u32::from(bpe.byte_id(byte))));
        let mut index = 0;
        while let Some(symbol) = self.symbols.get(index) {
            ids.push(symbol.id);
            index += usize::from(symbol.width);
        }
        Ok(())
    }

    fn candidate(symbols: &[Symbol], left: usize, bpe: &OrdinaryBpe) -> Option<QueuedMerge> {
        let symbol = symbols.get(left)?;
        if symbol.width == 0 {
            return None;
        }
        let right = symbols.get(left + usize::from(symbol.width))?;
        let merge = bpe.ranks.merged_pair(symbol.id, right.id)?;
        // A loaded merge's exact concatenation fits a u16.
        Some(QueuedMerge::new(left, merge, symbol.width + right.width))
    }
}
