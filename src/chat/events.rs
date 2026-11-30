use std::iter::FusedIterator;

use super::Thinking;
use crate::session::is_eos;
use crate::text::is_hidden_control;
use crate::{ORDINARY_VOCAB_SIZE, Stop, TOOL_CALL_END_ID, TOOL_CALL_START_ID, VOCAB_SIZE};

const THINK_START: u32 = 248_068;
const THINK_END: u32 = 248_069;

/// A contiguous range of sampled tokens, borrowed without decoding or copying.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssistantEvent<'a> {
    /// Visible text tokens. Hidden control IDs remain in the span;
    /// use [`crate::DecodeMode::SkipSpecial`] to hide them when decoding.
    Text(&'a [u32]),
    /// Tokens inside a reasoning block, without the thinking markers.
    Reasoning(&'a [u32]),
    /// Raw tokens between the tool delimiters, excluding the delimiters.
    /// This establishes framing only, not valid arguments or permission to execute.
    ToolCall(&'a [u32]),
}

/// Why a sampled turn can't be interpreted as a complete framed response.
#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum AssistantTurnError {
    /// The caller must accumulate more samples or abandon the truncated turn.
    #[error("assistant turn did not reach EOS (stop: {0:?})")]
    Incomplete(Stop),
    #[error("an EOS stop must include the sampled terminal EOS token")]
    MissingEos,
    #[error("assistant turn contains an early EOS at token {0}")]
    EarlyEos(usize),
    #[error("invalid token ID {id} at assistant token {index}")]
    InvalidToken { index: usize, id: u32 },
    #[error("unexpected chat marker {id} at assistant token {index}")]
    UnexpectedMarker { index: usize, id: u32 },
    #[error("assistant tool call at token {0} has no payload")]
    EmptyCall(usize),
    #[error("assistant tool call at token {0} has no closing marker")]
    UnclosedCall(usize),
    #[error("assistant reasoning block has no closing marker")]
    UnclosedReasoning,
    /// The number of consumed tokens would exceed the range of `usize`.
    #[error("assistant token position overflow")]
    PositionOverflow,
}

/// Provisional spans from sampled IDs. Tool markup is not a dispatchable call.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AssistantPreview<'a> {
    /// Visible text tokens. Decode with [`crate::DecodeMode::SkipSpecial`]
    /// to hide control IDs that remain in the span.
    Text(&'a [u32]),
    /// Reasoning tokens, excluding the thinking delimiters.
    Reasoning(&'a [u32]),
    /// Tool body tokens, excluding the tool delimiters. The turn may still fail.
    ToolMarkup(&'a [u32]),
    /// An explicit delimiter changed sections. Flush any pending text decoder
    /// here, even when the section being skipped is empty.
    Boundary,
}

/// Incremental framing of sampled IDs, without allocation or token storage.
///
/// Preview is independent of the generation backend and never authorizes tool
/// dispatch. Use [`AssistantEvents::new`] on the retained complete turn for that.
#[derive(Debug)]
pub struct AssistantStream {
    scanner: Scanner,
    terminal: Result<Option<usize>, AssistantTurnError>,
}

impl AssistantStream {
    /// Start with the thinking mode used to render the assistant prompt.
    pub fn new(thinking: Thinking) -> Self {
        Self {
            scanner: Scanner::new(thinking),
            terminal: Ok(None),
        }
    }

    /// Consume at most one event from a batch, leaving the unconsumed suffix.
    ///
    /// Payloads are nonempty maximal runs borrowed from this batch, without
    /// structural delimiters or EOS. Drain each batch in order until `None`;
    /// an empty batch does not end the turn. After an error, even empty batches
    /// return that same error. Indices count from the start of the turn.
    pub fn advance<'a>(
        &mut self,
        remaining: &mut &'a [u32],
    ) -> Result<Option<AssistantPreview<'a>>, AssistantTurnError> {
        use AssistantTurnError as E;

        let result = match self.terminal? {
            Some(index) if !remaining.is_empty() => Err(E::EarlyEos(index)),
            Some(_) => Ok(None),
            None => match self.scanner.advance(remaining) {
                Ok(Some(Scanned::Preview(event))) => Ok(Some(event)),
                Ok(Some(Scanned::Eos(index))) => {
                    if remaining.is_empty() {
                        self.terminal = Ok(Some(index));
                        Ok(None)
                    } else {
                        Err(E::EarlyEos(index))
                    }
                }
                Ok(None) => Ok(None),
                Err(error) => Err(error),
            },
        };
        if let Err(error) = result {
            self.terminal = Err(error);
        }
        result
    }

    /// Check the actual terminal stop after draining all batches.
    ///
    /// Non-EOS stops are incomplete even after a closed call. This checks only
    /// the preview stream; it does not validate a retained slice for dispatch.
    pub fn finish(self, stop: Stop) -> Result<(), AssistantTurnError> {
        use AssistantTurnError as E;

        if stop != Stop::EndOfSequence {
            return Err(E::Incomplete(stop));
        }
        self.terminal?.ok_or(E::MissingEos)?;
        self.scanner.finish()
    }
}

#[derive(Clone, Copy, Debug)]
enum Section {
    Text,
    Reasoning,
    Tool { open: usize },
}

#[derive(PartialEq)]
enum Token {
    Payload,
    OpenReasoning,
    OpenCall,
    Close,
    Eos,
    Invalid,
    Unexpected,
}

impl Section {
    fn special(self, id: u32) -> Token {
        if id >= VOCAB_SIZE as u32 {
            return Token::Invalid;
        }
        if is_eos(id) {
            return Token::Eos;
        }
        match (self, id) {
            (Self::Text, THINK_START) => Token::OpenReasoning,
            (Self::Text, TOOL_CALL_START_ID) => Token::OpenCall,
            (Self::Reasoning, THINK_END) | (Self::Tool { .. }, TOOL_CALL_END_ID) => Token::Close,
            (Self::Reasoning, TOOL_CALL_START_ID | TOOL_CALL_END_ID) => Token::Payload,
            (_, THINK_START | THINK_END | TOOL_CALL_START_ID | TOOL_CALL_END_ID) => {
                Token::Unexpected
            }
            (Self::Tool { .. }, _) if is_hidden_control(id) => Token::Unexpected,
            _ => Token::Payload,
        }
    }
}

enum Scanned<'a> {
    Preview(AssistantPreview<'a>),
    Eos(usize),
}

#[derive(Debug)]
struct Scanner {
    section: Section,
    position: usize,
}

impl Scanner {
    fn new(thinking: Thinking) -> Self {
        Self {
            section: match thinking {
                Thinking::Disabled => Section::Text,
                Thinking::Enabled => Section::Reasoning,
            },
            position: 0,
        }
    }

    fn advance<'a>(
        &mut self,
        remaining: &mut &'a [u32],
    ) -> Result<Option<Scanned<'a>>, AssistantTurnError> {
        if remaining.is_empty() {
            return Ok(None);
        }
        for (len, &id) in remaining.iter().enumerate() {
            if id < ORDINARY_VOCAB_SIZE as u32 {
                continue;
            }
            let token = self.section.special(id);
            if token != Token::Payload {
                return if len == 0 {
                    self.control(remaining, id, token).map(Some)
                } else {
                    self.payload(remaining, len).map(Some)
                };
            }
        }
        self.payload(remaining, remaining.len()).map(Some)
    }

    fn consume<'a>(
        &mut self,
        remaining: &mut &'a [u32],
        len: usize,
    ) -> Result<&'a [u32], AssistantTurnError> {
        self.position = self
            .position
            .checked_add(len)
            .ok_or(AssistantTurnError::PositionOverflow)?;
        let (span, tail) = remaining.split_at(len);
        *remaining = tail;
        Ok(span)
    }

    fn payload<'a>(
        &mut self,
        remaining: &mut &'a [u32],
        len: usize,
    ) -> Result<Scanned<'a>, AssistantTurnError> {
        let span = self.consume(remaining, len)?;
        Ok(Scanned::Preview(match self.section {
            Section::Text => AssistantPreview::Text(span),
            Section::Reasoning => AssistantPreview::Reasoning(span),
            Section::Tool { .. } => AssistantPreview::ToolMarkup(span),
        }))
    }

    fn control<'a>(
        &mut self,
        remaining: &mut &'a [u32],
        id: u32,
        token: Token,
    ) -> Result<Scanned<'a>, AssistantTurnError> {
        use AssistantTurnError as E;

        let index = self.position;
        let section = match token {
            Token::OpenReasoning => Section::Reasoning,
            Token::OpenCall => Section::Tool { open: index },
            Token::Close => {
                if let Section::Tool { open } = self.section
                    && index - open == 1
                {
                    return Err(E::EmptyCall(open));
                }
                Section::Text
            }
            Token::Eos => {
                self.consume(remaining, 1)?;
                return Ok(Scanned::Eos(index));
            }
            Token::Invalid => return Err(E::InvalidToken { index, id }),
            Token::Unexpected => return Err(E::UnexpectedMarker { index, id }),
            Token::Payload => unreachable!("payload tokens are scanned separately"),
        };
        self.consume(remaining, 1)?;
        self.section = section;
        Ok(Scanned::Preview(AssistantPreview::Boundary))
    }

    fn finish(self) -> Result<(), AssistantTurnError> {
        match self.section {
            Section::Text => Ok(()),
            Section::Reasoning => Err(AssistantTurnError::UnclosedReasoning),
            Section::Tool { open } => Err(AssistantTurnError::UnclosedCall(open)),
        }
    }
}

/// Events from a complete, validated assistant turn. No tokenizer, heap allocation,
/// or UTF-8 conversion is required. Events never include terminal EOS.
#[derive(Debug)]
pub struct AssistantEvents<'a> {
    remaining: &'a [u32],
    replay: Option<Scanner>,
}

impl<'a> AssistantEvents<'a> {
    /// Validate one turn before making any events available. Pass only sampled IDs,
    /// including the final EOS, and the stop from the last generation call.
    /// `thinking` matches the prompt: `Enabled` means `<think>` was already placed
    /// before the generated IDs. Explicit reasoning blocks are recognized by ID too.
    ///
    /// `OutputFull` can mean more batches follow; retain the earlier samples and
    /// call this only once the turn is complete. A closed call in a truncated turn
    /// never becomes an event. Calls inside reasoning remain reasoning, not calls.
    /// Validation scans the entire slice so malformed later framing cannot expose
    /// an earlier call. This takes O(n) time and O(1) auxiliary space.
    pub fn new(ids: &'a [u32], stop: Stop, thinking: Thinking) -> Result<Self, AssistantTurnError> {
        use AssistantTurnError as E;

        if stop != Stop::EndOfSequence {
            return Err(E::Incomplete(stop));
        }
        let Some((&eos, remaining)) = ids.split_last() else {
            return Err(E::MissingEos);
        };
        if !is_eos(eos) {
            return Err(E::MissingEos);
        }
        let mut scanner = Scanner::new(thinking);
        let mut unchecked = ids;
        let mut has_markers = false;
        loop {
            match scanner.advance(&mut unchecked)? {
                Some(Scanned::Preview(AssistantPreview::Boundary)) => has_markers = true,
                Some(Scanned::Preview(_)) => {}
                Some(Scanned::Eos(index)) if !unchecked.is_empty() => {
                    return Err(E::EarlyEos(index));
                }
                Some(Scanned::Eos(_)) => break,
                None => unreachable!("terminal EOS was checked"),
            }
        }
        scanner.finish()?;
        Ok(Self {
            remaining,
            replay: has_markers.then(|| Scanner::new(thinking)),
        })
    }
}

impl<'a> Iterator for AssistantEvents<'a> {
    type Item = AssistantEvent<'a>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining.is_empty() {
            return None;
        }
        let Some(scanner) = &mut self.replay else {
            return Some(AssistantEvent::Text(std::mem::take(&mut self.remaining)));
        };
        loop {
            match scanner
                .advance(&mut self.remaining)
                .expect("validated turn")?
            {
                Scanned::Preview(AssistantPreview::Boundary) => {}
                Scanned::Preview(AssistantPreview::Text(ids)) => {
                    return Some(AssistantEvent::Text(ids));
                }
                Scanned::Preview(AssistantPreview::Reasoning(ids)) => {
                    return Some(AssistantEvent::Reasoning(ids));
                }
                Scanned::Preview(AssistantPreview::ToolMarkup(ids)) => {
                    return Some(AssistantEvent::ToolCall(ids));
                }
                Scanned::Eos(_) => unreachable!("terminal EOS excluded from replay"),
            }
        }
    }
}

impl FusedIterator for AssistantEvents<'_> {}

#[cfg(test)]
mod tests {
    use super::*;
    use AssistantEvent::{Reasoning, Text, ToolCall};
    use AssistantPreview as P;
    use AssistantTurnError as E;

    const EOS: u32 = 248_046;
    const OPEN: u32 = TOOL_CALL_START_ID;
    const CLOSE: u32 = TOOL_CALL_END_ID;

    #[test]
    fn events_borrow_ordered_spans_and_distinguish_reasoning_from_calls() {
        let ids = [
            OPEN, 3, CLOSE, THINK_END, 4, OPEN, 5, CLOSE, OPEN, 6, CLOSE, 7, EOS,
        ];
        let mut events =
            AssistantEvents::new(&ids, Stop::EndOfSequence, Thinking::Enabled).unwrap();
        for expected in [
            Reasoning(&ids[..3]),
            Text(&ids[4..5]),
            ToolCall(&ids[6..7]),
            ToolCall(&ids[9..10]),
            Text(&ids[11..12]),
        ] {
            let event = events.next().unwrap();
            assert_eq!(event, expected);
            let span = |event| match event {
                Reasoning(ids) | Text(ids) | ToolCall(ids) => ids,
            };
            assert!(std::ptr::eq(span(event), span(expected)));
        }
        assert_eq!(events.next(), None);
        assert_eq!(events.next(), None);
    }

    #[test]
    fn plain_text_with_literal_marker_bytes_and_terminal_tokens() {
        let ids = b"<tool_call>literal</tool_call>".map(u32::from);
        let mut turn = vec![248_045];
        turn.extend(ids);
        for eos in [248_044, EOS] {
            turn.push(eos);
            let mut events =
                AssistantEvents::new(&turn, Stop::EndOfSequence, Thinking::Disabled).unwrap();
            assert_eq!(events.next(), Some(Text(&turn[..turn.len() - 1])));
            assert_eq!(events.next(), None);
            let mut remaining = turn.as_slice();
            let mut stream = AssistantStream::new(Thinking::Disabled);
            assert_eq!(
                stream.advance(&mut remaining),
                Ok(Some(P::Text(&turn[..turn.len() - 1])))
            );
            assert!(std::ptr::eq(remaining, &turn[turn.len() - 1..]));
            assert_eq!(stream.advance(&mut remaining), Ok(None));
            assert!(remaining.is_empty());
            assert_eq!(stream.finish(Stop::EndOfSequence), Ok(()));
            turn.pop();
        }
        let empty = [THINK_START, THINK_END, EOS];
        assert_eq!(
            AssistantEvents::new(&empty, Stop::EndOfSequence, Thinking::Disabled)
                .unwrap()
                .next(),
            None
        );
    }

    #[test]
    fn incomplete_or_malformed_turns_do_not_expose_even_an_earlier_closed_call() {
        let framed = [OPEN, 2, CLOSE];
        for stop in [Stop::OutputFull, Stop::ContextFull] {
            assert_eq!(
                AssistantEvents::new(&framed, stop, Thinking::Disabled).unwrap_err(),
                E::Incomplete(stop)
            );
            let mut stream = AssistantStream::new(Thinking::Disabled);
            let mut remaining = framed.as_slice();
            assert_eq!(stream.advance(&mut remaining), Ok(Some(P::Boundary)));
            assert_eq!(
                stream.advance(&mut remaining),
                Ok(Some(P::ToolMarkup(&[2])))
            );
            assert_eq!(stream.advance(&mut remaining), Ok(Some(P::Boundary)));
            assert_eq!(stream.advance(&mut remaining), Ok(None));
            assert_eq!(stream.finish(stop), Err(E::Incomplete(stop)));
        }
        for (tail, expected) in [
            (&[][..], E::MissingEos),
            (
                &[CLOSE, EOS][..],
                E::UnexpectedMarker {
                    index: 3,
                    id: CLOSE,
                },
            ),
            (
                &[OPEN, OPEN, EOS],
                E::UnexpectedMarker { index: 4, id: OPEN },
            ),
            (
                &[OPEN, 248_045, CLOSE, EOS],
                E::UnexpectedMarker {
                    index: 4,
                    id: 248_045,
                },
            ),
            (
                &[OPEN, THINK_END, EOS],
                E::UnexpectedMarker {
                    index: 4,
                    id: THINK_END,
                },
            ),
            (
                &[THINK_START, THINK_START, EOS],
                E::UnexpectedMarker {
                    index: 4,
                    id: THINK_START,
                },
            ),
            (&[OPEN, CLOSE, EOS], E::EmptyCall(3)),
            (&[OPEN, EOS], E::UnclosedCall(3)),
            (&[THINK_START, 4, EOS], E::UnclosedReasoning),
            (&[EOS, 2, EOS], E::EarlyEos(3)),
            (
                &[u32::MAX, EOS],
                E::InvalidToken {
                    index: 3,
                    id: u32::MAX,
                },
            ),
        ] {
            let ids = [framed.as_slice(), tail].concat();
            assert_eq!(
                AssistantEvents::new(&ids, Stop::EndOfSequence, Thinking::Disabled).unwrap_err(),
                expected
            );

            let mut stream = AssistantStream::new(Thinking::Disabled);
            'batches: for batch in ids.chunks(2) {
                let mut remaining = batch;
                loop {
                    match stream.advance(&mut remaining) {
                        Ok(Some(_)) => {}
                        Ok(None) => break,
                        Err(error) => {
                            assert_eq!(error, expected);
                            assert_eq!(stream.advance(&mut &[][..]), Err(expected));
                            let mut suffix = &[8, EOS][..];
                            assert_eq!(stream.advance(&mut suffix), Err(expected));
                            assert_eq!(suffix, &[8, EOS]);
                            break 'batches;
                        }
                    }
                }
            }
            assert_eq!(stream.finish(Stop::EndOfSequence), Err(expected));
        }
        assert_eq!(
            AssistantEvents::new(&[], Stop::EndOfSequence, Thinking::Disabled).unwrap_err(),
            E::MissingEos
        );
    }

    #[test]
    fn preview_is_independent_of_batch_partitions() {
        let implicit = [
            OPEN, 3, CLOSE, THINK_END, 4, OPEN, 5, CLOSE, OPEN, 6, CLOSE, 7, EOS,
        ];
        let explicit = [
            8,
            9,
            THINK_START,
            THINK_END,
            THINK_START,
            248_045,
            10,
            THINK_END,
            11,
            248_044,
        ];
        for (ids, thinking, expected) in [
            (
                implicit.as_slice(),
                Thinking::Enabled,
                &[
                    P::Reasoning(&implicit[..3]),
                    P::Boundary,
                    P::Text(&[4]),
                    P::Boundary,
                    P::ToolMarkup(&[5]),
                    P::Boundary,
                    P::Boundary,
                    P::ToolMarkup(&[6]),
                    P::Boundary,
                    P::Text(&[7]),
                ][..],
            ),
            (
                explicit.as_slice(),
                Thinking::Disabled,
                &[
                    P::Text(&[8, 9]),
                    P::Boundary,
                    P::Boundary,
                    P::Boundary,
                    P::Reasoning(&[248_045, 10]),
                    P::Boundary,
                    P::Text(&[11]),
                ][..],
            ),
        ] {
            let mut flat_expected = Vec::new();
            for &event in expected {
                flatten_preview(event, &mut flat_expected);
            }
            for cuts in 0..1 << (ids.len() - 1) {
                let mut stream = AssistantStream::new(thinking);
                let mut flat = Vec::new();
                let mut start = 0;
                for end in 1..=ids.len() {
                    if end != ids.len() && cuts & (1 << (end - 1)) == 0 {
                        continue;
                    }
                    assert_eq!(stream.advance(&mut &[][..]), Ok(None));
                    let mut remaining = &ids[start..end];
                    let mut previous = None;
                    loop {
                        let before = remaining;
                        let Some(event) = stream.advance(&mut remaining).unwrap() else {
                            assert!(before.is_empty() || before == &ids[ids.len() - 1..]);
                            assert!(remaining.is_empty());
                            break;
                        };
                        let len = match event {
                            P::Text(span) | P::Reasoning(span) | P::ToolMarkup(span) => {
                                assert!(!span.is_empty());
                                assert!(std::ptr::eq(span, &before[..span.len()]));
                                let kind = std::mem::discriminant(&event);
                                assert_ne!(previous, Some(kind), "non-maximal span in one batch");
                                previous = Some(kind);
                                span.len()
                            }
                            P::Boundary => {
                                previous = None;
                                1
                            }
                        };
                        assert!(std::ptr::eq(remaining, &before[len..]));
                        flatten_preview(event, &mut flat);
                    }
                    start = end;
                }
                assert_eq!(stream.advance(&mut &[][..]), Ok(None));
                assert_eq!(flat, flat_expected, "partition {cuts:#b}");
                assert_eq!(stream.finish(Stop::EndOfSequence), Ok(()));
            }
        }
    }

    fn flatten_preview<'a>(event: P<'a>, flat: &mut Vec<P<'a>>) {
        match event {
            P::Text(span) => flat.extend(span.chunks(1).map(P::Text)),
            P::Reasoning(span) => flat.extend(span.chunks(1).map(P::Reasoning)),
            P::ToolMarkup(span) => flat.extend(span.chunks(1).map(P::ToolMarkup)),
            P::Boundary => flat.push(P::Boundary),
        }
    }

    #[test]
    fn eos_candidate_is_not_a_boundary_and_rejects_input_after_it() {
        for eos in [248_044, EOS] {
            for split in [false, true] {
                let mut stream = AssistantStream::new(Thinking::Disabled);
                let ids = [5, eos, 6];
                let mut remaining = &ids[..if split { 2 } else { 3 }];
                assert_eq!(stream.advance(&mut remaining), Ok(Some(P::Text(&ids[..1]))));
                if split {
                    assert_eq!(stream.advance(&mut remaining), Ok(None));
                    assert!(remaining.is_empty());
                    assert_eq!(stream.advance(&mut &[][..]), Ok(None));
                    remaining = &ids[2..];
                }
                assert_eq!(stream.advance(&mut remaining), Err(E::EarlyEos(1)));
                assert!(std::ptr::eq(remaining, &ids[2..]));
                assert_eq!(stream.advance(&mut &[][..]), Err(E::EarlyEos(1)));
                assert_eq!(stream.finish(Stop::EndOfSequence), Err(E::EarlyEos(1)));
            }
        }
    }

    #[test]
    fn stream_errors_and_batch_stop_gates_have_distinct_precedence() {
        let ids = [7, CLOSE];
        let unexpected = E::UnexpectedMarker {
            index: 1,
            id: CLOSE,
        };
        for stop in [Stop::OutputFull, Stop::ContextFull, Stop::EndOfSequence] {
            let mut stream = AssistantStream::new(Thinking::Disabled);
            let mut remaining = ids.as_slice();
            assert_eq!(stream.advance(&mut remaining), Ok(Some(P::Text(&ids[..1]))));
            assert_eq!(stream.advance(&mut remaining), Err(unexpected));
            assert_eq!(
                stream.finish(stop),
                Err(if stop == Stop::EndOfSequence {
                    unexpected
                } else {
                    E::Incomplete(stop)
                })
            );
            assert_eq!(
                AssistantEvents::new(&ids, stop, Thinking::Disabled).unwrap_err(),
                if stop == Stop::EndOfSequence {
                    E::MissingEos
                } else {
                    E::Incomplete(stop)
                }
            );
        }
    }

    #[test]
    fn preview_position_overflow_is_sticky_without_consuming_input() {
        let mut stream = AssistantStream::new(Thinking::Disabled);
        stream.scanner.position = usize::MAX - 1;
        assert_eq!(stream.advance(&mut &[8][..]), Ok(Some(P::Text(&[8]))));
        let mut remaining = &[EOS][..];
        assert_eq!(stream.advance(&mut remaining), Err(E::PositionOverflow));
        assert_eq!(remaining, &[EOS]);
        assert_eq!(stream.advance(&mut &[][..]), Err(E::PositionOverflow));
        assert_eq!(stream.finish(Stop::EndOfSequence), Err(E::PositionOverflow));
    }
}
