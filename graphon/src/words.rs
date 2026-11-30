//! Grouping a stream's text tokens into the words the model writes.
//!
//! The token stream ([`crate::SpeechStream::push`]) marks the start of a word with
//! `end_of_padding_id`, writes its pieces, then pads. [`Words`] reads it one token per step and
//! hands back each word once it is closed, with the steps of its marker and of its close. A
//! word's marker comes [`crate::config::Config::delay_steps`] steps after the word starts in the
//! audio, so `marker_step - delay_steps` is the step of its first audio; the model writes the
//! pieces as the word is spoken, so `end_step - delay_steps` is about where it ends.
//!
//! A word sometimes holds a few short ones under a single marker, and the model sometimes writes
//! pieces without a marker; those make a word of their own, starting at their first piece.

use crate::config::TextConfig;

/// One closed word: its text tokens and where they sit in the stream.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    /// The text tokens, in order: decode them together.
    pub tokens: Vec<u32>,
    /// The step of the marker, or of the first piece of a word without one.
    pub marker_step: u64,
    /// The step that closed the word: the next marker, the first padding after its pieces, or
    /// the step [`Words::close`] was called at.
    pub end_step: u64,
}

/// Groups the tokens of one stream into [`Word`]s.
#[derive(Clone, Debug)]
pub struct Words {
    padding_id: u32,
    end_of_padding_id: u32,
    /// The word being written: its tokens so far and its marker step.
    open: Option<(Vec<u32>, u64)>,
    /// Steps read so far, which is the step of the next token.
    step: u64,
}

impl Words {
    pub fn new(text: &TextConfig) -> Self {
        Self::with_ids(text.padding_id, text.end_of_padding_id)
    }

    /// For a stream whose two control tokens are `padding_id` and `end_of_padding_id`.
    pub fn with_ids(padding_id: u32, end_of_padding_id: u32) -> Self {
        Self { padding_id, end_of_padding_id, open: None, step: 0 }
    }

    /// Steps read so far.
    pub fn steps(&self) -> u64 {
        self.step
    }

    /// Read the token of the next step; returns the word it closes, if any.
    pub fn push(&mut self, token: u32) -> Option<Word> {
        let step = self.step;
        self.step += 1;
        if token == self.padding_id {
            self.close_at(step)
        } else if token == self.end_of_padding_id {
            let closed = self.close_at(step);
            self.open = Some((vec![], step));
            closed
        } else {
            self.open.get_or_insert_with(|| (vec![], step)).0.push(token);
            None
        }
    }

    /// Close the word being written, if it has pieces: for the end of a stream, or once a run of
    /// silence has brought out everything the model held.
    pub fn close(&mut self) -> Option<Word> {
        self.close_at(self.step)
    }

    /// Close the open word at `end_step`. A marker with no pieces yet is dropped.
    fn close_at(&mut self, end_step: u64) -> Option<Word> {
        let (tokens, marker_step) = self.open.take()?;
        if tokens.is_empty() {
            return None;
        }
        Some(Word { tokens, marker_step, end_step })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: u32 = 3;
    const MARK: u32 = 0;

    fn read(tokens: &[u32]) -> (Words, Vec<Word>) {
        let mut words = Words::with_ids(PAD, MARK);
        let closed = tokens.iter().filter_map(|&t| words.push(t)).collect();
        (words, closed)
    }

    fn word(tokens: &[u32], marker_step: u64, end_step: u64) -> Word {
        Word { tokens: tokens.to_vec(), marker_step, end_step }
    }

    #[test]
    fn padding_and_the_next_marker_close_a_word() {
        let (mut words, closed) = read(&[PAD, MARK, 10, 11, PAD, PAD, MARK, 12, MARK, 13]);
        assert_eq!(closed, [word(&[10, 11], 1, 4), word(&[12], 6, 8)]);
        assert_eq!(words.steps(), 10);
        assert_eq!(words.close(), Some(word(&[13], 8, 10)));
        assert_eq!(words.close(), None);
    }

    #[test]
    fn pieces_without_a_marker_start_their_own_word() {
        let (_, closed) = read(&[MARK, 10, PAD, 11, 12, PAD]);
        assert_eq!(closed, [word(&[10], 0, 2), word(&[11, 12], 3, 5)]);
    }

    #[test]
    fn a_marker_without_pieces_is_dropped() {
        let (mut words, closed) = read(&[MARK, PAD, MARK, MARK, 10]);
        assert!(closed.is_empty());
        assert_eq!(words.close(), Some(word(&[10], 3, 5)));
        let (mut words, _) = read(&[PAD, MARK]);
        assert_eq!(words.close(), None);
    }
}
