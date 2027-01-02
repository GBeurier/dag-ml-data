//! A column of texts that repeat: groups, partitions, folds, classes.
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// The code of a row without text.
pub const NONE: u32 = u32::MAX;

/// One text for each row. Each different text is there once, so that equal codes of one column are
/// equal texts.
#[derive(Clone, Debug)]
pub struct Codes {
    words: Arc<[Arc<str>]>,
    rows: Arc<[u32]>,
}

impl Codes {
    /// The texts of the rows. The words are in the order of their first row.
    pub fn of<S: AsRef<str>>(cells: impl IntoIterator<Item = Option<S>>) -> Self {
        let (mut words, mut known) = (Vec::new(), HashMap::<Arc<str>, u32>::new());
        let rows = cells.into_iter().map(|cell| {
            let Some(cell) = cell else { return NONE };
            let text = cell.as_ref();
            if let Some(&code) = known.get(text) {
                return code;
            }
            let code = u32::try_from(words.len()).expect("a column has less than 2^32 words");
            let word = Arc::<str>::from(text);
            words.push(Arc::clone(&word));
            known.insert(word, code);
            code
        });
        Self {
            rows: rows.collect(),
            words: words.into(),
        }
    }

    /// Words, and the place of the word of each row or [`NONE`], as a factor of R or a category of
    /// pandas has them. None when a word is there twice, or when a row has no such word.
    pub fn new<W: Into<Arc<str>>>(
        words: impl IntoIterator<Item = W>,
        rows: impl Into<Arc<[u32]>>,
    ) -> Option<Self> {
        let words: Arc<[Arc<str>]> = words.into_iter().map(Into::into).collect();
        let rows = rows.into();
        let unique = words.iter().collect::<HashSet<_>>().len() == words.len();
        let known = |code: &u32| *code == NONE || (*code as usize) < words.len();
        (unique && rows.iter().all(known)).then_some(Self { words, rows })
    }

    /// The column at these rows, in this order, with the same words.
    pub fn at(&self, rows: &[u32]) -> Self {
        Self {
            words: Arc::clone(&self.words),
            rows: rows.iter().map(|row| self.rows[*row as usize]).collect(),
        }
    }

    pub fn text(&self, row: usize) -> Option<&str> {
        // `NONE` is after the end of every list of words.
        self.words.get(self.rows[row] as usize).map(|word| &**word)
    }

    /// The code of a text. It reads the words one by one: ask before a loop over the rows.
    pub fn word(&self, text: &str) -> Option<u32> {
        let place = self.words.iter().position(|word| **word == *text)?;
        Some(place as u32)
    }

    /// The different texts. Some can have no row, after [`Codes::at`] or [`Codes::new`].
    pub fn words(&self) -> &[Arc<str>] {
        &self.words
    }

    /// The code of each row: a place in [`Codes::words`], or [`NONE`].
    pub fn rows(&self) -> &[u32] {
        &self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_text_is_there_once_in_the_order_of_its_first_row() {
        let codes = Codes::of([Some("b"), None, Some("a"), Some("b"), Some("")]);
        let words: Vec<&str> = codes.words().iter().map(|word| &**word).collect();
        assert_eq!(words, ["b", "a", ""]);
        assert_eq!(codes.rows(), [0, NONE, 1, 0, 2]);
        assert_eq!(
            (codes.text(0), codes.text(1), codes.text(4)),
            (Some("b"), None, Some(""))
        );
        assert_eq!((codes.word("a"), codes.word("c")), (Some(1), None));
        let none = Codes::of([None::<String>]);
        assert_eq!((none.words().len(), none.text(0)), (0, None));
    }

    #[test]
    fn a_selection_shares_the_words() {
        let codes = Codes::of([Some("b"), None, Some("a")]);
        let part = codes.at(&[2, 1, 2]);
        assert_eq!(part.rows(), [1, NONE, 1]);
        assert_eq!(part.text(0), Some("a"));
        assert!(Arc::ptr_eq(&part.words, &codes.words));
    }

    #[test]
    fn words_and_codes_of_a_host_are_checked() {
        let codes = Codes::new(["a", "b"], [1, NONE]).unwrap();
        assert_eq!((codes.text(0), codes.text(1)), (Some("b"), None));
        assert!(Codes::new(["a", "b"], [2]).is_none());
        assert!(Codes::new(["a", "a"], [0, 1]).is_none());
    }
}
