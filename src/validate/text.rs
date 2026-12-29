//! Words of a card line with the columns they occupy.

/// A word, its line and its columns (1-based, first and last character).
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub line: usize,
    pub first: usize,
    pub last: usize,
}

impl Word {
    pub fn columns(&self) -> (usize, usize) {
        (self.first, self.last)
    }
}

/// The words of `text`, line `line` of the card, split at runs of characters for which `sep` is true.
pub fn split(text: &str, line: usize, sep: impl Fn(char) -> bool) -> Vec<Word> {
    let mut words: Vec<Word> = Vec::new();
    let mut inside = false;
    for (i, c) in text.chars().enumerate() {
        let column = i + 1;
        if sep(c) {
            inside = false;
            continue;
        }
        match words.last_mut().filter(|_| inside) {
            Some(word) => {
                word.text.push(c);
                word.last = column;
            }
            None => words.push(Word {
                text: c.to_string(),
                line,
                first: column,
                last: column,
            }),
        }
        inside = true;
    }
    words
}

/// Python's `str.split()` separators.
pub fn python_space(c: char) -> bool {
    c.is_whitespace()
}

/// CombineHarvester's separators (`boost::is_any_of("\t ")`).
pub fn ch_space(c: char) -> bool {
    c == ' ' || c == '\t'
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_and_columns() {
        let w = split("  lumi\tlnN  1.1", 1, python_space);
        assert_eq!(
            w.iter()
                .map(|w| (w.text.as_str(), w.first, w.last))
                .collect::<Vec<_>>(),
            [("lumi", 3, 6), ("lnN", 8, 10), ("1.1", 13, 15)]
        );
    }
}
