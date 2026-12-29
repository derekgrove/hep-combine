//! Words of a card line with the columns they occupy.

/// A word and its columns (1-based, first and last character).
#[derive(Debug, Clone, PartialEq)]
pub struct Word {
    pub text: String,
    pub first: usize,
    pub last: usize,
}

impl Word {
    pub fn columns(&self) -> (usize, usize) {
        (self.first, self.last)
    }
}

/// The words of `line`, split at runs of characters for which `sep` is true.
pub fn split(line: &str, sep: impl Fn(char) -> bool) -> Vec<Word> {
    let mut out = Vec::new();
    let mut current: Option<Word> = None;
    for (i, c) in line.chars().enumerate() {
        if sep(c) {
            if let Some(w) = current.take() {
                out.push(w);
            }
        } else {
            match &mut current {
                Some(w) => {
                    w.text.push(c);
                    w.last = i + 1;
                }
                None => {
                    current = Some(Word {
                        text: c.to_string(),
                        first: i + 1,
                        last: i + 1,
                    })
                }
            }
        }
    }
    out.extend(current);
    out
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
        let w = split("  lumi\tlnN  1.1", python_space);
        assert_eq!(
            w.iter()
                .map(|w| (w.text.as_str(), w.first, w.last))
                .collect::<Vec<_>>(),
            [("lumi", 3, 6), ("lnN", 8, 10), ("1.1", 13, 15)]
        );
    }
}
