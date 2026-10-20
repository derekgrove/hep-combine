//! Read the histograms a datacard's `shapes` lines point to, for one-bin (counting) channels.
//!
//! Used for what the text card does not carry: the MC statistical error of each (bin, process), which
//! autoMCStats needs.
//!
//! Rule matching follows Combine (`ShapeTools.py` `getShape`): an exact (process, channel) rule beats
//! (process, *), which beats (*, channel), which beats (*, *). `$PROCESS`, `$CHANNEL` and `$MASS` are substituted.
//! Multi-bin histograms are refused for now: the model here is one number per (bin, process).

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hep_root::file::{latest_cycles, Key};
use hep_root::{LocalFile, RootFile};

use crate::datacard::{Datacard, ShapesLine};
use crate::model::McErrors;

/// The shapes line that covers `process` in `channel`, by Combine's precedence.
pub fn rule<'a>(card: &'a Datacard, process: &str, channel: &str) -> Option<&'a ShapesLine> {
    for (p, c) in [
        (process, channel),
        (process, "*"),
        ("*", channel),
        ("*", "*"),
    ] {
        if let Some(line) = card
            .shapes
            .iter()
            .find(|l| l.process == p && l.channel == c)
        {
            return Some(line);
        }
    }
    None
}

/// A shapes-line template with `$PROCESS`, `$CHANNEL` and `$MASS` filled in.
pub fn name(template: &str, process: &str, channel: &str, mass: &str) -> String {
    template
        .replace("$PROCESS", process)
        .replace("$CHANNEL", channel)
        .replace("$MASS", mass)
}

/// One opened shapes file, and the keys of each of its directories read so far (highest cycle of each name).
struct Opened {
    file: RootFile<LocalFile>,
    directories: HashMap<String, HashMap<String, Key>>,
}

/// (content, error) of every cell of the card, in the order of `card.cells`, from the shapes files; `(0, 0)` for
/// cells whose shapes line says `FAKE`. Each file is reported through `log` when first opened.
pub fn read_cells(card: &Datacard, mass: &str, log: &dyn Fn(&str)) -> Result<McErrors, String> {
    let mut files: HashMap<PathBuf, Opened> = HashMap::new();
    let mut out = vec![(0.0, 0.0); card.cells.len()];
    let mut missing = Vec::new();
    let base = Path::new(&card.path).parent().unwrap_or(Path::new(""));
    for (i, (b, p)) in card.cells.iter().enumerate() {
        let Some(line) = rule(card, p, b) else {
            return Err(format!("no shapes line covers process {p} in bin {b}"));
        };
        if line.file == "FAKE" {
            continue;
        }
        let path = base.join(&line.file);
        if !files.contains_key(&path) {
            log(&format!("  reading histograms from {}", path.display()));
            let file = LocalFile::open(&path)
                .and_then(RootFile::open)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            files.insert(
                path.clone(),
                Opened {
                    file,
                    directories: HashMap::new(),
                },
            );
        }
        let opened = files.get_mut(&path).unwrap();
        let key = name(&line.histogram, p, b, mass);
        let (dir, hist) = key
            .trim_matches('/')
            .rsplit_once('/')
            .unwrap_or(("", key.trim_matches('/')));
        if !opened.directories.contains_key(dir) {
            let keys = match opened.file.directory_keys_at(dir) {
                Ok(keys) => latest_cycles(&keys)
                    .into_iter()
                    .map(|k| (k.name.clone(), k.clone()))
                    .collect(),
                Err(hep_root::Error::KeyNotFound(_)) => HashMap::new(),
                Err(e) => return Err(format!("{}:{dir}: {e}", path.display())),
            };
            opened.directories.insert(dir.to_string(), keys);
        }
        let Some(k) = opened.directories[dir].get(hist) else {
            missing.push(key);
            continue;
        };
        let h = opened
            .file
            .histogram(k)
            .map_err(|e| format!("{}:{key}: {e}", path.display()))?;
        if h.bins != 1 {
            return Err(format!(
                "{}:{key} has {} bins; only one-bin channels are supported yet",
                path.display(),
                h.bins
            ));
        }
        out[i] = (h.values()[0], h.variances()[0].sqrt());
    }
    if !missing.is_empty() {
        return Err(format!(
            "{} histograms not found, e.g. {:?}",
            missing.len(),
            &missing[..missing.len().min(3)]
        ));
    }
    Ok(out)
}
