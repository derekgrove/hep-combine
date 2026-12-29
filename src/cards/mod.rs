//! Datacard editing (`nuisance edit`) and multi-card combination (`combine-cards`).

pub mod combine_cards;
pub mod nuisance_edit;
mod table;
pub mod tools;

pub use combine_cards::{combine_cards, combine_datacards, format_datacard, CombineCardsOptions};
pub use nuisance_edit::{apply_edit, apply_edits, parse_edit, NuisanceEdit};
