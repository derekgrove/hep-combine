//! Hard inputs, one module per part of the crate: malformed, empty, non-finite, huge, duplicated, cyclic and
//! boundary cases. Each expects a clear error or a correct number, never a panic, a hang or a silent NaN.

mod bayes;
mod cards;
mod commands;
mod declarative;
mod discrete;
mod fits;
mod graph;
mod models;
mod pdfs;
mod scans;
mod toys;
mod workspace;
