//! The NoAIMus rules engine in Rust: the same games as the Python engine, fast
//! enough to search and train with. See docs/ENVIRONMENT.md.

pub mod blueprint;
pub mod cards;
pub mod cfr;
pub mod expert;
pub mod game;
pub mod hands;
pub mod ismcts;
pub mod mt;
mod python;
pub mod search;
pub mod strength;
pub mod table;
pub mod world;
