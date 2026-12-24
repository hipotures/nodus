//! Nodus: in-process CDCL + XOR SAT solver tailored for Zen 4.

pub mod dimacs;
mod sat_core;
pub mod sat_inproc;

pub use sat_core::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig, SolverStats};
