//! Nodus: in-process CDCL + AVX-512 XOR SAT solver tailored for Zen 4.

pub mod dimacs;
mod sat_core;
pub mod sat_inproc;
pub mod sat_parallel;
pub mod sat_proof;
pub mod sat_sweep;
pub mod sat_sym;
pub mod sat_telemetry;
pub mod sat_xor;
pub mod tensor_f2;

pub use sat_core::{Lit, SolveBudget, SolveStatus, Solver, SolverConfig, SolverStats};
pub use sat_parallel::{PinMode, PortfolioConfig, PortfolioSolver};
pub use sat_proof::{ClauseId, LratWriter};
pub use sat_telemetry::{TelemetryConfig, TelemetrySession, VisualisPublisher};
