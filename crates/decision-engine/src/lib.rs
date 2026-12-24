//! Pure, no-I/O, WASM-safe quantitative decision engine for `padgett-andrew/decision-lab`.
//!
//! This crate intentionally forbids `unsafe` code and performs zero filesystem,
//! network, environment, or wall-clock I/O so the exact same algorithms execute
//! identically in native CLI exports, unit/parity tests, Cloudflare Workers (`workerd`),
//! browser WASM, and Node 24.
//!
//! # Cargo Features
//! - `studies`: Lean interactive kernels for Study 01 (`nfl`), Study 02 (`screening`), and
//!   Study 03 (`spia` + `mortality`), with zero `state_taxes_2026.json` or retirement planning code.
//! - `planning`: Full retirement & tax engine (`social_security`, `tax`, `monte_carlo`, `optimizer`,
//!   and `spia::couples`) layered on top of `studies`.
//! - `bundle`: Static Study 03 CLI bundle export, editorial citations, and validation MC.

#![forbid(unsafe_code)]

pub mod error;
#[cfg(feature = "planning")]
pub mod monte_carlo;
pub mod mortality;
#[cfg(feature = "studies")]
pub mod nfl;
#[cfg(feature = "planning")]
pub mod optimizer;
#[cfg(feature = "studies")]
pub mod screening;
#[cfg(feature = "planning")]
pub mod social_security;
#[cfg(feature = "studies")]
pub mod spia;
#[cfg(feature = "planning")]
pub mod tax;
pub mod types;

#[cfg(feature = "planning")]
pub use monte_carlo::retire_age::{
    solve_retirement_age, RetirementAgeLevers, RetirementAgePoint, RetirementAgeSolverInput,
    RetirementAgeSolverResult, DEFAULT_RETIRE_AGE_SIMULATIONS,
};
#[cfg(feature = "planning")]
pub use tax::state_taxes::{
    compute_state_tax_detailed, get_state_tax_schedule, list_state_tax_summaries,
    DeductionOrCredit, LtcgRule, ParseStateCodeError, PhaseoutRule, RetirementIncomeRule,
    SocialSecurityRule, StateBracket, StateCode, StateTaxEvalInput, StateTaxEvalResult,
    StateTaxRegime, StateTaxSchedule, StateTaxSummary, ALL_STATE_CODES,
};

/// Semantic version of the `decision-engine` crate.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
