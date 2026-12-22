//! Pure, no-I/O, WASM-safe quantitative decision engine for `padgett-andrew/decision-lab`.
//!
//! This crate intentionally forbids `unsafe` code and performs zero filesystem,
//! network, environment, or wall-clock I/O so the exact same algorithms execute
//! identically in native CLI exports, unit/parity tests, Cloudflare Workers (`workerd`),
//! browser WASM, and Node 24.

#![forbid(unsafe_code)]

pub mod error;
pub mod monte_carlo;
pub mod mortality;
pub mod optimizer;
pub mod social_security;
pub mod spia;
pub mod tax;
pub mod types;

/// Semantic version of the `decision-engine` crate.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");
