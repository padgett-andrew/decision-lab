//! 1928–2025 circular block bootstrap & parametric Monte Carlo retirement simulation
//! with Guyton-Klinger guardrails, 3-bucket progressive/flat tax loop, pre-retirement
//! 3-bucket projector, and native adopted strategy overlays (SPIA, Social Security, Roth).

mod aggregation;
pub mod engine;
pub mod guardrails;
pub mod historical;
pub mod retire_age;
mod setup;
mod step;
mod strategies;
mod tax_solvers;
mod types;

pub(crate) use engine::run_monte_carlo_retirement_with_pv_tax;
pub use engine::{
    apply_after_tax_withdrawal, project_pre_retirement_buckets,
    project_pre_retirement_buckets_with_solver, resolve_initial_tax_buckets,
    run_monte_carlo_retirement, run_monte_carlo_retirement_with_hooks,
    run_monte_carlo_retirement_with_solver, sample_standard_normal, ss_claim_factor,
    ss_spousal_reduction_factor, AnnualTaxSolver, AnnualTaxYearOutcome, AnnualTaxYearRequest,
    FiWaterfall, MonteCarloInput, MonteCarloResult, MonteCarloScenarioSnapshot,
    MonteCarloSensitivity, MonteCarloSpiaSummary, MonteCarloTaxSummary, MonteCarloYearPoint,
    Mulberry32, PlanningLifeEvent, ProjectedBucketsSummary, SpiaPayoutPricer, SpiaQuote,
    SpiaQuoteRequest, DEFAULT_CURRENT_YEAR, DEFAULT_MONTE_CARLO_SEED, DEFAULT_SIMULATIONS,
};
pub use guardrails::{
    create_guardrails_tracker, evaluate_guyton_klinger_year, summarize_guardrails_tracker,
    GuardrailAction, GuardrailYearInput, GuardrailYearResult, GuardrailsPathTracker,
    GuardrailsSummary, GuytonKlingerConfig, DEFAULT_GUYTON_KLINGER_CONFIG,
};
pub use historical::{
    blend_historical_year_return, compute_historical_stats, compute_portfolio_historical_returns,
    create_circular_block_bootstrap_state, get_historical_annual_returns,
    infer_historical_weights_from_return, sample_circular_block_year, CircularBlockBootstrapState,
    HistoricalAnnualReturn, HistoricalDataSpan, HistoricalPortfolioWeights, HistoricalStatsSummary,
    DEFAULT_BLOCK_SIZE_YEARS, HISTORICAL_ANNUAL_REAL_RETURNS, HISTORICAL_END_YEAR,
    HISTORICAL_START_YEAR, HISTORICAL_YEARS, LEVERAGE_SPREAD_REAL,
};
pub use retire_age::{
    solve_retirement_age, RetirementAgeLevers, RetirementAgePoint, RetirementAgeSolverInput,
    RetirementAgeSolverResult, DEFAULT_RETIRE_AGE_SIMULATIONS,
};
pub use strategies::{DefaultSpiaPricer, FlatTaxSolver, ProgressiveTaxSolver};
pub use types::{BucketProjectionInput, BucketProjectionResult, HistoricalBlendRequest};
