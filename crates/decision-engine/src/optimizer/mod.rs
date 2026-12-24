//! Joint Multi-Lever Stochastic Optimizer coordinating Social Security claiming ages,
//! Roth conversion ladders, and SPIA longevity floors jointly across paired Common Random
//! Numbers (CRN) Monte Carlo retirement simulations.

mod attribution;
mod objective;
mod scoring;
mod search;
mod types;

pub use search::optimize_joint_strategy;
pub use types::{
    JointComparisonPoint, JointLeverAttribution, JointLeverId, JointOptimizationGoal,
    JointOptimizerCandidate, JointOptimizerDeltas, JointOptimizerInput, JointOptimizerResult,
    CONTRIBUTION_MIX_ROTH_CANDIDATES, DEFAULT_MAX_ANNUITY_SHARE, DEFAULT_SCREEN_SIMULATIONS,
    DEFAULT_VERIFY_SIMULATIONS, ROTH_BRACKET_CANDIDATES,
};
