//! Single-life and couples Joint-and-Survivor SPIA pricing, CRRA/AEW utility,
//! 3-bucket lifecycle optimization, early-retirement bridge, strategies, sweeps,
//! product landscape, validation, and Study 03 static bundle export.

pub mod bridge;
#[cfg(feature = "bundle")]
pub mod bundle;
#[cfg(feature = "bundle")]
pub mod bundle_types;
#[cfg(feature = "bundle")]
pub mod citations;
#[cfg(feature = "planning")]
pub mod couples;
pub mod lifecycle;
mod lifecycle_opt;
pub mod params;
#[cfg(feature = "bundle")]
pub mod presets;
pub mod pricing;
#[cfg(feature = "bundle")]
pub mod product_landscape;
pub mod strategies;
#[cfg(feature = "bundle")]
pub mod sweeps;
pub mod tax_location;
pub mod utility;
#[cfg(feature = "bundle")]
pub mod validation;
#[cfg(feature = "bundle")]
mod validation_mc;

pub use bridge::{
    evaluate_early_retirement_bridge, evaluate_study_ss_bridge, EarlyRetirementBridge,
};
#[cfg(all(feature = "bundle", feature = "schema"))]
pub use bundle::spia_bundle_schema_value;
#[cfg(feature = "bundle")]
pub use bundle::{build_spia_bundle, SpiaWebBundle};
#[cfg(feature = "planning")]
pub use couples::{
    evaluate_spia_couples, CouplesSpiaInput, CouplesSpiaResult, PartnerSpiaInput,
    SelectedAllocationSummary, SpiaIncomeFloorPoint,
};
pub use lifecycle::{
    evaluate_quick_annuity_dollars, evaluate_quick_annuity_dollars_batch, optimize_annuitization,
    OptimalResult,
};
#[cfg(feature = "bundle")]
pub use presets::{canonical_presets, get_preset};
pub use pricing::{price_spia, price_spia_with_anchors, SpiaParams, SpiaPricing};
pub use strategies::{
    evaluate_spia, evaluate_strategies_with_trajectory, SpiaEvaluation, StrategySummary,
};
#[cfg(feature = "bundle")]
pub use sweeps::{
    build_asset_location_comparison, build_health_sweep, build_puzzle_waterfall, HEALTH_SWEEP_GRID,
};
