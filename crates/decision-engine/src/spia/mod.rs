//! Single-life and couples Joint-and-Survivor SPIA pricing, CRRA/AEW utility,
//! 3-bucket lifecycle optimization, early-retirement bridge, strategies, sweeps,
//! product landscape, validation, and Study 03 static bundle export.

pub mod bridge;
pub mod bundle;
pub mod bundle_types;
pub mod citations;
pub mod couples;
pub mod lifecycle;
pub mod presets;
pub mod pricing;
pub mod product_landscape;
pub mod strategies;
pub mod sweeps;
pub mod tax_location;
pub mod utility;
pub mod validation;

pub use bridge::{
    evaluate_early_retirement_bridge, evaluate_study_ss_bridge, EarlyRetirementBridge,
};
#[cfg(feature = "schema")]
pub use bundle::spia_bundle_schema_value;
pub use bundle::{build_spia_bundle, SpiaWebBundle};
pub use couples::{
    evaluate_spia_couples, CouplesSpiaInput, CouplesSpiaResult, PartnerSpiaInput,
    SelectedAllocationSummary, SpiaIncomeFloorPoint,
};
pub use lifecycle::{
    evaluate_quick_annuity_dollars, evaluate_quick_annuity_dollars_batch, optimize_annuitization,
    OptimalResult,
};
pub use presets::{canonical_presets, get_preset};
pub use pricing::{price_spia, price_spia_with_anchors, SpiaParams, SpiaPricing};
pub use strategies::{
    evaluate_spia, evaluate_strategies_with_trajectory, SpiaEvaluation, StrategySummary,
};
pub use sweeps::{
    build_asset_location_comparison, build_health_sweep, build_puzzle_waterfall, HEALTH_SWEEP_GRID,
};
