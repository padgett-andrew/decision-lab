//! Deterministic Study 03 (`spia_annuities`) static JSON bundle builder and schema emitter.

use std::collections::{BTreeMap, HashSet};

use crate::error::EngineError;
use crate::mortality::default_mortality_anchors;
use crate::spia::bridge::{evaluate_early_retirement_bridge, evaluate_study_ss_bridge};
pub use crate::spia::bundle_types::*;
use crate::spia::citations::{all_citations, METHODOLOGY_CITATIONS};
use crate::spia::presets::{canonical_presets, get_preset, SpiaPreset};
use crate::spia::pricing::price_spia_with_anchors;
use crate::spia::product_landscape::build_product_landscape;
use crate::spia::strategies::evaluate_strategies_with_trajectory;
use crate::spia::sweeps::{
    build_asset_location_comparison, build_health_sweep, build_puzzle_waterfall, HEALTH_SWEEP_GRID,
};
use crate::spia::validation::evaluate_spia_validation;
use crate::types::MortalityAnchors;

#[inline]
fn rdp(v: f64, d: u32) -> f64 {
    let f = 10_f64.powi(d as i32);
    (v * f).round_ties_even() / f
}

#[inline]
fn r0(v: f64) -> i64 {
    v.round_ties_even() as i64
}

fn build_preset_entry(
    preset: &SpiaPreset,
    anchors: &MortalityAnchors,
) -> Result<SpiaPresetEntryBundle, EngineError> {
    let p = &preset.parameters;
    let pr = price_spia_with_anchors(p, anchors)?;
    let (opt, strategies, traj) = evaluate_strategies_with_trajectory(p, Some(&pr), Some(anchors))?;
    Ok(SpiaPresetEntryBundle {
        id: preset.id.to_string(),
        name: preset.name.to_string(),
        short_name: preset.short_name.to_string(),
        tagline: preset.tagline.to_string(),
        summary: preset.summary.to_string(),
        parameters: SpiaPresetParametersBundle {
            purchase_age: p.purchase_age,
            sex: p.sex,
            wealth: r0(p.total_wealth()),
            traditional_balance: r0(p.traditional_balance),
            taxable_balance: r0(p.taxable_balance),
            roth_balance: r0(p.roth_balance),
            target_annual_spending: r0(p.target_annual_spending),
            ss_annual_real: r0(p.ss_annual_real),
            ss_start_age: p.ss_start_age,
            real_rate: p.real_rate,
            inflation_rate: p.inflation_rate,
            insurer_load: p.insurer_load,
            cola_mode: p.cola_mode,
            period_certain_years: p.period_certain_years,
            health_multiplier: p.health_multiplier,
            risk_aversion: p.risk_aversion,
            bequest_strength: p.bequest_strength,
            ltc_shock_prob: p.ltc_shock_prob,
            ltc_shock_cost: r0(p.ltc_shock_cost),
            planning_age: p.planning_age,
            marginal_tax_rate: p.marginal_tax_rate,
            embedded_gain_share: p.embedded_gain_share,
        },
        citation_ids: preset
            .citation_ids
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        pricing: SpiaPricingSummaryBundle {
            fair_payout_rate_general_pop: rdp(pr.fair_payout_rate_general_pop, 5),
            fair_payout_rate_annuitant: rdp(pr.fair_payout_rate_annuitant, 5),
            market_payout_rate: rdp(pr.market_payout_rate, 5),
            annual_initial_income_per_100k: rdp(pr.annual_initial_income_per_100k, 1),
            tips_ladder_payout_rate: rdp(pr.tips_ladder_payout_rate, 5),
            mortality_credit_rate_boost: rdp(pr.mortality_credit_rate_boost, 5),
            mortality_credit_annual_dollars: r0(pr.mortality_credit_annual_dollars),
            mwr_actuarially_fair: rdp(pr.mwr_actuarially_fair, 4),
            mwr_annuitant: rdp(pr.mwr_annuitant, 4),
            mwr_general_pop: rdp(pr.mwr_general_pop, 4),
            mwr_buyer: rdp(pr.mwr_buyer, 4),
            load_wedge: rdp(pr.load_wedge, 4),
            adverse_selection_wedge: rdp(pr.adverse_selection_wedge, 4),
            health_selection_edge: rdp(pr.health_selection_edge, 4),
            breakeven_real_age: rdp(pr.breakeven_real_age, 2),
            breakeven_pv_age: rdp(pr.breakeven_pv_age, 2),
            prob_beat_breakeven_pv: rdp(pr.prob_beat_breakeven_pv, 4),
            life_expectancy_buyer: rdp(pr.life_expectancy_buyer, 2),
            life_expectancy_general_pop: rdp(pr.life_expectancy_general_pop, 2),
            life_expectancy_annuitant: rdp(pr.life_expectancy_annuitant, 2),
            prob_survive_85: rdp(pr.prob_survive_85, 4),
            prob_survive_90: rdp(pr.prob_survive_90, 4),
            prob_survive_95: rdp(pr.prob_survive_95, 4),
            after_tax_mwr_buyer: rdp(pr.after_tax_mwr_buyer, 4),
            exclusion_ratio: rdp(pr.exclusion_ratio, 4),
            basis_recovery_years: pr.basis_recovery_years,
            upfront_tax_rate: rdp(pr.upfront_tax_rate, 4),
            ltcg_rate: rdp(pr.ltcg_rate, 4),
            tax_summary_note: pr.tax_summary_note,
        },
        optimal: OptimalAnnuitizationSummaryBundle {
            optimal_annuity_share: rdp(opt.optimal_annuity_share, 4),
            optimal_reserve_share: rdp(opt.optimal_reserve_share, 4),
            optimal_drawdown_share: rdp(opt.optimal_drawdown_share, 4),
            annuity_traditional_dollars: r0(opt.annuity_traditional_dollars),
            annuity_taxable_dollars: r0(opt.annuity_taxable_dollars),
            annuity_roth_dollars: r0(opt.annuity_roth_dollars),
            effective_after_tax_mwr: rdp(opt.effective_after_tax_mwr, 4),
            liquid_equity_weight: rdp(opt.liquid_equity_weight, 4),
            liquid_ce_real_return: rdp(opt.liquid_ce_real_return, 5),
            upfront_tax_cost_dollars: r0(opt.upfront_tax_cost_dollars),
            initial_after_tax_spia_income: r0(opt.initial_after_tax_spia_income),
            initial_after_tax_guaranteed_income: r0(opt.initial_after_tax_guaranteed_income),
            aew_optimal: rdp(opt.aew_optimal, 4),
            aew_full_spia: rdp(opt.aew_full_spia, 4),
            welfare_gain_dollars: r0(opt.welfare_gain_dollars),
            guaranteed_floor_share_at_85: rdp(opt.guaranteed_floor_share_at_85, 4),
        },
        strategies: strategies
            .into_iter()
            .map(|s| StrategyComparisonRowBundle {
                strategy_id: s.strategy_id,
                label: s.label,
                annuity_share: rdp(s.annuity_share, 4),
                initial_annual_real_income: r0(s.initial_annual_real_income),
                income_at_85_real: r0(s.income_at_85_real),
                income_at_95_real: r0(s.income_at_95_real),
                expected_real_bequest: r0(s.expected_real_bequest),
                liquidity_at_age_80: r0(s.liquidity_at_age_80),
                aew: rdp(s.aew, 4),
                shortfall_age: s.shortfall_age,
            })
            .collect(),
        trajectory: AgeTrajectoryColumnsBundle {
            ages: traj.ages,
            survival_buyer: traj.survival_buyer.into_iter().map(|v| rdp(v, 3)).collect(),
            survival_general_pop: traj
                .survival_general_pop
                .into_iter()
                .map(|v| rdp(v, 3))
                .collect(),
            income_tips_ladder: traj.income_tips_ladder.into_iter().map(r0).collect(),
            income_pre_ss_bridge: traj
                .income_pre_ss_bridge
                .map(|vs| vs.into_iter().map(r0).collect()),
            income_optimal_spia: traj.income_optimal_spia.into_iter().map(r0).collect(),
            income_full_spia: traj.income_full_spia.into_iter().map(r0).collect(),
            income_ss_floor: traj.income_ss_floor.into_iter().map(r0).collect(),
        },
    })
}

/// Assemble the complete deterministic Study 03 (`decision-lab-spia.json`) web bundle.
pub fn build_spia_bundle(generated_utc: &str) -> Result<SpiaWebBundle, EngineError> {
    let anchors = default_mortality_anchors();
    let presets_raw = canonical_presets();
    let baseline = get_preset("healthy_retiree_65")?;
    let early = get_preset("early_retiree_50")?;

    let mut seen_cits = HashSet::new();
    let citations: Vec<SpiaCitationEntry> = all_citations()
        .into_iter()
        .filter(|c| seen_cits.insert(c.id))
        .map(|c| SpiaCitationEntry {
            id: c.id.to_string(),
            short: c.short.to_string(),
            full: c.full.to_string(),
            url: Some(c.url.to_string()),
        })
        .collect();

    let presets = presets_raw
        .iter()
        .map(|p| build_preset_entry(p, &anchors))
        .collect::<Result<Vec<_>, _>>()?;

    let puzzle_waterfall = build_puzzle_waterfall(Some(&anchors))?
        .into_iter()
        .map(|s| PuzzleWaterfallStepBundle {
            step_id: s.step_id.to_string(),
            label: s.label.to_string(),
            friction_added: s.friction_added.to_string(),
            optimal_annuity_share: rdp(s.optimal_annuity_share, 4),
            delta_share: rdp(s.delta_share, 4),
            aew: rdp(s.aew, 4),
            mwr_buyer: rdp(s.mwr_buyer, 4),
            is_empirical_benchmark: s.is_empirical_benchmark,
        })
        .collect();

    let ss = evaluate_study_ss_bridge(30_000.0, 0.02, 0.0225, 0.05, Some(&anchors))?;
    let social_security_bridge = SocialSecurityBridgeSectionBundle {
        pia_annual_real: r0(ss.pia_annual_real),
        real_rate: ss.real_rate,
        insurer_load: ss.insurer_load,
        claiming_options: ss
            .claiming_options
            .into_iter()
            .map(|o| SocialSecurityClaimOptionBundle {
                claim_age: o.claim_age,
                benefit_factor: o.benefit_factor,
                annual_real_benefit: r0(o.annual_real_benefit),
                pv_at_62_general_pop: r0(o.pv_at_62_general_pop),
                pv_at_62_healthy: r0(o.pv_at_62_healthy),
                pv_at_62_female: r0(o.pv_at_62_female),
                cumulative_real_at_85: r0(o.cumulative_real_at_85),
                cumulative_real_at_90: r0(o.cumulative_real_at_90),
            })
            .collect(),
        bridge_67_to_70: SocialSecurityBridgeComparisonBundle {
            bridge_tips_cost_at_67: r0(ss.bridge_tips_cost_at_67),
            extra_annual_real_benefit: r0(ss.extra_annual_real_benefit),
            implied_real_payout_rate_on_bridge_67: rdp(ss.implied_real_payout_rate_on_bridge_67, 5),
            implied_immediate_real_payout_rate_at_70: rdp(
                ss.implied_immediate_real_payout_rate_at_70,
                5,
            ),
            private_real_spia_payout_rate_at_70: rdp(ss.private_real_spia_payout_rate_at_70, 5),
            private_nominal_spia_payout_rate_at_70: rdp(
                ss.private_nominal_spia_payout_rate_at_70,
                5,
            ),
            mwr_delay_general_pop: rdp(ss.mwr_delay_general_pop, 4),
            mwr_delay_healthy: rdp(ss.mwr_delay_healthy, 4),
            mwr_delay_female: rdp(ss.mwr_delay_female, 4),
            mwr_private_real_spia_general_pop: rdp(ss.mwr_private_real_spia_general_pop, 4),
            mwr_private_real_spia_healthy: rdp(ss.mwr_private_real_spia_healthy, 4),
            breakeven_age_real: rdp(ss.breakeven_age_real, 2),
            breakeven_age_pv: rdp(ss.breakeven_age_pv, 2),
        },
    };

    let br = evaluate_early_retirement_bridge(&early.parameters, Some(&anchors))?
        .ok_or_else(|| EngineError::InvalidInput("early_retiree_50 must produce bridge".into()))?;
    let early_retirement_bridge = EarlyRetirementBridgeSummaryBundle {
        preset_id: early.id.to_string(),
        purchase_age: br.purchase_age,
        ss_start_age: br.ss_start_age,
        bridge_years: br.bridge_years,
        bridge_annual_real: r0(br.bridge_annual_real),
        tips_bridge_cost: r0(br.tips_bridge_cost),
        tips_bridge_payout_rate: rdp(br.tips_bridge_payout_rate, 6),
        period_certain_spia_cost: r0(br.period_certain_spia_cost),
        period_certain_payout_rate: rdp(br.period_certain_payout_rate, 6),
        period_certain_cost_diff: r0(br.period_certain_cost_diff),
        period_certain_mortality_credit_bps: rdp(br.period_certain_mortality_credit_bps, 2),
        temp_life_gross_payout_rate: rdp(br.temp_life_gross_payout_rate, 6),
        temp_life_net_payout_rate: rdp(br.temp_life_net_payout_rate, 6),
        temp_life_mortality_credit_bps: rdp(br.temp_life_mortality_credit_bps, 1),
        temp_life_cum_mortality_prob: rdp(br.temp_life_cum_mortality_prob, 4),
        remaining_investable_wealth: r0(br.remaining_investable_wealth),
        bridge_share_of_wealth: rdp(br.bridge_share_of_wealth, 4),
    };

    let alc = build_asset_location_comparison(&baseline.parameters, baseline.id, Some(&anchors))?;
    let asset_location_comparison = AssetLocationComparisonSectionBundle {
        preset_id: alc.preset_id,
        marginal_tax_rate: alc.marginal_tax_rate,
        ltcg_rate: alc.ltcg_rate,
        embedded_gain_share: alc.embedded_gain_share,
        qlac_limit_2026: r0(alc.qlac_limit_2026),
        qlac_limit_2027: r0(alc.qlac_limit_2027),
        rmd_start_age: alc.rmd_start_age,
        accounts: alc
            .accounts
            .into_iter()
            .map(|row| AssetLocationAccountRowBundle {
                account_type: row.account_type,
                label: row.label.to_string(),
                priority_rank: row.priority_rank,
                priority_verdict: row.priority_verdict.to_string(),
                upfront_tax_rate: rdp(row.upfront_tax_rate, 4),
                upfront_tax_per_100k: r0(row.upfront_tax_per_100k),
                upfront_tax_cost_dollars: r0(row.upfront_tax_cost_dollars),
                exclusion_ratio: rdp(row.exclusion_ratio, 4),
                basis_recovery_years: row.basis_recovery_years,
                after_tax_mwr_buyer: rdp(row.after_tax_mwr_buyer, 4),
                optimal_annuity_share: rdp(row.optimal_annuity_share, 4),
                optimal_reserve_share: rdp(row.optimal_reserve_share, 4),
                optimal_drawdown_share: rdp(row.optimal_drawdown_share, 4),
                aew_optimal: rdp(row.aew_optimal, 4),
                aew_full_spia: rdp(row.aew_full_spia, 4),
                initial_after_tax_guaranteed_income: r0(row.initial_after_tax_guaranteed_income),
                expected_after_tax_bequest: r0(row.expected_after_tax_bequest),
                tax_treatment_summary: row.tax_treatment_summary,
                asset_location_note: row.asset_location_note.to_string(),
            })
            .collect(),
        citation_ids: alc.citation_ids,
    };

    let mut by_preset = BTreeMap::new();
    for preset in &presets_raw {
        let sw = build_health_sweep(&preset.parameters, &HEALTH_SWEEP_GRID, Some(&anchors))?;
        by_preset.insert(
            preset.id.to_string(),
            HealthSweepSeriesBundle {
                mwr_buyer: sw.mwr_buyer.into_iter().map(|v| rdp(v, 4)).collect(),
                optimal_annuity_share: sw
                    .optimal_annuity_share
                    .into_iter()
                    .map(|v| rdp(v, 4))
                    .collect(),
                aew_optimal: sw.aew_optimal.into_iter().map(|v| rdp(v, 4)).collect(),
                life_expectancy: sw.life_expectancy.into_iter().map(|v| rdp(v, 2)).collect(),
                breakeven_pv_age: sw.breakeven_pv_age.into_iter().map(|v| rdp(v, 2)).collect(),
            },
        );
    }

    Ok(SpiaWebBundle {
        meta: SpiaBundleMeta {
            study_slug: SpiaStudySlug::SpiaAnnuities,
            title: "Why Almost Nobody Buys Annuities".to_string(),
            subtitle: "Mortality credits, adverse selection, Social Security as a public SPIA, liquid stock-bond portfolios, tax location, and why rational retirees stop short.".to_string(),
            domain: "Longevity Insurance & Public Finance".to_string(),
            schema_version: SpiaSchemaVersion::V1,
            generated_utc: generated_utc.to_string(),
            methodology: SpiaMethodology {
                mortality_model: "Piecewise log-linear Gompertz interpolation across 16 5-year anchors (ages 40–115) from SSA 2023 Period Life Tables and SOA 2012 IAM Basic tables, scaled via proportional hazards q' = 1 - (1 - q)^h over [0.25, 3.50].".to_string(),
                pricing_model: "Mid-year actuarial PV discounting at real TIPS rate r_real with Fisher COLA ((1+cola)/(1+pi))^t, period-certain guarantees, pre-SS bridge pricing, and load.".to_string(),
                mwr_decomposition: "Exact additive MWR bridge (1.000 + load + adverse selection + health edge = MWR_buyer), adjusted for upfront LTCG tax and IRC §72(b) exclusion ratios.".to_string(),
                social_security_model: "Statutory SSA 1960+ rules (FRA 67, -30% at 62, +8%/yr real DRC to 124% at 70) with time-varying SS start age (62–70) and pre-SS early-retirement bridges.".to_string(),
                utility_model: "Target-anchored two-curvature CRRA utility (linear limit at gamma = 0), Merton (1969) liquid stock-bond sleeve w_eq = min(1, 0.045 / (gamma * 0.16^2)), Yaari-Merton Euler drawdown, warm-glow bequests, HHS ASPE care bills, and 3-state inflation risk.".to_string(),
                tax_model: "Traditional IRA ($0 upfront tax, ordinary income, age-73 RMDs, $210k 2026 / $220k 2027 QLAC limits), Taxable brokerage (upfront LTCG tax, IRC §72(b) exclusion ratio, dividend/bond drag, IRC §1014 basis step-up), and Roth IRA (0% tax, no RMDs).".to_string(),
                validation_model: "2,000-draw paired longevity + equity/bond + AR(1) CPI after-tax Monte Carlo with 90% credible intervals plus out-of-sample Brier and log-loss calibration.".to_string(),
            },
            mortality_table_anchors: anchors.clone(),
            methodology_citation_ids: METHODOLOGY_CITATIONS.iter().map(|c| c.id.to_string()).collect(),
            citations,
        },
        presets,
        puzzle_waterfall,
        social_security_bridge,
        early_retirement_bridge,
        asset_location_comparison,
        health_sweep: HealthSweepSectionBundle {
            health_multiplier_grid: HEALTH_SWEEP_GRID.to_vec(),
            by_preset,
        },
        validation: evaluate_spia_validation(&baseline.parameters, None, Some(&anchors))?,
        product_landscape: build_product_landscape(),
    })
}

/// Emit the AJV-2020-strict Draft 2020-12 JSON Schema for `SpiaWebBundle` (format keys stripped).
#[cfg(feature = "schema")]
pub fn spia_bundle_schema_value() -> Result<serde_json::Value, EngineError> {
    fn strip_formats(val: &mut serde_json::Value) {
        match val {
            serde_json::Value::Object(map) => {
                map.remove("format");
                for child in map.values_mut() {
                    strip_formats(child);
                }
            }
            serde_json::Value::Array(items) => {
                for item in items {
                    strip_formats(item);
                }
            }
            _ => {}
        }
    }
    let schema = schemars::schema_for!(SpiaWebBundle);
    let mut val = serde_json::to_value(&schema)
        .map_err(|e| EngineError::InvalidInput(format!("schema serialization failed: {e}")))?;
    strip_formats(&mut val);
    if let Some(obj) = val.as_object_mut() {
        obj.insert(
            "$id".to_string(),
            serde_json::Value::String(SPIA_SCHEMA_ID.to_string()),
        );
        obj.insert(
            "x-schema-version".to_string(),
            serde_json::Value::String(SPIA_SCHEMA_VERSION.to_string()),
        );
        obj.insert(
            "x-study-slug".to_string(),
            serde_json::Value::String("spia_annuities".to_string()),
        );
    }
    Ok(val)
}
