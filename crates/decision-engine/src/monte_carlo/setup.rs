//! Pre-simulation setup, dynamic FI waterfall calculation, tax/contribution resolution,
//! and adopted SPIA quote preparation for the retirement Monte Carlo engine.

use crate::tax::brackets::adjusted_ltcg_rate;
use crate::tax::rmd_irmaa::rmd_start_age;
use crate::tax::state_taxes::{compute_state_tax_detailed, StateTaxEvalInput};
use crate::types::{
    AccountBalances, AdoptedRothConversionStrategy, AdoptedSpiaStrategy, FilingStatus,
    FundingOrder, ReturnModelMode, Sex, TaxConfig, TaxRegimeMode, WithdrawalStrategyMode,
    ZERO_BAL_EPS,
};

use super::engine::{resolve_initial_tax_buckets, DEFAULT_CURRENT_YEAR, DEFAULT_SIMULATIONS};
use super::guardrails::js_round;
use super::historical::{
    round_fixed, HistoricalDataSpan, DEFAULT_BLOCK_SIZE_YEARS, HISTORICAL_END_YEAR,
    HISTORICAL_START_YEAR, HISTORICAL_YEARS,
};
use super::strategies::{ltcg_rate_for_marginal, ResolvedSocialSecurity};
use super::types::{
    FiWaterfall, MonteCarloInput, MonteCarloResult, PlanningLifeEvent, SpiaPayoutPricer, SpiaQuote,
    SpiaQuoteRequest,
};

pub(super) fn active_life_events(input: &MonteCarloInput) -> Vec<&PlanningLifeEvent> {
    input
        .life_events
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .filter(|e| e.enabled && e.annual_amount.is_finite() && e.annual_amount != 0.0)
        .collect()
}

pub(super) fn event_delta_at_age(events: &[&PlanningLifeEvent], age: i32) -> f64 {
    let mut sum = 0.0;
    for e in events {
        let lo = e.start_age.min(e.end_age);
        let hi = e.start_age.max(e.end_age);
        if age >= lo && age <= hi {
            sum += e.annual_amount;
        }
    }
    sum
}

pub(super) struct WaterfallCalc {
    pub waterfall: FiWaterfall,
    pub raw_adjusted_fi: f64,
}

pub(super) struct WaterfallArgs<'a> {
    pub annual_spend: f64,
    pub swr: f64,
    pub discount_rate: f64,
    pub ret_age: i32,
    pub end_age: i32,
    pub ss_plan: &'a ResolvedSocialSecurity,
    pub annual_pension: f64,
    pub events: &'a [&'a PlanningLifeEvent],
}

pub(super) fn compute_dynamic_fi_waterfall(args: &WaterfallArgs<'_>) -> WaterfallCalc {
    let raw_gross_fi = args.annual_spend / args.swr;
    let full_annual_guaranteed = args
        .annual_spend
        .min(args.ss_plan.full_annual_benefit() + args.annual_pension);
    let guaranteed_income_offset = full_annual_guaranteed / args.swr;

    let mut pre_ss_bridge_reserve = 0.0;
    let mut life_events_pv_impact = 0.0;
    let ret_years = (args.end_age - args.ret_age).max(0);

    for t in 1..=ret_years {
        let age = args.ret_age + t;
        let active_ss = args.ss_plan.annual_benefit_at_age(age) + args.annual_pension;
        let active_guar = args.annual_spend.min(active_ss);
        let ss_gap = (full_annual_guaranteed - active_guar).max(0.0);
        let df = (1.0 + args.discount_rate).powf(f64::from(t) - 0.5);
        pre_ss_bridge_reserve += ss_gap / df;

        let ev_delta = event_delta_at_age(args.events, age);
        life_events_pv_impact += -ev_delta / df;
    }

    pre_ss_bridge_reserve = guaranteed_income_offset.min(pre_ss_bridge_reserve);
    let raw_adjusted_fi =
        (raw_gross_fi - guaranteed_income_offset + pre_ss_bridge_reserve + life_events_pv_impact)
            .max(0.0);

    WaterfallCalc {
        raw_adjusted_fi,
        waterfall: FiWaterfall {
            gross_fi_number: js_round(raw_gross_fi),
            guaranteed_income_offset: js_round(guaranteed_income_offset),
            pre_ss_bridge_reserve: js_round(pre_ss_bridge_reserve),
            life_events_pv_impact: js_round(life_events_pv_impact),
            adjusted_fi_number: js_round(raw_adjusted_fi),
            annual_guaranteed_income: js_round(full_annual_guaranteed),
            net_annual_withdrawal_post_ss: js_round(
                (args.annual_spend - full_annual_guaranteed).max(0.0),
            ),
        },
    }
}

/// Pre-retirement contribution routing: either proportional to initial bucket shares (legacy)
/// or explicit annual dollar contributions per bucket (falling back to taxable for remainder).
#[derive(Debug, Clone, Copy)]
pub(super) enum ContributionMode {
    Proportional {
        share_taxable: f64,
        share_pre_tax: f64,
        share_roth: f64,
    },
    Explicit {
        pre_tax: f64,
        roth: f64,
        taxable: f64,
    },
}

impl ContributionMode {
    pub(super) fn resolve(
        input: &MonteCarloInput,
        init: AccountBalances,
        annual_contrib: f64,
    ) -> Self {
        let has_explicit = input.annual_pre_tax_contribution.is_some()
            || input.annual_roth_contribution.is_some()
            || input.annual_taxable_contribution.is_some();
        if has_explicit {
            let pre_tax = input.annual_pre_tax_contribution.unwrap_or(0.0).max(0.0);
            let roth = input.annual_roth_contribution.unwrap_or(0.0).max(0.0);
            let taxable = match input.annual_taxable_contribution {
                Some(v) => v.max(0.0),
                None => (annual_contrib - pre_tax - roth).max(0.0),
            };
            Self::Explicit {
                pre_tax,
                roth,
                taxable,
            }
        } else {
            let total = init.total();
            Self::Proportional {
                share_taxable: if total > 0.0 {
                    init.taxable / total
                } else {
                    1.0
                },
                share_pre_tax: if total > 0.0 {
                    init.traditional / total
                } else {
                    0.0
                },
                share_roth: if total > 0.0 { init.roth / total } else { 0.0 },
            }
        }
    }
}

pub(super) fn resolve_tax_config(
    input: &MonteCarloInput,
    has_partner: bool,
    current_year: i32,
    start_age: i32,
    partner_age_start: i32,
) -> (TaxRegimeMode, f64, TaxConfig) {
    let tax_mode = input
        .tax_config
        .as_ref()
        .map_or(TaxRegimeMode::Flat, |c| c.regime_mode);
    let effective_tax_rate = match input.effective_retirement_tax_rate_pct {
        Some(pct) => pct.clamp(0.0, 60.0) / 100.0,
        None => match &input.tax_config {
            Some(cfg) => cfg.flat_effective_rate.clamp(0.0, 0.60),
            None => 0.15,
        },
    };
    let mut resolved_cfg = input.tax_config.clone().unwrap_or_else(|| TaxConfig {
        filing_status: if has_partner {
            FilingStatus::Mfj
        } else {
            FilingStatus::Single
        },
        regime_mode: TaxRegimeMode::Flat,
        flat_effective_rate: effective_tax_rate,
        state_tax_rate: 0.0,
        state_taxes_social_security: false,
        state_code: None,
        local_tax_rate: 0.0,
        include_niit: true,
        include_irmaa: true,
        include_rmd: true,
        embedded_gain_share: 0.40,
        future_tax_rate_shift: 0.0,
        tax_hike_multiplier: 1.0,
        primary_birth_year: (current_year - start_age).clamp(1920, 2010) as u16,
        partner_birth_year: if has_partner {
            Some((current_year - partner_age_start).clamp(1920, 2010) as u16)
        } else {
            None
        },
    });
    if input.effective_retirement_tax_rate_pct.is_some() {
        resolved_cfg.flat_effective_rate = effective_tax_rate;
    }
    (tax_mode, effective_tax_rate, resolved_cfg)
}

/// Computes the effective upfront state + local capital-gains tax rate on Taxable-funded SPIA
/// purchases using 2026 state LTCG schedules when `tax_cfg.state_code` is set.
pub(super) fn resolve_spia_upfront_state_ltcg_rate(
    tax_cfg: &TaxConfig,
    bal: &AccountBalances,
    sp: &AdoptedSpiaStrategy,
    gain_share: f64,
    primary_age: u16,
    partner_age: Option<u16>,
) -> f64 {
    let local_rate = if tax_cfg.local_tax_rate.is_finite() {
        tax_cfg.local_tax_rate.clamp(0.0, 0.20)
    } else {
        0.0
    };
    let Some(code) = tax_cfg.state_code else {
        let flat_state = if tax_cfg.state_tax_rate.is_finite() {
            tax_cfg.state_tax_rate.clamp(0.0, 0.20)
        } else {
            0.0
        };
        return (flat_state + local_rate).clamp(0.0, 0.20);
    };
    if bal.taxable <= ZERO_BAL_EPS {
        return 0.0;
    }
    let target_gross = bal.total().max(0.0) * sp.annuity_share.clamp(0.0, 1.0);
    let funded_taxable = match sp.funding_order {
        FundingOrder::TaxableFirst => target_gross.min(bal.taxable),
        FundingOrder::Optimal | FundingOrder::TradFirst => {
            (target_gross - bal.traditional).max(0.0).min(bal.taxable)
        }
    };
    let realized_gain = funded_taxable * gain_share.clamp(0.0, 1.0);
    if realized_gain <= ZERO_BAL_EPS {
        return 0.0;
    }
    let res = compute_state_tax_detailed(&StateTaxEvalInput {
        state_code: code,
        filing_status: tax_cfg.filing_status,
        ordinary_income: 0.0,
        retirement_ordinary_income: 0.0,
        ltcg_income: realized_gain,
        ss_gross: 0.0,
        federal_taxable_ss: 0.0,
        federal_agi: realized_gain,
        primary_age,
        partner_age,
        local_tax_rate: local_rate,
        next_dollar_is_retirement: Some(false),
    });
    (res.total_state_and_local_tax / realized_gain).clamp(0.0, 0.20)
}

#[derive(Clone, Copy)]
pub(super) struct SpiaExecSetup<'a> {
    pub exec_age: u16,
    pub strategy: &'a AdoptedSpiaStrategy,
    pub quote: SpiaQuote,
    pub fed_ltcg: f64,
}

/// Fully resolved immutable parameters and FI benchmarks for a Monte Carlo run.
pub(super) struct SimulationSetup<'a> {
    pub sims: usize,
    pub start_age: i32,
    pub ret_age: i32,
    pub end_age: i32,
    pub years: usize,
    pub years_to_ret: usize,
    pub has_partner: bool,
    pub partner_age_diff: i32,
    pub max_start_age: i32,
    pub current_year: i32,
    pub discount_rate: f64,
    pub sigma: f64,
    pub log_mu: f64,
    pub swr: f64,
    pub annual_contrib: f64,
    pub annual_spend: f64,
    pub guardrail_spend_floor: f64,
    pub annual_pension: f64,
    pub events: Vec<&'a PlanningLifeEvent>,
    pub ss_plan: ResolvedSocialSecurity,
    pub base_wf: WaterfallCalc,
    pub lean_fi_number: f64,
    pub fat_fi_number: f64,
    pub fi_progress_pct: f64,
    pub gross_fi_progress_pct: f64,
    pub raw_after_tax_assets: f64,
    pub after_tax_fi_progress_pct: f64,
    pub coast_fi_number: f64,
    pub is_coast_fi_reached: bool,
    pub tax_mode: TaxRegimeMode,
    pub tax_cfg: TaxConfig,
    pub rmd_trigger_age: i32,
    pub return_model: ReturnModelMode,
    pub withdrawal_strategy: WithdrawalStrategyMode,
    pub block_size_years: u16,
    pub historical_data_span: Option<HistoricalDataSpan>,
    pub initial_assets: f64,
    pub init_buckets: AccountBalances,
    pub contrib_mode: ContributionMode,
    pub initial_gain_share: f64,
    pub adopted_roth: Option<&'a AdoptedRothConversionStrategy>,
    pub spia_exec_setup: Option<SpiaExecSetup<'a>>,
}

impl<'a> SimulationSetup<'a> {
    pub(super) fn build(input: &'a MonteCarloInput, spia_pricer: &dyn SpiaPayoutPricer) -> Self {
        let sims = input
            .simulations
            .unwrap_or(DEFAULT_SIMULATIONS)
            .clamp(50, 2000);
        let start_age = js_round(input.current_age).clamp(18.0, 95.0) as i32;
        let ret_age =
            js_round(input.target_retirement_age).clamp(f64::from(start_age), 95.0) as i32;
        let end_age =
            js_round(input.life_expectancy_age).clamp(f64::from(ret_age + 1), 105.0) as i32;
        let years = (end_age - start_age) as usize;
        let years_to_ret = (ret_age - start_age).max(0) as usize;

        let has_partner = input.partner_age.is_some_and(f64::is_finite);
        let partner_age_start = match input.partner_age {
            Some(pa) if pa.is_finite() => js_round(pa).clamp(18.0, 95.0) as i32,
            _ => start_age,
        };
        let partner_age_diff = partner_age_start - start_age;
        let max_start_age = if has_partner {
            start_age.max(partner_age_start)
        } else {
            start_age
        };
        let current_year = input.current_year.unwrap_or(DEFAULT_CURRENT_YEAR);

        let r_mean = input.expected_real_return_pct / 100.0;
        let discount_rate = r_mean.max(0.005);
        let sigma = (input.return_volatility_pct / 100.0).max(0.001);
        let log_mu = (1.0 + r_mean).max(0.1).ln() - 0.5 * sigma * sigma;
        let swr = (input.safe_withdrawal_rate_pct / 100.0).max(0.01);
        let annual_contrib = input.monthly_savings_contribution.max(0.0) * 12.0;
        let annual_spend = input.annual_retirement_spend.max(0.0);
        let annual_pension = input.annual_pension_or_other_income.unwrap_or(0.0).max(0.0);

        let events = active_life_events(input);
        let adopted_ss = input
            .adopted_strategies
            .as_ref()
            .and_then(|s| s.social_security.as_ref());
        let ss_plan = ResolvedSocialSecurity::resolve(
            input.social_security_monthly_est,
            js_round(input.social_security_start_age) as i32,
            input.partner_social_security_monthly_est.unwrap_or(0.0),
            js_round(input.partner_social_security_start_age.unwrap_or(67.0)) as i32,
            partner_age_diff,
            end_age,
            adopted_ss,
        );

        let base_wf = compute_dynamic_fi_waterfall(&WaterfallArgs {
            annual_spend,
            swr,
            discount_rate,
            ret_age,
            end_age,
            ss_plan: &ss_plan,
            annual_pension,
            events: &events,
        });
        let gross_fi_number = base_wf.waterfall.gross_fi_number;
        let fi_number = base_wf.waterfall.adjusted_fi_number;
        let fi_progress_pct = if fi_number > 0.0 {
            ((input.current_invested_assets / fi_number) * 100.0).min(999.0)
        } else {
            100.0
        };
        let gross_fi_progress_pct = if gross_fi_number > 0.0 {
            ((input.current_invested_assets / gross_fi_number) * 100.0).min(999.0)
        } else {
            100.0
        };

        let lean_spend = match input.essential_annual_spend {
            Some(v) if v > 0.0 => annual_spend.min(v),
            _ => annual_spend * 0.75,
        };
        let guardrail_spend_floor = match input.essential_annual_spend {
            Some(v) if v.is_finite() && v > 0.0 => v.clamp(annual_spend * 0.65, annual_spend),
            _ => annual_spend * 0.75,
        };
        let lean_fi_number = compute_dynamic_fi_waterfall(&WaterfallArgs {
            annual_spend: lean_spend,
            swr,
            discount_rate,
            ret_age,
            end_age,
            ss_plan: &ss_plan,
            annual_pension,
            events: &events,
        })
        .waterfall
        .adjusted_fi_number;
        let fat_fi_number = compute_dynamic_fi_waterfall(&WaterfallArgs {
            annual_spend: annual_spend * 1.25,
            swr,
            discount_rate,
            ret_age,
            end_age,
            ss_plan: &ss_plan,
            annual_pension,
            events: &events,
        })
        .waterfall
        .adjusted_fi_number;

        let mut pre_ret_events_pv = 0.0;
        for y in 1..=years_to_ret {
            let ev_delta = event_delta_at_age(&events, start_age + y as i32);
            if ev_delta != 0.0 {
                pre_ret_events_pv += -ev_delta / (1.0 + discount_rate).powf(y as f64 - 0.5);
            }
        }
        let coast_fi_number = (base_wf.raw_adjusted_fi
            / (1.0 + r_mean).max(1.001).powi(years_to_ret as i32)
            + pre_ret_events_pv)
            .max(0.0);
        let is_coast_fi_reached = input.current_invested_assets >= coast_fi_number;

        let (tax_mode, tax_rate, tax_cfg) = resolve_tax_config(
            input,
            has_partner,
            current_year,
            start_age,
            partner_age_start,
        );
        let pre_tax_init = input.retirement_pre_tax_assets.unwrap_or(0.0).max(0.0);
        let raw_after_tax_assets =
            (input.current_invested_assets - pre_tax_init * tax_rate).max(0.0);
        let after_tax_fi_progress_pct = if fi_number > 0.0 {
            ((raw_after_tax_assets / fi_number) * 100.0).min(999.0)
        } else {
            100.0
        };

        let return_model = input.return_model.unwrap_or(ReturnModelMode::Parametric);
        let withdrawal_strategy = input
            .withdrawal_strategy
            .unwrap_or(WithdrawalStrategyMode::FixedReal);
        let block_size_years = input
            .block_size_years
            .unwrap_or(DEFAULT_BLOCK_SIZE_YEARS)
            .clamp(1, 10);
        let historical_data_span =
            (return_model == ReturnModelMode::BlockBootstrap).then_some(HistoricalDataSpan {
                start_year: HISTORICAL_START_YEAR,
                end_year: HISTORICAL_END_YEAR,
                years: HISTORICAL_YEARS as u16,
                block_size_years,
            });

        let adopted_spia = input
            .adopted_strategies
            .as_ref()
            .and_then(|s| s.spia.as_ref())
            .filter(|sp| sp.enabled && sp.annuity_share > 0.0);
        let adopted_roth = input
            .adopted_strategies
            .as_ref()
            .and_then(|s| s.roth_conversion.as_ref())
            .filter(|rc| rc.enabled);
        let preserve_buckets = tax_mode == TaxRegimeMode::Progressive
            || adopted_spia.is_some()
            || adopted_roth.is_some();

        let initial_assets = input.current_invested_assets.max(0.0);
        let init_buckets = resolve_initial_tax_buckets(input, tax_rate, preserve_buckets);
        let contrib_mode = ContributionMode::resolve(input, init_buckets, annual_contrib);
        let initial_gain_share = if tax_cfg.embedded_gain_share.is_finite() {
            tax_cfg.embedded_gain_share.clamp(0.0, 1.0)
        } else {
            0.40
        };
        let rmd_trigger_age = i32::from(rmd_start_age(tax_cfg.primary_birth_year));

        let spia_exec_setup = adopted_spia.and_then(|sp| {
            let exec_age = sp.purchase_age.max(start_age as u16);
            if i32::from(exec_age) >= end_age {
                return None;
            }
            let partner_purchase_age = if has_partner {
                let s_age = i32::from(exec_age) + partner_age_diff;
                (s_age > 0).then_some(s_age as u16)
            } else {
                None
            };
            let quote = spia_pricer.quote(&SpiaQuoteRequest {
                purchase_age: exec_age,
                partner_purchase_age,
                primary_sex: sp.primary_sex.unwrap_or(Sex::Unisex),
                partner_sex: sp.partner_sex.unwrap_or(Sex::Unisex),
                survivor_pct: sp.survivor_pct,
                cola_mode: sp.cola_mode,
                period_certain_years: sp.period_certain_years,
                insurer_load: sp.insurer_load,
            });
            let fed_ltcg = if tax_mode == TaxRegimeMode::Progressive {
                adjusted_ltcg_rate(ltcg_rate_for_marginal(0.22), &tax_cfg)
            } else {
                let marginal_for_ltcg = if input.effective_retirement_tax_rate_pct.is_some() {
                    tax_rate
                } else {
                    0.22
                };
                ltcg_rate_for_marginal(marginal_for_ltcg)
            };
            Some(SpiaExecSetup {
                exec_age,
                strategy: sp,
                quote,
                fed_ltcg,
            })
        });

        Self {
            sims,
            start_age,
            ret_age,
            end_age,
            years,
            years_to_ret,
            has_partner,
            partner_age_diff,
            max_start_age,
            current_year,
            discount_rate,
            sigma,
            log_mu,
            swr,
            annual_contrib,
            annual_spend,
            guardrail_spend_floor,
            annual_pension,
            events,
            ss_plan,
            base_wf,
            lean_fi_number,
            fat_fi_number,
            fi_progress_pct,
            gross_fi_progress_pct,
            raw_after_tax_assets,
            after_tax_fi_progress_pct,
            coast_fi_number,
            is_coast_fi_reached,
            tax_mode,
            tax_cfg,
            rmd_trigger_age,
            return_model,
            withdrawal_strategy,
            block_size_years,
            historical_data_span,
            initial_assets,
            init_buckets,
            contrib_mode,
            initial_gain_share,
            adopted_roth,
            spia_exec_setup,
        }
    }

    pub(super) fn into_skip_simulation_result(self) -> MonteCarloResult {
        MonteCarloResult {
            gross_fi_number: self.base_wf.waterfall.gross_fi_number,
            fi_number: self.base_wf.waterfall.adjusted_fi_number,
            fi_waterfall: self.base_wf.waterfall,
            lean_fi_number: self.lean_fi_number,
            fat_fi_number: self.fat_fi_number,
            fi_progress_pct: round_fixed(self.fi_progress_pct, 1),
            gross_fi_progress_pct: round_fixed(self.gross_fi_progress_pct, 1),
            after_tax_invested_assets: js_round(self.raw_after_tax_assets),
            after_tax_fi_progress_pct: round_fixed(self.after_tax_fi_progress_pct, 1),
            coast_fi_number: js_round(self.coast_fi_number),
            is_coast_fi_reached: self.is_coast_fi_reached,
            projected_fi_age_p50: None,
            projected_fi_year_p50: None,
            projected_fi_age_p25: None,
            projected_fi_age_p75: None,
            years_to_fi_p50: None,
            success_rate_pct: 0.0,
            median_at_retirement: 0.0,
            median_at_end: 0.0,
            p10_at_end: 0.0,
            p90_at_end: 0.0,
            series: Vec::new(),
            return_model: self.return_model,
            historical_data_span: self.historical_data_span,
            withdrawal_strategy: self.withdrawal_strategy,
            guardrails: None,
            sensitivity: None,
            tax_mode: self.tax_mode,
            tax_summary: None,
            projected_buckets_at_retirement: None,
            spia_summary: None,
        }
    }
}
