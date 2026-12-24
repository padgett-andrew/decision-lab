//! Post-loop Monte Carlo percentile aggregation, sensitivity sweeps, SPIA/bucket summaries,
//! and standalone pre-retirement 3-bucket projection.

use crate::tax::rmd_irmaa::{rmd_start_age, IrmaaLookbackBuffer};
use crate::types::{AccountBalances, ReturnModelMode, TaxRegimeMode, ZERO_BAL_EPS};

use super::engine::{
    resolve_initial_tax_buckets, run_monte_carlo_retirement_with_hooks, sample_year_returns,
    shift_adopted_strategies_for_retire_age, Mulberry32, DEFAULT_CURRENT_YEAR,
    DEFAULT_MONTE_CARLO_SEED, DEFAULT_SIMULATIONS,
};
use super::guardrails::{js_round, sorted_percentile, summarize_guardrails_tracker};
use super::historical::{
    create_circular_block_bootstrap_state, infer_historical_weights_from_return, round_fixed,
    DEFAULT_BLOCK_SIZE_YEARS,
};
use super::setup::{
    active_life_events, compute_dynamic_fi_waterfall, event_delta_at_age, resolve_tax_config,
    ContributionMode, SimulationSetup, WaterfallArgs,
};
use super::step::SimPaths;
use super::strategies::{ActiveSpiaContract, FlatTaxSolver, ProgressiveTaxSolver};
use super::types::{
    AnnualTaxSolver, AnnualTaxYearRequest, MonteCarloInput, MonteCarloResult,
    MonteCarloScenarioSnapshot, MonteCarloSensitivity, MonteCarloSpiaSummary, MonteCarloYearPoint,
    ProjectedBucketsSummary, SpiaPayoutPricer,
};

pub(super) fn summarize_projected_buckets(
    taxable: &[f64],
    pre_tax: &[f64],
    roth: &[f64],
) -> ProjectedBucketsSummary {
    let mut t_sorted = taxable.to_vec();
    let mut pt_sorted = pre_tax.to_vec();
    let mut rt_sorted = roth.to_vec();
    t_sorted.sort_by(f64::total_cmp);
    pt_sorted.sort_by(f64::total_cmp);
    rt_sorted.sort_by(f64::total_cmp);

    let at = |p: f64| AccountBalances {
        traditional: js_round(sorted_percentile(&pt_sorted, p)),
        taxable: js_round(sorted_percentile(&t_sorted, p)),
        roth: js_round(sorted_percentile(&rt_sorted, p)),
    };

    ProjectedBucketsSummary {
        p25: at(0.25),
        p50: at(0.50),
        p75: at(0.75),
    }
}

pub(super) fn summarize_spia_contracts(
    exec_age: u16,
    contracts: &[ActiveSpiaContract],
) -> MonteCarloSpiaSummary {
    let mut premiums: Vec<f64> = contracts.iter().map(|c| c.premium_paid).collect();
    let mut incomes: Vec<f64> = contracts
        .iter()
        .map(|c| c.trad_initial_income + c.taxable_initial_income + c.roth_initial_income)
        .collect();
    let mut trads: Vec<f64> = contracts.iter().map(|c| c.funded_traditional).collect();
    let mut taxables: Vec<f64> = contracts.iter().map(|c| c.funded_taxable).collect();
    let mut roths: Vec<f64> = contracts.iter().map(|c| c.funded_roth).collect();
    let mut taxes: Vec<f64> = contracts
        .iter()
        .map(|c| c.upfront_fed_tax + c.upfront_state_tax)
        .collect();

    for v in [
        &mut premiums,
        &mut incomes,
        &mut trads,
        &mut taxables,
        &mut roths,
        &mut taxes,
    ] {
        v.sort_by(f64::total_cmp);
    }

    MonteCarloSpiaSummary {
        executed_purchase_age: exec_age,
        premium_paid: js_round(sorted_percentile(&premiums, 0.5)),
        initial_annual_real_income: js_round(sorted_percentile(&incomes, 0.5)),
        funded_traditional: js_round(sorted_percentile(&trads, 0.5)),
        funded_taxable: js_round(sorted_percentile(&taxables, 0.5)),
        funded_roth: js_round(sorted_percentile(&roths, 0.5)),
        upfront_tax_paid: js_round(sorted_percentile(&taxes, 0.5)),
    }
}

fn build_sensitivity(
    input: &MonteCarloInput,
    setup: &SimulationSetup<'_>,
    success_rate_pct: f64,
    fi_age_p50: Option<i32>,
    median_at_retirement: f64,
    solver: &dyn AnnualTaxSolver,
    spia_pricer: &dyn SpiaPayoutPricer,
) -> MonteCarloSensitivity {
    let snap = |res: &MonteCarloResult| MonteCarloScenarioSnapshot {
        fi_number: res.fi_number,
        success_rate_pct: res.success_rate_pct,
        fi_age_p50: res.projected_fi_age_p50,
        median_at_retirement: res.median_at_retirement,
    };
    let run_variant = |patch: &dyn Fn(&mut MonteCarloInput)| {
        let mut variant = input.clone();
        patch(&mut variant);
        variant.simulations = Some(setup.sims.min(200));
        variant.skip_sensitivity = true;
        run_monte_carlo_retirement_with_hooks(&variant, solver, spia_pricer)
    };

    let swr_35_wf = compute_dynamic_fi_waterfall(&WaterfallArgs {
        annual_spend: setup.annual_spend,
        swr: 0.035,
        discount_rate: setup.discount_rate,
        ret_age: setup.ret_age,
        end_age: setup.end_age,
        ss_plan: &setup.ss_plan,
        annual_pension: setup.annual_pension,
        events: &setup.events,
    });
    let swr_45_wf = compute_dynamic_fi_waterfall(&WaterfallArgs {
        annual_spend: setup.annual_spend,
        swr: 0.045,
        discount_rate: setup.discount_rate,
        ret_age: setup.ret_age,
        end_age: setup.end_age,
        ss_plan: &setup.ss_plan,
        annual_pension: setup.annual_pension,
        events: &setup.events,
    });

    MonteCarloSensitivity {
        spend_minus_15: snap(&run_variant(&|v| {
            v.annual_retirement_spend = setup.annual_spend * 0.85;
        })),
        baseline: MonteCarloScenarioSnapshot {
            fi_number: setup.base_wf.waterfall.adjusted_fi_number,
            success_rate_pct,
            fi_age_p50,
            median_at_retirement,
        },
        spend_plus_15: snap(&run_variant(&|v| {
            v.annual_retirement_spend = setup.annual_spend * 1.15;
        })),
        retire_3_yrs_earlier: snap(&run_variant(&|v| {
            let new_ret = (setup.ret_age - 3).max(setup.start_age);
            v.target_retirement_age = f64::from(new_ret);
            if let Some(adopted) = v.adopted_strategies.as_mut() {
                shift_adopted_strategies_for_retire_age(
                    adopted,
                    setup.ret_age.max(0) as u16,
                    new_ret.max(0) as u16,
                );
            }
        })),
        retire_3_yrs_later: snap(&run_variant(&|v| {
            let new_ret = (setup.ret_age + 3).min(setup.end_age - 1);
            v.target_retirement_age = f64::from(new_ret);
            if let Some(adopted) = v.adopted_strategies.as_mut() {
                shift_adopted_strategies_for_retire_age(
                    adopted,
                    setup.ret_age.max(0) as u16,
                    new_ret.max(0) as u16,
                );
            }
        })),
        swr_35_fi_number: swr_35_wf.waterfall.adjusted_fi_number,
        swr_45_fi_number: swr_45_wf.waterfall.adjusted_fi_number,
    }
}

pub(super) fn finalize_monte_carlo_result(
    input: &MonteCarloInput,
    setup: &SimulationSetup<'_>,
    mut paths: SimPaths,
    solver: &dyn AnnualTaxSolver,
    spia_pricer: &dyn SpiaPayoutPricer,
) -> MonteCarloResult {
    let fi_number = setup.base_wf.waterfall.adjusted_fi_number;
    let end_row_slice: &[f64] = match paths.yearly_balances.as_ref() {
        Some(grid) => &grid[setup.years],
        None => &paths.cur_row,
    };
    let survivors = end_row_slice.iter().filter(|&&v| v > 0.0).count();
    let success_rate_pct = round_fixed((survivors as f64 / setup.sims as f64) * 100.0, 1);
    let guardrails = paths
        .guardrails_tracker
        .as_ref()
        .map(|gr| summarize_guardrails_tracker(gr, end_row_slice));
    let tax_summary = Some(paths.tax_tracker.summarize());
    let spia_summary = if paths.spia_executed {
        setup
            .spia_exec_setup
            .map(|sp| summarize_spia_contracts(sp.exec_age, &paths.spia_contracts))
    } else {
        None
    };

    let mut series = Vec::new();
    let median_at_retirement: f64;
    let median_at_end: f64;
    let p10_at_end: f64;
    let p90_at_end: f64;
    let mut fi_pt_p50: Option<MonteCarloYearPoint> = None;
    let mut fi_pt_p25: Option<MonteCarloYearPoint> = None;
    let mut fi_pt_p75: Option<MonteCarloYearPoint> = None;

    if let Some(mut grid) = paths.yearly_balances {
        series = Vec::with_capacity(setup.years + 1);
        for (y, row) in grid.iter_mut().enumerate() {
            row.sort_by(f64::total_cmp);
            series.push(MonteCarloYearPoint {
                age: setup.start_age + y as i32,
                year: setup.current_year + y as i32,
                p10: js_round(sorted_percentile(row, 0.1)),
                p25: js_round(sorted_percentile(row, 0.25)),
                p50: js_round(sorted_percentile(row, 0.5)),
                p75: js_round(sorted_percentile(row, 0.75)),
                p90: js_round(sorted_percentile(row, 0.9)),
            });
        }
        let ret_point = series
            .get(setup.years_to_ret)
            .copied()
            .unwrap_or_else(|| *series.last().expect("series non-empty"));
        let end_point = *series.last().expect("series non-empty");
        median_at_retirement = ret_point.p50;
        median_at_end = end_point.p50;
        p10_at_end = end_point.p10;
        p90_at_end = end_point.p90;
        fi_pt_p50 = series.iter().copied().find(|p| p.p50 >= fi_number);
        fi_pt_p25 = series.iter().copied().find(|p| p.p25 >= fi_number);
        fi_pt_p75 = series.iter().copied().find(|p| p.p75 >= fi_number);
    } else {
        paths.cur_row.sort_by(f64::total_cmp);
        median_at_end = js_round(sorted_percentile(&paths.cur_row, 0.5));
        p10_at_end = js_round(sorted_percentile(&paths.cur_row, 0.1));
        p90_at_end = js_round(sorted_percentile(&paths.cur_row, 0.9));
        median_at_retirement = match paths.ret_row_for_skip.as_mut() {
            Some(ret_row) if setup.years_to_ret <= setup.years => {
                ret_row.sort_by(f64::total_cmp);
                js_round(sorted_percentile(ret_row, 0.5))
            }
            _ => median_at_end,
        };
    }

    let sensitivity = (!input.skip_sensitivity).then(|| {
        build_sensitivity(
            input,
            setup,
            success_rate_pct,
            fi_pt_p50.map(|p| p.age),
            median_at_retirement,
            solver,
            spia_pricer,
        )
    });

    MonteCarloResult {
        gross_fi_number: setup.base_wf.waterfall.gross_fi_number,
        fi_number,
        fi_waterfall: setup.base_wf.waterfall,
        lean_fi_number: setup.lean_fi_number,
        fat_fi_number: setup.fat_fi_number,
        fi_progress_pct: round_fixed(setup.fi_progress_pct, 1),
        gross_fi_progress_pct: round_fixed(setup.gross_fi_progress_pct, 1),
        after_tax_invested_assets: js_round(setup.raw_after_tax_assets),
        after_tax_fi_progress_pct: round_fixed(setup.after_tax_fi_progress_pct, 1),
        coast_fi_number: js_round(setup.coast_fi_number),
        is_coast_fi_reached: setup.is_coast_fi_reached,
        projected_fi_age_p50: fi_pt_p50.map(|p| p.age),
        projected_fi_year_p50: fi_pt_p50.map(|p| p.year),
        projected_fi_age_p25: fi_pt_p25.map(|p| p.age),
        projected_fi_age_p75: fi_pt_p75.map(|p| p.age),
        years_to_fi_p50: fi_pt_p50.map(|p| (p.age - setup.start_age).max(0)),
        success_rate_pct,
        median_at_retirement,
        median_at_end,
        p10_at_end,
        p90_at_end,
        series,
        return_model: setup.return_model,
        historical_data_span: setup.historical_data_span,
        withdrawal_strategy: setup.withdrawal_strategy,
        guardrails,
        sensitivity,
        tax_mode: setup.tax_mode,
        tax_summary,
        projected_buckets_at_retirement: paths.projected_buckets_at_retirement,
        spia_summary,
    }
}

/// Projects pre-retirement 3-bucket balances (`traditional`, `taxable`, `roth`) forward from
/// `current_age` to `target_age` (defaulting to `input.target_retirement_age`), returning
/// `{ p25, p50, p75 }` `AccountBalances`.
#[must_use]
pub fn project_pre_retirement_buckets(
    input: &MonteCarloInput,
    target_age: Option<u16>,
) -> ProjectedBucketsSummary {
    let tax_mode = input
        .tax_config
        .as_ref()
        .map_or(TaxRegimeMode::Flat, |c| c.regime_mode);
    match tax_mode {
        TaxRegimeMode::Progressive => {
            project_pre_retirement_buckets_with_solver(input, target_age, &ProgressiveTaxSolver)
        }
        TaxRegimeMode::Flat => {
            project_pre_retirement_buckets_with_solver(input, target_age, &FlatTaxSolver)
        }
    }
}

/// Same as [`project_pre_retirement_buckets`] with a pluggable [`AnnualTaxSolver`].
#[must_use]
pub fn project_pre_retirement_buckets_with_solver(
    input: &MonteCarloInput,
    target_age: Option<u16>,
    solver: &dyn AnnualTaxSolver,
) -> ProjectedBucketsSummary {
    let sims = input
        .simulations
        .unwrap_or(DEFAULT_SIMULATIONS)
        .clamp(50, 2000);
    let start_age = js_round(input.current_age).clamp(18.0, 95.0) as i32;
    let ret_age = js_round(input.target_retirement_age).clamp(f64::from(start_age), 95.0) as i32;
    let end_age = js_round(input.life_expectancy_age).clamp(f64::from(ret_age + 1), 105.0) as i32;
    let tgt_age = target_age
        .map(i32::from)
        .unwrap_or(ret_age)
        .clamp(start_age, end_age);
    let horizon = (tgt_age - start_age).max(0) as usize;

    let has_partner = input.partner_age.is_some_and(f64::is_finite);
    let partner_age_start = match input.partner_age {
        Some(pa) if pa.is_finite() => js_round(pa).clamp(18.0, 95.0) as i32,
        _ => start_age,
    };
    let partner_age_diff = partner_age_start - start_age;
    let current_year = input.current_year.unwrap_or(DEFAULT_CURRENT_YEAR);
    let (tax_mode, tax_rate, tax_cfg) = resolve_tax_config(
        input,
        has_partner,
        current_year,
        start_age,
        partner_age_start,
    );

    let init = resolve_initial_tax_buckets(input, tax_rate, true);
    if horizon == 0 {
        let rounded = AccountBalances {
            traditional: js_round(init.traditional),
            taxable: js_round(init.taxable),
            roth: js_round(init.roth),
        };
        return ProjectedBucketsSummary {
            p25: rounded,
            p50: rounded,
            p75: rounded,
        };
    }

    let r_mean = input.expected_real_return_pct / 100.0;
    let sigma = (input.return_volatility_pct / 100.0).max(0.001);
    let log_mu = (1.0 + r_mean).max(0.1).ln() - 0.5 * sigma * sigma;
    let annual_contrib = input.monthly_savings_contribution.max(0.0) * 12.0;
    let events = active_life_events(input);
    let contrib_mode = ContributionMode::resolve(input, init, annual_contrib);

    let return_model = input.return_model.unwrap_or(ReturnModelMode::Parametric);
    let block_size = input
        .block_size_years
        .unwrap_or(DEFAULT_BLOCK_SIZE_YEARS)
        .clamp(1, 10);
    let mut bootstrap = if return_model == ReturnModelMode::BlockBootstrap {
        let weights = input.portfolio_weights.unwrap_or_else(|| {
            infer_historical_weights_from_return(input.expected_real_return_pct)
        });
        Some(create_circular_block_bootstrap_state(
            sims, &weights, block_size,
        ))
    } else {
        None
    };

    let mut rng = Mulberry32::new(input.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED));
    let mut taxable = vec![init.taxable; sims];
    let mut pre_tax = vec![init.traditional; sims];
    let mut roth = vec![init.roth; sims];
    let mut return_buf = vec![0.0; sims];
    let mut cpi_buf = vec![0.0; sims];
    let mut irmaa_buffers = vec![IrmaaLookbackBuffer::new(0.0); sims];
    let max_start_age = if has_partner {
        start_age.max(partner_age_start)
    } else {
        start_age
    };
    let rmd_trigger_age = i32::from(rmd_start_age(tax_cfg.primary_birth_year));
    let adopted_roth = input
        .adopted_strategies
        .as_ref()
        .and_then(|s| s.roth_conversion.as_ref())
        .filter(|r| r.enabled);

    for y in 1..=horizon {
        let age = start_age + y as i32;
        let ev_delta = event_delta_at_age(&events, age);
        let active_rc = adopted_roth.filter(|rc| {
            let lo = i32::from(rc.start_age.min(rc.end_age));
            let hi = i32::from(rc.start_age.max(rc.end_age));
            age >= lo && age <= hi
        });
        let p_age_opt = if has_partner && (age + partner_age_diff) <= end_age {
            Some((age + partner_age_diff).max(0) as u16)
        } else {
            None
        };
        let use_recorded_irmaa = y > 2 || max_start_age < 63;
        let rmd_due =
            tax_mode == TaxRegimeMode::Progressive && tax_cfg.include_rmd && age >= rmd_trigger_age;

        sample_year_returns(
            sims,
            log_mu,
            sigma,
            &mut rng,
            bootstrap.as_mut(),
            &mut return_buf,
            &mut cpi_buf,
        );

        for s in 0..sims {
            let prev_pt = pre_tax[s];
            let growth = (1.0 + return_buf[s]).max(0.05);
            let mut t = taxable[s] * growth;
            let mut pt = prev_pt * growth;
            let mut rt = roth[s] * growth;
            let mut outflow_need = 0.0;

            match contrib_mode {
                ContributionMode::Proportional {
                    share_taxable,
                    share_pre_tax,
                    share_roth,
                } => {
                    let net_add = annual_contrib + ev_delta;
                    if net_add >= 0.0 {
                        t += net_add * share_taxable;
                        pt += net_add * share_pre_tax;
                        rt += net_add * share_roth;
                    } else {
                        outflow_need = -net_add;
                    }
                }
                ContributionMode::Explicit {
                    pre_tax: c_pt,
                    roth: c_rt,
                    taxable: c_tx,
                } => {
                    pt += c_pt;
                    rt += c_rt;
                    t += c_tx;
                    if ev_delta >= 0.0 {
                        t += ev_delta;
                    } else {
                        outflow_need = -ev_delta;
                    }
                }
            }

            let needs_rmd = rmd_due && prev_pt > ZERO_BAL_EPS;
            if outflow_need > 0.0 || active_rc.is_some() || needs_rmd {
                let lookback = use_recorded_irmaa.then(|| irmaa_buffers[s].lookback_magi());
                let req = AnnualTaxYearRequest {
                    primary_age: age.max(0) as u16,
                    partner_age: p_age_opt,
                    balances: AccountBalances {
                        traditional: pt,
                        taxable: t,
                        roth: rt,
                    },
                    prior_year_end_traditional: prev_pt,
                    target_after_tax_spend: outflow_need,
                    social_security_gross: 0.0,
                    ordinary_income_gross: 0.0,
                    tax_free_income: 0.0,
                    life_event_delta: 0.0,
                    is_retired: false,
                    roth_conversion: active_rc,
                    irmaa_lookback_magi: lookback,
                    tax_config: &tax_cfg,
                };
                let out = solver.solve_year(&req);
                t = out.balances.taxable;
                pt = out.balances.traditional;
                rt = out.balances.roth;
                irmaa_buffers[s].record_year(out.magi);
            } else {
                irmaa_buffers[s].record_year(0.0);
            }

            taxable[s] = t.max(0.0);
            pre_tax[s] = pt.max(0.0);
            roth[s] = rt.max(0.0);
        }
    }

    summarize_projected_buckets(&taxable, &pre_tax, &roth)
}
