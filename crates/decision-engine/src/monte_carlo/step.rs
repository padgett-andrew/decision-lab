//! Per-year path evolution (SPIA execution, accumulation, retirement guardrails,
//! progressive/flat tax solving, IRMAA lookback, and dynamic taxable cost-basis tracking).

use crate::tax::rmd_irmaa::IrmaaLookbackBuffer;
use crate::types::{
    AccountBalances, AdoptedRothConversionStrategy, ReturnModelMode, TaxConfig, TaxRegimeMode,
    WithdrawalStrategyMode, ZERO_BAL_EPS,
};

use super::aggregation::summarize_projected_buckets;
use super::engine::{sample_year_returns, Mulberry32, DEFAULT_MONTE_CARLO_SEED};
use super::guardrails::{
    create_guardrails_tracker, evaluate_guyton_klinger_year, js_round, sorted_percentile,
    GuardrailYearInput, GuardrailsPathTracker,
};
use super::historical::{
    create_circular_block_bootstrap_state, infer_historical_weights_from_return, round_fixed,
    CircularBlockBootstrapState,
};
use super::setup::{
    event_delta_at_age, resolve_spia_upfront_state_ltcg_rate, ContributionMode, SimulationSetup,
};
use super::strategies::ActiveSpiaContract;
use super::types::{
    AnnualTaxSolver, AnnualTaxYearOutcome, AnnualTaxYearRequest, MonteCarloInput,
    MonteCarloTaxSummary, ProjectedBucketsSummary,
};

pub(super) struct TaxPathTracker {
    pub fed_tax: Vec<f64>,
    pub state_tax: Vec<f64>,
    pub irmaa: Vec<f64>,
    pub gross_income: Vec<f64>,
    pub peak_marginal: Vec<f64>,
    pub rmd_total: Vec<f64>,
    pub roth_converted: Vec<f64>,
    pub hit_irmaa: Vec<bool>,
    pub pv_total_tax: Vec<f64>,
}

impl TaxPathTracker {
    pub(super) fn new(sims: usize) -> Self {
        Self {
            fed_tax: vec![0.0; sims],
            state_tax: vec![0.0; sims],
            irmaa: vec![0.0; sims],
            gross_income: vec![0.0; sims],
            peak_marginal: vec![0.0; sims],
            rmd_total: vec![0.0; sims],
            roth_converted: vec![0.0; sims],
            hit_irmaa: vec![false; sims],
            pv_total_tax: vec![0.0; sims],
        }
    }

    pub(super) fn record(&mut self, s: usize, out: &AnnualTaxYearOutcome, pv_factor: f64) {
        self.fed_tax[s] += out.federal_tax;
        self.state_tax[s] += out.state_tax;
        self.irmaa[s] += out.irmaa;
        self.pv_total_tax[s] += (out.federal_tax + out.state_tax + out.irmaa) * pv_factor;
        self.gross_income[s] += out.gross_income;
        if out.marginal_rate > self.peak_marginal[s] {
            self.peak_marginal[s] = out.marginal_rate;
        }
        self.rmd_total[s] += out.rmd_taken;
        self.roth_converted[s] += out.roth_converted;
        if out.hit_irmaa {
            self.hit_irmaa[s] = true;
        }
    }

    pub(super) fn median_pv_total_tax(&self) -> f64 {
        let mut pv = self.pv_total_tax.clone();
        pv.sort_by(f64::total_cmp);
        js_round(sorted_percentile(&pv, 0.5))
    }

    pub(super) fn summarize(&self) -> MonteCarloTaxSummary {
        let sims = self.fed_tax.len();
        let mut fed = self.fed_tax.clone();
        let mut state = self.state_tax.clone();
        let mut irmaa = self.irmaa.clone();
        let mut total: Vec<f64> = (0..sims)
            .map(|s| self.fed_tax[s] + self.state_tax[s] + self.irmaa[s])
            .collect();
        let mut eff_rates: Vec<f64> = (0..sims)
            .map(|s| {
                let g = self.gross_income[s];
                if g > 0.0 {
                    (total[s] / g) * 100.0
                } else {
                    0.0
                }
            })
            .collect();
        let mut peak_m = self.peak_marginal.clone();
        let mut rmd = self.rmd_total.clone();
        let mut roth_c = self.roth_converted.clone();

        fed.sort_by(f64::total_cmp);
        state.sort_by(f64::total_cmp);
        irmaa.sort_by(f64::total_cmp);
        total.sort_by(f64::total_cmp);
        eff_rates.sort_by(f64::total_cmp);
        peak_m.sort_by(f64::total_cmp);
        rmd.sort_by(f64::total_cmp);
        roth_c.sort_by(f64::total_cmp);

        let irmaa_paths = self.hit_irmaa.iter().filter(|&&h| h).count();
        let denom = sims.max(1) as f64;

        MonteCarloTaxSummary {
            median_lifetime_federal_tax: js_round(sorted_percentile(&fed, 0.5)),
            median_lifetime_state_tax: js_round(sorted_percentile(&state, 0.5)),
            median_lifetime_irmaa: js_round(sorted_percentile(&irmaa, 0.5)),
            median_total_lifetime_tax: js_round(sorted_percentile(&total, 0.5)),
            median_effective_tax_rate_pct: round_fixed(sorted_percentile(&eff_rates, 0.5), 1),
            median_peak_marginal_rate_pct: round_fixed(sorted_percentile(&peak_m, 0.5) * 100.0, 1),
            median_lifetime_rmd_total: js_round(sorted_percentile(&rmd, 0.5)),
            median_lifetime_roth_converted: js_round(sorted_percentile(&roth_c, 0.5)),
            pct_paths_hit_irmaa: round_fixed((irmaa_paths as f64 / denom) * 100.0, 1),
        }
    }
}

/// Mutable path-level state arrays evolved across the Monte Carlo horizon.
pub(super) struct SimPaths {
    pub rng: Mulberry32,
    pub taxable: Vec<f64>,
    pub pre_tax: Vec<f64>,
    pub roth: Vec<f64>,
    pub taxable_basis: Vec<f64>,
    pub path_gain_share: Vec<f64>,
    pub bootstrap: Option<CircularBlockBootstrapState>,
    pub return_buf: Vec<f64>,
    pub cpi_buf: Vec<f64>,
    pub guardrails_tracker: Option<GuardrailsPathTracker>,
    pub tax_tracker: TaxPathTracker,
    pub irmaa_buffers: Vec<IrmaaLookbackBuffer>,
    pub spia_ltcg_this_year: Vec<f64>,
    pub spia_contracts: Vec<ActiveSpiaContract>,
    pub spia_executed: bool,
    pub projected_buckets_at_retirement: Option<ProjectedBucketsSummary>,
    pub cur_row: Vec<f64>,
    pub ret_row_for_skip: Option<Vec<f64>>,
    pub yearly_balances: Option<Vec<Vec<f64>>>,
}

struct YearStepCtx<'a> {
    age: i32,
    is_retired: bool,
    years_remaining: i32,
    ev_delta: f64,
    ss_this_year: f64,
    p_age_opt: Option<u16>,
    active_rc: Option<&'a AdoptedRothConversionStrategy>,
    use_recorded_irmaa: bool,
    rmd_due: bool,
    spia_purchased_this_year: bool,
    spia_survivor_mult: f64,
    pv_factor: f64,
}

impl SimPaths {
    pub(super) fn new(input: &MonteCarloInput, setup: &SimulationSetup<'_>) -> Self {
        let sims = setup.sims;
        let init = setup.init_buckets;
        let taxable = vec![init.taxable; sims];
        let pre_tax = vec![init.traditional; sims];
        let roth = vec![init.roth; sims];
        let taxable_basis = vec![init.taxable * (1.0 - setup.initial_gain_share); sims];
        let path_gain_share = vec![setup.initial_gain_share; sims];

        let bootstrap = if setup.return_model == ReturnModelMode::BlockBootstrap {
            let weights = input.portfolio_weights.unwrap_or_else(|| {
                infer_historical_weights_from_return(input.expected_real_return_pct)
            });
            Some(create_circular_block_bootstrap_state(
                sims,
                &weights,
                setup.block_size_years,
            ))
        } else {
            None
        };
        let guardrails_tracker = (setup.withdrawal_strategy == WithdrawalStrategyMode::Guardrails)
            .then(|| create_guardrails_tracker(sims, setup.annual_spend));
        let spia_contracts = if setup.spia_exec_setup.is_some() {
            vec![ActiveSpiaContract::default(); sims]
        } else {
            Vec::new()
        };
        let projected_buckets_at_retirement = (setup.years_to_ret == 0)
            .then(|| summarize_projected_buckets(&taxable, &pre_tax, &roth));
        let cur_row = vec![setup.initial_assets; sims];
        let ret_row_for_skip = input.skip_series.then(|| {
            if setup.years_to_ret == 0 {
                cur_row.clone()
            } else {
                vec![0.0; sims]
            }
        });
        let yearly_balances = if input.skip_series {
            None
        } else {
            let mut grid = Vec::with_capacity(setup.years + 1);
            grid.push(vec![setup.initial_assets; sims]);
            for _ in 0..setup.years {
                grid.push(vec![0.0; sims]);
            }
            Some(grid)
        };

        Self {
            rng: Mulberry32::new(input.seed.unwrap_or(DEFAULT_MONTE_CARLO_SEED)),
            taxable,
            pre_tax,
            roth,
            taxable_basis,
            path_gain_share,
            bootstrap,
            return_buf: vec![0.0; sims],
            cpi_buf: vec![0.0; sims],
            guardrails_tracker,
            tax_tracker: TaxPathTracker::new(sims),
            irmaa_buffers: vec![IrmaaLookbackBuffer::new(0.0); sims],
            spia_ltcg_this_year: vec![0.0; sims],
            spia_contracts,
            spia_executed: false,
            projected_buckets_at_retirement,
            cur_row,
            ret_row_for_skip,
            yearly_balances,
        }
    }

    fn execute_spia_purchases(
        &mut self,
        setup: &SimulationSetup<'_>,
        prev_age: i32,
        pv_factor: f64,
    ) -> bool {
        let Some(sp_setup) = setup.spia_exec_setup else {
            return false;
        };
        if prev_age != i32::from(sp_setup.exec_age) {
            return false;
        }
        self.spia_executed = true;
        let partner_exec_age = if setup.has_partner
            && (i32::from(sp_setup.exec_age) + setup.partner_age_diff) <= setup.end_age
        {
            Some((i32::from(sp_setup.exec_age) + setup.partner_age_diff).max(0) as u16)
        } else {
            None
        };
        for s in 0..setup.sims {
            let gain_share = self.path_gain_share[s];
            let t_before = self.taxable[s];
            let mut bal = AccountBalances {
                traditional: self.pre_tax[s],
                taxable: t_before,
                roth: self.roth[s],
            };
            let eff_state_ltcg = resolve_spia_upfront_state_ltcg_rate(
                &setup.tax_cfg,
                &bal,
                sp_setup.strategy,
                gain_share,
                sp_setup.exec_age,
                partner_exec_age,
            );
            let contract = ActiveSpiaContract::execute_purchase(
                &mut bal,
                sp_setup.strategy,
                sp_setup.quote,
                gain_share,
                sp_setup.fed_ltcg,
                eff_state_ltcg,
            );
            if t_before > ZERO_BAL_EPS && bal.taxable < t_before {
                self.taxable_basis[s] *= (bal.taxable / t_before).clamp(0.0, 1.0);
            }
            self.taxable[s] = bal.taxable;
            self.pre_tax[s] = bal.traditional;
            self.roth[s] = bal.roth;
            let realized_gain = contract.funded_taxable * gain_share;
            self.tax_tracker.fed_tax[s] += contract.upfront_fed_tax;
            self.tax_tracker.state_tax[s] += contract.upfront_state_tax;
            self.tax_tracker.pv_total_tax[s] +=
                (contract.upfront_fed_tax + contract.upfront_state_tax) * pv_factor;
            self.tax_tracker.gross_income[s] += realized_gain;
            self.spia_ltcg_this_year[s] = realized_gain;
            self.spia_contracts[s] = contract;
        }
        true
    }

    pub(super) fn step_year(
        &mut self,
        y: usize,
        setup: &SimulationSetup<'_>,
        solver: &dyn AnnualTaxSolver,
    ) {
        let prev_age = setup.start_age + y as i32 - 1;
        let age = prev_age + 1;
        let pv_factor = (1.0 + setup.discount_rate).powi(-(y as i32));
        let spia_purchased_this_year = self.execute_spia_purchases(setup, prev_age, pv_factor);

        sample_year_returns(
            setup.sims,
            setup.log_mu,
            setup.sigma,
            &mut self.rng,
            self.bootstrap.as_mut(),
            &mut self.return_buf,
            &mut self.cpi_buf,
        );

        let spia_survivor_mult = setup.spia_exec_setup.map_or(1.0, |sp_setup| {
            if setup.has_partner && (age + setup.partner_age_diff) > setup.end_age {
                sp_setup.strategy.survivor_pct.clamp(0.0, 1.0)
            } else {
                1.0
            }
        });
        let ctx = YearStepCtx {
            age,
            is_retired: age > setup.ret_age,
            years_remaining: setup.end_age - age,
            ev_delta: event_delta_at_age(&setup.events, age),
            ss_this_year: setup.ss_plan.annual_benefit_at_age(age),
            p_age_opt: if setup.has_partner && (age + setup.partner_age_diff) <= setup.end_age {
                Some((age + setup.partner_age_diff).max(0) as u16)
            } else {
                None
            },
            active_rc: setup.adopted_roth.filter(|rc| {
                let lo = i32::from(rc.start_age.min(rc.end_age));
                let hi = i32::from(rc.start_age.max(rc.end_age));
                age >= lo && age <= hi
            }),
            use_recorded_irmaa: y > 2 || setup.max_start_age < 63,
            rmd_due: setup.tax_mode == TaxRegimeMode::Progressive
                && setup.tax_cfg.include_rmd
                && age >= setup.rmd_trigger_age,
            spia_purchased_this_year,
            spia_survivor_mult,
            pv_factor,
        };

        let mut path_tax_cfg = setup.tax_cfg.clone();
        for s in 0..setup.sims {
            let end_total = self.step_single_path(s, setup, &ctx, solver, &mut path_tax_cfg);
            if let Some(grid) = self.yearly_balances.as_mut() {
                grid[y][s] = end_total;
            } else {
                self.cur_row[s] = end_total;
            }
        }

        if y == setup.years_to_ret {
            if let Some(ret_row) = self.ret_row_for_skip.as_mut() {
                ret_row.copy_from_slice(&self.cur_row);
            }
            self.projected_buckets_at_retirement = Some(summarize_projected_buckets(
                &self.taxable,
                &self.pre_tax,
                &self.roth,
            ));
        }
    }

    fn step_single_path(
        &mut self,
        s: usize,
        setup: &SimulationSetup<'_>,
        ctx: &YearStepCtx<'_>,
        solver: &dyn AnnualTaxSolver,
        path_tax_cfg: &mut TaxConfig,
    ) -> f64 {
        let real_return = self.return_buf[s];
        let annual_inflation = self.cpi_buf[s];
        let prev_pt = self.pre_tax[s];
        let prev_total = self.taxable[s] + prev_pt + self.roth[s];
        let extra_magi = if ctx.spia_purchased_this_year {
            self.spia_ltcg_this_year[s]
        } else {
            0.0
        };

        let (spia_ord, spia_free, has_active_spia) =
            setup.spia_exec_setup.map_or((0.0, 0.0, false), |sp_setup| {
                let c = &mut self.spia_contracts[s];
                if c.purchased {
                    let (ord, free) = c.step_income(
                        sp_setup.strategy.cola_mode,
                        annual_inflation,
                        sp_setup.quote,
                        ctx.spia_survivor_mult,
                    );
                    (ord, free, true)
                } else {
                    (0.0, 0.0, false)
                }
            });

        let total_guaranteed_income =
            ctx.ss_this_year + setup.annual_pension + spia_ord + spia_free + ctx.ev_delta;
        let target_spend_for_check = self
            .guardrails_tracker
            .as_ref()
            .map_or(setup.annual_spend, |gr| gr.current_real_spend[s]);

        if prev_total <= 0.0
            && ctx.is_retired
            && (!has_active_spia || total_guaranteed_income < target_spend_for_check)
        {
            self.taxable[s] = 0.0;
            self.pre_tax[s] = 0.0;
            self.roth[s] = 0.0;
            self.irmaa_buffers[s].record_year(setup.annual_pension + spia_ord + extra_magi);
            if let Some(gr) = self.guardrails_tracker.as_mut() {
                let floor_income = total_guaranteed_income.max(0.0);
                gr.ret_years_observed[s] = gr.ret_years_observed[s].saturating_add(1);
                gr.total_spend_accum[s] += floor_income;
                if floor_income < gr.min_annual_spend[s] {
                    gr.min_annual_spend[s] = floor_income;
                }
                gr.prev_real_return[s] = real_return;
            }
            return 0.0;
        }

        let growth = (1.0 + real_return).max(0.05);
        let mut bal = AccountBalances {
            traditional: prev_pt * growth,
            taxable: self.taxable[s] * growth,
            roth: self.roth[s] * growth,
        };
        let lookback = ctx
            .use_recorded_irmaa
            .then(|| self.irmaa_buffers[s].lookback_magi());

        if ctx.is_retired {
            let desired_spend = self.compute_retired_spend(
                s,
                setup,
                ctx.years_remaining,
                annual_inflation,
                total_guaranteed_income,
                bal.total(),
            );
            path_tax_cfg.embedded_gain_share = self.path_gain_share[s];
            let req = AnnualTaxYearRequest {
                primary_age: ctx.age.max(0) as u16,
                partner_age: ctx.p_age_opt,
                balances: bal,
                prior_year_end_traditional: prev_pt,
                target_after_tax_spend: desired_spend,
                social_security_gross: ctx.ss_this_year,
                ordinary_income_gross: setup.annual_pension + spia_ord,
                tax_free_income: spia_free,
                life_event_delta: ctx.ev_delta,
                is_retired: true,
                roth_conversion: ctx.active_rc,
                irmaa_lookback_magi: lookback,
                tax_config: path_tax_cfg,
            };
            let out = solver.solve_year(&req);
            bal = out.balances;
            self.tax_tracker.record(s, &out, ctx.pv_factor);
            self.irmaa_buffers[s].record_year(out.magi + extra_magi);
        } else {
            self.step_accumulation_path(
                s,
                setup,
                ctx,
                solver,
                path_tax_cfg,
                &mut bal,
                prev_pt,
                lookback,
                spia_ord,
                spia_free,
                extra_magi,
            );
        }

        self.taxable[s] = bal.taxable.max(0.0);
        self.pre_tax[s] = bal.traditional.max(0.0);
        self.roth[s] = bal.roth.max(0.0);
        if let Some(gr) = self.guardrails_tracker.as_mut() {
            gr.prev_real_return[s] = real_return;
        }
        self.taxable[s] + self.pre_tax[s] + self.roth[s]
    }

    fn compute_retired_spend(
        &mut self,
        s: usize,
        setup: &SimulationSetup<'_>,
        years_remaining: i32,
        annual_inflation: f64,
        total_guaranteed_income: f64,
        post_growth_balance: f64,
    ) -> f64 {
        let Some(gr) = self.guardrails_tracker.as_mut() else {
            return setup.annual_spend;
        };
        let prev_spend = gr.current_real_spend[s];
        let eval_res = evaluate_guyton_klinger_year(&GuardrailYearInput {
            current_real_spend: prev_spend,
            base_annual_spend: Some(gr.base_annual_spend),
            guaranteed_income: total_guaranteed_income,
            portfolio_balance: post_growth_balance,
            initial_withdrawal_rate: setup.swr,
            previous_year_real_return: gr.prev_real_return[s],
            inflation_rate: annual_inflation,
            years_remaining,
            config: None,
        });
        let adjusted = eval_res
            .adjusted_real_spend
            .max(setup.guardrail_spend_floor);
        gr.current_real_spend[s] = adjusted;
        gr.ret_years_observed[s] = gr.ret_years_observed[s].saturating_add(1);
        gr.total_spend_accum[s] += adjusted;
        if adjusted < gr.min_annual_spend[s] {
            gr.min_annual_spend[s] = adjusted;
        }
        if eval_res.capital_preservation_cut && adjusted < prev_spend - 1e-6 {
            gr.cut_years[s] = gr.cut_years[s].saturating_add(1);
        }
        if eval_res.inflation_frozen && adjusted < prev_spend - 1e-6 {
            gr.freeze_years[s] = gr.freeze_years[s].saturating_add(1);
        }
        if eval_res.prosperity_raise && adjusted > prev_spend + 1e-6 {
            gr.raise_years[s] = gr.raise_years[s].saturating_add(1);
        }
        adjusted
    }

    #[allow(clippy::too_many_arguments)]
    fn step_accumulation_path(
        &mut self,
        s: usize,
        setup: &SimulationSetup<'_>,
        ctx: &YearStepCtx<'_>,
        solver: &dyn AnnualTaxSolver,
        path_tax_cfg: &mut TaxConfig,
        bal: &mut AccountBalances,
        prev_pt: f64,
        lookback: Option<f64>,
        spia_ord: f64,
        spia_free: f64,
        extra_magi: f64,
    ) {
        let mut outflow_need = 0.0;
        let mut taxable_added = 0.0;
        match setup.contrib_mode {
            ContributionMode::Proportional {
                share_taxable,
                share_pre_tax,
                share_roth,
            } => {
                let net_add = setup.annual_contrib + ctx.ev_delta;
                if net_add >= 0.0 {
                    let add_tx = net_add * share_taxable;
                    bal.taxable += add_tx;
                    taxable_added += add_tx;
                    bal.traditional += net_add * share_pre_tax;
                    bal.roth += net_add * share_roth;
                } else {
                    outflow_need = -net_add;
                }
            }
            ContributionMode::Explicit {
                pre_tax: c_pt,
                roth: c_rt,
                taxable: c_tx,
            } => {
                bal.traditional += c_pt;
                bal.roth += c_rt;
                bal.taxable += c_tx;
                taxable_added += c_tx;
                if ctx.ev_delta >= 0.0 {
                    bal.taxable += ctx.ev_delta;
                    taxable_added += ctx.ev_delta;
                } else {
                    outflow_need = -ctx.ev_delta;
                }
            }
        }
        self.taxable_basis[s] += taxable_added;
        let needs_rmd = ctx.rmd_due && prev_pt > ZERO_BAL_EPS;
        if outflow_need > 0.0 || ctx.active_rc.is_some() || needs_rmd {
            if spia_free > 0.0 {
                bal.taxable += spia_free;
                self.taxable_basis[s] += spia_free;
            }
            let t_before = bal.taxable;
            path_tax_cfg.embedded_gain_share = if t_before > ZERO_BAL_EPS {
                ((t_before - self.taxable_basis[s]) / t_before).clamp(0.0, 0.90)
            } else {
                setup.initial_gain_share
            };
            let req = AnnualTaxYearRequest {
                primary_age: ctx.age.max(0) as u16,
                partner_age: ctx.p_age_opt,
                balances: *bal,
                prior_year_end_traditional: prev_pt,
                target_after_tax_spend: outflow_need,
                social_security_gross: 0.0,
                ordinary_income_gross: spia_ord,
                tax_free_income: 0.0,
                life_event_delta: 0.0,
                is_retired: false,
                roth_conversion: ctx.active_rc,
                irmaa_lookback_magi: lookback,
                tax_config: path_tax_cfg,
            };
            let out = solver.solve_year(&req);
            *bal = out.balances;
            if t_before > ZERO_BAL_EPS && bal.taxable < t_before {
                self.taxable_basis[s] *= (bal.taxable / t_before).clamp(0.0, 1.0);
            } else if bal.taxable > t_before {
                self.taxable_basis[s] += bal.taxable - t_before;
            }
            self.tax_tracker.record(s, &out, ctx.pv_factor);
            self.irmaa_buffers[s].record_year(out.magi + extra_magi);
        } else {
            if spia_ord + spia_free > 0.0 {
                let spia_add = spia_ord + spia_free;
                bal.taxable += spia_add;
                self.taxable_basis[s] += spia_add;
            }
            self.irmaa_buffers[s].record_year(spia_ord + extra_magi);
        }
        self.taxable_basis[s] = self.taxable_basis[s].max(0.0);
        let t_pos = bal.taxable.max(0.0);
        self.path_gain_share[s] = if t_pos > ZERO_BAL_EPS {
            ((t_pos - self.taxable_basis[s]) / t_pos).clamp(0.0, 0.90)
        } else {
            setup.initial_gain_share
        };
    }
}
