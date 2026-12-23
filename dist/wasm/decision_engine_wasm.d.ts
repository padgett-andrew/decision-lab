/* tslint:disable */
/* eslint-disable */

/**
 * Compute single-year mortality probability `q_x` for an integer age in `[40, 115]`.
 */
export function compute_annual_qx(input: any): number;

/**
 * Compute annual federal ordinary, LTCG, NIIT, provisional-income SS, state tax,
 * Medicare IRMAA surcharge, marginal/effective rates, and per-bracket headroom.
 */
export function compute_annual_tax(input: any): any;

/**
 * Summarize arithmetic/geometric real return, volatility, and worst 1yr/3yr drawdowns.
 */
export function compute_historical_stats(returns: Float64Array | number[]): any;

/**
 * Compute the actuarial present value factor per $1 initial annual payout for a J&S SPIA.
 */
export function compute_joint_annuity_pv_factor(input: any): number;

/**
 * Compute a couples Joint-and-Survivor survival distribution under independent lifetimes.
 */
export function compute_joint_survival_curve(input: any): any;

/**
 * Blend the 98-year 1928–2025 real return series for a given portfolio sleeve allocation.
 */
export function compute_portfolio_historical_returns(weights: any): Float64Array;

/**
 * Compute a full single-life discrete survival curve from `purchaseAge` through age 115.
 */
export function compute_survival_curve(input: any): any;

/**
 * Return the semantic version of the embedded Rust `decision-engine`.
 */
export function engine_version(): string;

/**
 * Evaluate pre-Social-Security early-retirement income bridge (returns `null` when ineligible).
 */
export function evaluate_early_retirement_bridge(input: any): any;

/**
 * Evaluate a single retirement year under Guyton-Klinger dynamic withdrawal guardrails.
 */
export function evaluate_guyton_klinger_year(input: any): any;

/**
 * Fast single-point recommended annuity dollars for slider sensitivity sparklines.
 */
export function evaluate_quick_annuity_dollars(input: any): number;

/**
 * Batch sparkline evaluator returning a native JS `Float64Array` in one WASM crossing.
 */
export function evaluate_quick_annuity_dollars_batch(input: any): Float64Array;

/**
 * Evaluate multi-year Roth conversion ladder, bracket sweep (`0/12/22/24/32%`), RMD drop,
 * Medicare IRMAA cliff avoidance, and age-90 after-tax wealth delta.
 */
export function evaluate_roth_conversion_lab(input: any): any;

/**
 * Evaluate Study 03 Social Security 67->70 delay bridge vs. private SPIA comparison.
 */
export function evaluate_social_security_bridge(input: any): any;

/**
 * Evaluate Single or Couples Social Security claiming ages (62–70), spousal/survivor rules,
 * break-even age, cumulative after-tax curves, age grid, and pre-SS bridge cost.
 */
export function evaluate_social_security_lab(input: any): any;

/**
 * Evaluate full single-life SPIA pricing, 3-bucket optimal allocation, optional 5 strategies,
 * and early-retirement bridge (includes the `$10k`/zero-wealth interactive guard).
 */
export function evaluate_spia(input: any): any;

/**
 * Evaluate Couples Joint-and-Survivor (50%/75%/100%) SPIA with single-life fallback.
 */
export function evaluate_spia_couples(input: any): any;

/**
 * Return the default SSA 2023 + SOA 2012 IAM Basic 5-year mortality anchor table.
 */
export function get_default_mortality_anchors(): any;

/**
 * Infer monthly FRA=67 Primary Insurance Amount (PIA) from an estimated benefit at `claimAge`.
 */
export function infer_pia_from_benefit(monthly_est: number, claim_age: number): number;

/**
 * Install `console_error_panic_hook` for readable Rust panic traces in JS runtimes.
 */
export function init_panic_hook(): void;

/**
 * Return 2026 progressive/flat state income tax summaries for all 50 U.S. states and D.C.
 */
export function list_state_tax_schedules(): any;

/**
 * Optimize Social Security claiming ages, Roth conversion bracket cap, lifetime annuity
 * share, and optional 401(k) contribution mix jointly across paired CRN Monte Carlo paths.
 */
export function optimize_joint_strategy(input: any): any;

/**
 * Compute single-life SPIA actuarial pricing, MWR decomposition, and after-tax factors.
 */
export function price_spia(input: any): any;

/**
 * Project pre-retirement Traditional / Taxable / Roth balances to `targetAge` (P25/P50/P75).
 */
export function project_pre_retirement_buckets(input: any): any;

/**
 * Run multi-bucket retirement & FI Monte Carlo simulation (1928–2025 block bootstrap
 * or parametric, Guyton-Klinger guardrails, progressive/flat tax, adopted strategies).
 */
export function run_monte_carlo_retirement(input: any): any;

/**
 * Solve "When Could We Retire?" across candidate retirement ages using paired-CRN
 * full-lifecycle Monte Carlo simulations, pre-59.5 bridge coverage, and planning levers.
 */
export function solve_retirement_age(input: any): any;

/**
 * Statutory SSA worker benefit factor for claiming ages 62–70 (FRA = 67).
 */
export function ss_benefit_factor(claim_age: number): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly compute_annual_qx: (a: any) => [number, number, number];
    readonly compute_annual_tax: (a: any) => [number, number, number];
    readonly compute_historical_stats: (a: number, b: number) => [number, number, number];
    readonly compute_joint_annuity_pv_factor: (a: any) => [number, number, number];
    readonly compute_joint_survival_curve: (a: any) => [number, number, number];
    readonly compute_portfolio_historical_returns: (a: any) => [number, number, number, number];
    readonly compute_survival_curve: (a: any) => [number, number, number];
    readonly engine_version: () => [number, number];
    readonly evaluate_early_retirement_bridge: (a: any) => [number, number, number];
    readonly evaluate_guyton_klinger_year: (a: any) => [number, number, number];
    readonly evaluate_quick_annuity_dollars: (a: any) => [number, number, number];
    readonly evaluate_quick_annuity_dollars_batch: (a: any) => [number, number, number, number];
    readonly evaluate_roth_conversion_lab: (a: any) => [number, number, number];
    readonly evaluate_social_security_bridge: (a: any) => [number, number, number];
    readonly evaluate_social_security_lab: (a: any) => [number, number, number];
    readonly evaluate_spia: (a: any) => [number, number, number];
    readonly evaluate_spia_couples: (a: any) => [number, number, number];
    readonly get_default_mortality_anchors: () => [number, number, number];
    readonly infer_pia_from_benefit: (a: number, b: number) => number;
    readonly init_panic_hook: () => void;
    readonly list_state_tax_schedules: () => [number, number, number];
    readonly optimize_joint_strategy: (a: any) => [number, number, number];
    readonly price_spia: (a: any) => [number, number, number];
    readonly project_pre_retirement_buckets: (a: any) => [number, number, number];
    readonly run_monte_carlo_retirement: (a: any) => [number, number, number];
    readonly solve_retirement_age: (a: any) => [number, number, number];
    readonly ss_benefit_factor: (a: number) => number;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
