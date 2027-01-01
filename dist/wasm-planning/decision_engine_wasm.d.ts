/* tslint:disable */
/* eslint-disable */

/**
 * Exact 32-point Gauss-Legendre Plackett bivariate standard normal CDF `P(Z1 <= Phi^-1(p1), Z2 <= Phi^-1(p2))`.
 */
export function bivariateNormalJointProb(p1: number, p2: number, rho: number): number;

/**
 * Blend a single historical calendar year's real return for a given sleeve allocation.
 */
export function blendHistoricalYearReturn(input: any): number;

/**
 * Evaluate a log-spaced prevalence curve across `[minPrevalence, maxPrevalence]` in one WASM call.
 */
export function buildScreeningPrevalenceCurve(input: any): any;

/**
 * Summarize arithmetic/geometric real return, volatility, and worst 1yr/3yr drawdowns.
 */
export function computeHistoricalStats(returns: Float64Array | number[]): any;

/**
 * Compute moist air density (`kg / m^3`) from temperature, elevation, indoor/outdoor, and optional dewpoint/altimeter.
 */
export function computeNflAirDensity(input: any): number;

/**
 * Blend the 98-year 1928–2025 real return series for a given portfolio sleeve allocation.
 */
export function computePortfolioHistoricalReturns(weights: any): Float64Array;

/**
 * Compute a full single-life discrete survival curve from `purchaseAge` through age 115.
 */
export function computeSurvivalCurve(input: any): any;

/**
 * Evaluate pre-Social-Security early-retirement income bridge (returns `null` when ineligible).
 */
export function evaluateEarlyRetirementBridge(input: any): any;

/**
 * Evaluate a single retirement year under Guyton-Klinger dynamic withdrawal guardrails.
 */
export function evaluateGuytonKlingerYear(input: any): any;

/**
 * Evaluate EWPA across an array of kick distances in a single WASM crossing.
 */
export function evaluateNflEwpaCurve(input: any): any;

/**
 * Evaluate complete timeout-aware 4th-down decision (FG vs. Punt vs. Delay+Punt vs. Go For It).
 */
export function evaluateNflFourthDown(input: any): any;

/**
 * Fast single-point recommended annuity dollars for slider sensitivity sparklines.
 */
export function evaluateQuickAnnuityDollars(input: any): number;

/**
 * Batch sparkline evaluator returning a native JS `Float64Array` in one WASM crossing.
 */
export function evaluateQuickAnnuityDollarsBatch(input: any): Float64Array;

/**
 * Evaluate multi-year Roth conversion ladder, bracket sweep (`0/12/22/24/32%`), RMD drop,
 * Medicare IRMAA cliff avoidance, and age-90 after-tax wealth delta.
 */
export function evaluateRothConversionLab(input: any): any;

/**
 * Evaluate single-stage & correlated two-stage screening confusion metrics, losses, thresholds, and dominance intervals.
 */
export function evaluateScreening(input: any): any;

/**
 * Evaluate Single or Couples Social Security claiming ages (62–70), spousal/survivor rules,
 * break-even age, cumulative after-tax curves, age grid, and pre-SS bridge cost.
 */
export function evaluateSocialSecurityLab(input: any): any;

/**
 * Evaluate full single-life SPIA pricing, 3-bucket optimal allocation, optional 5 strategies,
 * and early-retirement bridge (includes the `$10k`/zero-wealth interactive guard).
 */
export function evaluateSpia(input: any): any;

/**
 * Evaluate Couples Joint-and-Survivor (50%/75%/100%) SPIA with single-life fallback.
 */
export function evaluateSpiaCouples(input: any): any;

/**
 * Return the canonical 98-year (1928–2025) annual real return & CPI series.
 */
export function getHistoricalAnnualReturns(): any;

/**
 * Infer a clean unlevered equity/bond/cash weight blend from a real return target (%).
 */
export function inferHistoricalWeightsFromReturn(expected_real_return_pct: number): any;

/**
 * Install `console_error_panic_hook` for readable Rust panic traces in JS runtimes.
 */
export function init_panic_hook(): void;

/**
 * Return 2026 progressive/flat state income tax summaries for all 50 U.S. states and D.C.
 */
export function listStateTaxSchedules(): any;

/**
 * Probability the game enters the final 4 minutes within one score (`<= 8` pts).
 */
export function nflCloseFinishProb(input: any): number;

/**
 * Exact analytical inverse: 70°F sea-level dome kick distance matching fixed-effects log-odds.
 */
export function nflDomeEquivalentDistance(input: any): number;

/**
 * Opponent `yardline100` after a missed field goal (spot of kick or own 20-yard line).
 */
export function nflMissedFgOppYardline100(yardline100: number, kick_distance: number): number;

/**
 * Option-value marginal Win Probability lost by burning 1 timeout in the 2nd half.
 */
export function nflTimeoutOptionValue(input: any): number;

/**
 * Optimize Social Security claiming ages, Roth conversion bracket cap, lifetime annuity
 * share, and optional 401(k) contribution mix jointly across paired CRN Monte Carlo paths.
 */
export function optimizeJointStrategy(input: any): any;

/**
 * Compute 11-point Gauss-Hermite posterior predictive field-goal make probability & 90% CI.
 */
export function predictNflKickPosterior(input: any): any;

/**
 * Predict possession team's calibrated Win Probability (`0..1`) from the 13-feature WP model.
 */
export function predictNflWinProb(input: any): number;

/**
 * Compute single-life SPIA actuarial pricing, MWR decomposition, and after-tax factors.
 */
export function priceSpia(input: any): any;

/**
 * Project pre-retirement Traditional / Taxable / Roth balances to `targetAge` (P25/P50/P75).
 */
export function projectPreRetirementBuckets(input: any): any;

/**
 * Run multi-bucket retirement & FI Monte Carlo simulation (1928–2025 block bootstrap
 * or parametric, Guyton-Klinger guardrails, progressive/flat tax, adopted strategies).
 */
export function runMonteCarloRetirement(input: any): any;

/**
 * Solve "When Could We Retire?" across candidate retirement ages using paired-CRN
 * full-lifecycle Monte Carlo simulations, pre-59.5 bridge coverage, and planning levers.
 */
export function solveRetirementAge(input: any): any;

/**
 * Statutory SSA worker benefit factor for claiming ages 62–70 (FRA = 67).
 */
export function ssBenefitFactor(claim_age: number): number;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly bivariateNormalJointProb: (a: number, b: number, c: number) => [number, number, number];
    readonly blendHistoricalYearReturn: (a: any) => [number, number, number];
    readonly buildScreeningPrevalenceCurve: (a: any) => [number, number, number];
    readonly computeHistoricalStats: (a: number, b: number) => [number, number, number];
    readonly computeNflAirDensity: (a: any) => [number, number, number];
    readonly computePortfolioHistoricalReturns: (a: any) => [number, number, number, number];
    readonly computeSurvivalCurve: (a: any) => [number, number, number];
    readonly evaluateEarlyRetirementBridge: (a: any) => [number, number, number];
    readonly evaluateGuytonKlingerYear: (a: any) => [number, number, number];
    readonly evaluateNflEwpaCurve: (a: any) => [number, number, number];
    readonly evaluateNflFourthDown: (a: any) => [number, number, number];
    readonly evaluateQuickAnnuityDollars: (a: any) => [number, number, number];
    readonly evaluateQuickAnnuityDollarsBatch: (a: any) => [number, number, number, number];
    readonly evaluateRothConversionLab: (a: any) => [number, number, number];
    readonly evaluateScreening: (a: any) => [number, number, number];
    readonly evaluateSocialSecurityLab: (a: any) => [number, number, number];
    readonly evaluateSpia: (a: any) => [number, number, number];
    readonly evaluateSpiaCouples: (a: any) => [number, number, number];
    readonly getHistoricalAnnualReturns: () => [number, number, number];
    readonly inferHistoricalWeightsFromReturn: (a: number) => [number, number, number];
    readonly init_panic_hook: () => void;
    readonly listStateTaxSchedules: () => [number, number, number];
    readonly nflCloseFinishProb: (a: any) => [number, number, number];
    readonly nflDomeEquivalentDistance: (a: any) => [number, number, number];
    readonly nflMissedFgOppYardline100: (a: number, b: number) => number;
    readonly nflTimeoutOptionValue: (a: any) => [number, number, number];
    readonly optimizeJointStrategy: (a: any) => [number, number, number];
    readonly predictNflKickPosterior: (a: any) => [number, number, number];
    readonly predictNflWinProb: (a: any) => [number, number, number];
    readonly priceSpia: (a: any) => [number, number, number];
    readonly projectPreRetirementBuckets: (a: any) => [number, number, number];
    readonly runMonteCarloRetirement: (a: any) => [number, number, number];
    readonly solveRetirementAge: (a: any) => [number, number, number];
    readonly ssBenefitFactor: (a: number) => number;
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
