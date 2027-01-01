import type { AccountBalances, ColaMode, EarlyRetirementBridge, FundingOrder, OptimalResult, Sex, SpiaParams, SpiaPricing, SurvivorReductionRule } from "./types-studies.js";
/** SPIA parameter payload extended with optional progressive federal + 2026 state `TaxConfig`. */
export interface PlanningSpiaParams extends SpiaParams {
    taxConfig?: TaxConfig | null;
}
/**
 * Adopted workplace 401(k)/403(b) Pre-Tax vs. Roth contribution mix overlay stored in
 * `planning_profiles.adopted_strategies`.
 */
export interface AdoptedContributionMixStrategy {
    enabled: boolean;
    partnerRoth401kSharePct?: number | null;
    roth401kSharePct: number;
}
/** Adopted Roth conversion ladder overlay stored in `planning_profiles.adopted_strategies`. */
export interface AdoptedRothConversionStrategy {
    avoidIrmaaCliff: boolean;
    enabled: boolean;
    endAge: number;
    payTaxFromTaxable: boolean;
    startAge: number;
    targetBracketRatePct: number;
}
/** Adopted Social Security claiming overlay stored in `planning_profiles.adopted_strategies`. */
export interface AdoptedSocialSecurityStrategy {
    enabled: boolean;
    partnerClaimAge?: number | null;
    partnerPiaMonthly: number;
    primaryClaimAge: number;
    primaryPiaMonthly: number;
}
/** Adopted SPIA longevity-floor overlay stored in `planning_profiles.adopted_strategies`. */
export interface AdoptedSpiaStrategy {
    annuityShare: number;
    colaMode: ColaMode;
    enabled: boolean;
    fundingOrder: FundingOrder;
    insurerLoad: number;
    partnerHealthMultiplier?: number | null;
    partnerSex?: Sex | null;
    periodCertainYears: number;
    primaryHealthMultiplier?: number | null;
    primarySex?: Sex | null;
    purchaseAge: number;
    survivorPct: number;
}
/** Composable household strategy overlay executed natively inside Monte Carlo and Decision Labs. */
export interface AdoptedStrategies {
    contributionMix?: AdoptedContributionMixStrategy | null;
    rothConversion?: AdoptedRothConversionStrategy | null;
    socialSecurity?: AdoptedSocialSecurityStrategy | null;
    spia?: AdoptedSpiaStrategy | null;
}
/** Pre-Social-Security bridge funding vehicle for years between retirement and claiming. */
export type BridgeFundingMode = "portfolio" | "treasury_ladder";
/** Request payload for `projectPreRetirementBuckets`. */
export interface BucketProjectionInput {
    annualPreTaxContribution?: number;
    annualRothContribution?: number;
    annualTaxableContribution?: number;
    balances: AccountBalances;
    blockSizeYears?: number | null;
    currentAge: number;
    expectedRealReturnPct: number;
    portfolioWeights?: HistoricalPortfolioWeights | null;
    returnModel?: ReturnModelMode | null;
    returnVolatilityPct: number;
    seed?: number | null;
    simulations?: number | null;
    targetAge: number;
}
/** Output payload for `projectPreRetirementBuckets`. */
export interface BucketProjectionResult {
    p25: AccountBalances;
    p50: AccountBalances;
    p75: AccountBalances;
    targetAge: number;
}
/** Request payload for `evaluate_spia_couples` (supports both single-life fallback and couples J&S). */
export interface CouplesSpiaInput {
    fundingOrder?: FundingOrder;
    /** Optional user-selected annuity share (`0.0..=1.0`) to evaluate alongside the optimum. */
    overrideAnnuityShare?: number | null;
    partner?: PartnerSpiaInput | null;
    primary: PlanningSpiaParams;
}
/** Result returned by `evaluate_spia_couples` for both Personal Finance SPIA Lab and WASM callers. */
export interface CouplesSpiaResult {
    earlyBridge: EarlyRetirementBridge | null;
    incomeFloorSeries: readonly SpiaIncomeFloorPoint[];
    isJoint: boolean;
    optimal: OptimalResult;
    pricing: SpiaPricing;
    selected: SelectedAllocationSummary;
    survivorPct: number;
    totalWealth: number;
}
/** One point on the cumulative real after-tax Social Security benefit curve (`ages 62..=95`). */
export interface CumulativeSsPoint {
    age: number;
    claim62: number;
    claim67: number;
    selected: number;
}
export type FilingStatus = "single" | "mfj";
/** Dynamic Adjusted FI Waterfall decomposition. */
export interface FiWaterfall {
    adjustedFiNumber: number;
    annualGuaranteedIncome: number;
    grossFiNumber: number;
    guaranteedIncomeOffset: number;
    lifeEventsPvImpact: number;
    netAnnualWithdrawalPostSs: number;
    preSsBridgeReserve: number;
}
/** Primary guardrail rule triggered during a retirement year evaluation. */
export type GuardrailAction = "none" | "inflation_freeze" | "capital_preservation" | "prosperity";
/** Aggregated cross-path summary of Guyton-Klinger guardrail spending behavior. */
export interface GuardrailsSummary {
    avgCutYears: number;
    avgFreezeYears: number;
    avgRaiseYears: number;
    guardrailSuccessRate: number;
    medianAnnualSpendingFloor: number;
    medianAverageAnnualSpending: number;
    p10AnnualSpendingFloor: number;
    pctPathsWithAnyCut: number;
}
/** Single-year inputs for evaluating Guyton-Klinger dynamic withdrawal rules. */
export interface GuardrailYearInput {
    /** Baseline planned real annual retirement spending (used only for optional max ceiling). */
    baseAnnualSpend?: number | null;
    /** Optional partial/full override of [`DEFAULT_GUYTON_KLINGER_CONFIG`]. */
    config?: GuytonKlingerConfig | null;
    /** Current target real annual spending prior to this year's rule evaluation. */
    currentRealSpend: number;
    /** Guaranteed non-portfolio income this year (Social Security + pension + SPIA + net life events). */
    guaranteedIncome: number;
    /** Annual inflation rate as a decimal for Inflation Freeze (e.g. `0.025` or historical CPI). */
    inflationRate: number;
    /** Initial target withdrawal rate as a decimal (e.g. `0.04` for 4.0%). */
    initialWithdrawalRate: number;
    /** Portfolio balance before this year's withdrawal (after market growth). */
    portfolioBalance: number;
    /** Prior year's real portfolio return as a decimal (e.g. `-0.15` for -15%). */
    previousYearRealReturn: number;
    /** Remaining years in the retirement plan (`end_age - age`). */
    yearsRemaining: number;
}
/** Output of evaluating a single retirement year under Guyton-Klinger guardrails. */
export interface GuardrailYearResult {
    action: GuardrailAction;
    adjustedRealSpend: number;
    capitalPreservationCut: boolean;
    effectiveWithdrawalRate: number;
    inflationFrozen: boolean;
    netPortfolioWithdrawal: number;
    prosperityRaise: boolean;
}
/** Configuration parameters for Guyton-Klinger dynamic withdrawal rules. */
export interface GuytonKlingerConfig {
    /** Capital Preservation applies only when strictly more than this many years remain (default `15`). */
    capitalPreservationMinRemainingYears?: number;
    /** Spending cut when Capital Preservation triggers (default `0.10` = -10%). */
    cutAdjustmentPct?: number;
    /** Default annual inflation rate used for Inflation Freeze in parametric mode (default `0.025`). */
    defaultInflationRate?: number;
    /** Lower guardrail threshold below initial withdrawal rate (default `0.20` = -20%). */
    lowerGuardrailPct?: number;
    /** Ceiling multiplier relative to base annual spend to keep Prosperity raises realistic (default `2.5`). */
    maxSpendMultiplier?: number;
    /** Spending raise when Prosperity triggers (default `0.10` = +10%). */
    raiseAdjustmentPct?: number;
    /** Upper guardrail threshold above initial withdrawal rate (default `0.20` = +20%). */
    upperGuardrailPct?: number;
}
/** Single calendar year's real (inflation-adjusted) asset-class total returns and annual CPI. */
export interface HistoricalAnnualReturn {
    bond: number;
    cash: number;
    cpi: number;
    intlEquity: number;
    usEquity: number;
    year: number;
}
/** Request payload for `blendHistoricalYearReturn`. */
export interface HistoricalBlendRequest {
    row: HistoricalAnnualReturn;
    weights: HistoricalPortfolioWeights;
}
/** Metadata describing the historical return span and block length used in block-bootstrap mode. */
export interface HistoricalDataSpan {
    blockSizeYears: number;
    endYear: number;
    startYear: number;
    years: number;
}
/** Macro sleeve weights used to blend historical real returns (including optional return-stacked leverage). */
export interface HistoricalPortfolioWeights {
    bondWeight: number;
    cashWeight: number;
    equityWeight: number;
    intlEquityShare?: number | null;
    leverageRatio?: number | null;
    managedFuturesWeight?: number | null;
    unclassifiedWeight?: number | null;
}
/** Summary statistics over an annual real return series (all values in percent, 2 decimals). */
export interface HistoricalStatsSummary {
    arithmeticMeanPct: number;
    bestYearPct: number;
    geometricMeanPct: number;
    volatilityPct: number;
    worstThreeYearCumulativePct: number;
    worstYearPct: number;
}
/** Single age point for `CombinedStrategyPathChart` (`retirement_age..=95`). */
export interface JointComparisonPoint {
    age: number;
    baselineMedian: number;
    baselineTough: number;
    combinedMedian: number;
    combinedTough: number;
}
/** Incremental attribution row for one lever (`Social Security`, `Roth Ladder`, `Lifetime Annuity`, `401(k) Contribution Mix`). */
export interface JointLeverAttribution {
    active: boolean;
    guaranteedFloorMonthlyDelta: number;
    included: boolean;
    label: string;
    lever: JointLeverId;
    lifetimeTaxSaved: number;
    medianAt90Delta: number;
    p10At85Delta: number;
    primaryImpactSummary: string;
    recommendedSetting: string;
    successRateDeltaPct: number;
}
/** Strategy lever identifier for incremental leave-one-out attribution. */
export type JointLeverId = "social_security" | "roth_conversion" | "spia" | "contribution_mix";
/** Optimization objective matching `/wealth?tab=decisions&lab=joint` (`Optimize For`). */
export type JointOptimizationGoal = "highest_odds" | "balanced" | "tax_efficiency" | "early_retirement" | "max_legacy";
/** Ranked candidate strategy returned among the top-5 verified combinations. */
export interface JointOptimizerCandidate {
    adoptedStrategies: AdoptedStrategies;
    deltas: JointOptimizerDeltas;
    label: string;
    lifetimeTotalTax: number;
    medianAt90: number;
    medianAtEnd: number;
    p10At85: number;
    p10AtEnd: number;
    score: number;
    successRatePct: number;
}
/** Core performance deltas comparing a candidate strategy against the unoptimized baseline. */
export interface JointOptimizerDeltas {
    fiAgeDeltaYears: number | null;
    guaranteedFloorPctOfSpend: number;
    guaranteedMonthlyFloorAt70: number;
    lifetimeTaxSaved: number;
    medianAt90Delta: number;
    p10At85Delta: number;
    p10EndDelta: number;
    p50EndDelta: number;
    successRateDeltaPct: number;
}
/** Input specification for [`super::optimize_joint_strategy`]. */
export interface JointOptimizerInput {
    annualIncomeGross?: number;
    annualWorkplace401kTotal?: number;
    avoidIrmaaCliff?: boolean;
    current401kRothSharePct?: number;
    futureTaxHikeMultiplier?: number | null;
    futureTaxRateShift?: number | null;
    goal?: JointOptimizationGoal;
    /**
     * Enable the 4th lever sweeping workplace 401(k) Pre-Tax vs. Roth contribution share
     * with after-tax contribution parity (default `false` for backward compatibility).
     */
    includeContributionMix?: boolean;
    includeRothConversion?: boolean;
    includeSocialSecurity?: boolean;
    includeSpia?: boolean;
    maxAnnuityShare?: number;
    monteCarloBase: MonteCarloInput;
    partnerHealthMultiplier?: number;
    partnerPiaMonthly?: number;
    partnerSex?: Sex;
    primaryHealthMultiplier?: number;
    primaryPiaMonthly?: number;
    primarySex?: Sex;
    rothEndAge?: number | null;
    rothPayTaxFromTaxable?: boolean;
    rothStartAge?: number | null;
    simulations?: number | null;
    spiaColaMode?: ColaMode;
    spiaFundingOrder?: FundingOrder;
    spiaInsurerLoad?: number;
    spiaPeriodCertainYears?: number;
    spiaPurchaseAge?: number | null;
    spiaSurvivorPct?: number;
    useGuardrails?: boolean;
}
/** Complete Joint Multi-Lever Optimizer output. */
export interface JointOptimizerResult {
    adoptedStrategies: AdoptedStrategies;
    baseline: MonteCarloResult;
    comparisonSeries: readonly JointComparisonPoint[];
    deltas: JointOptimizerDeltas;
    /** Earliest retirement age reaching 90% full-lifecycle odds under the baseline plan. */
    earliestRetirementAgeBaseline?: number | null;
    /** Earliest retirement age reaching 90% full-lifecycle odds under the optimal combined plan. */
    earliestRetirementAgeOptimal?: number | null;
    goal: JointOptimizationGoal;
    /** True when the top candidate separates from the runner-up by less than a practical hurdle. */
    isCloseCall: boolean;
    leverBreakdown: readonly JointLeverAttribution[];
    optimal: MonteCarloResult;
    rankedCandidates: readonly JointOptimizerCandidate[];
    /** Relative score separation (%) between the #1 winner and #2 runner-up candidate. */
    runnerUpGapPct: number;
}
/**
 * Complete input specification for [`super::engine::run_monte_carlo_retirement`].
 *
 * Preserves all 27 legacy `personal-finance` fields plus backward-compatible optional
 * extensions (`current_year`, `tax_config`, `adopted_strategies`, explicit bucket
 * pre-retirement contributions).
 */
export interface MonteCarloInput {
    /** Optional adopted strategy overlay (SPIA purchase, Social Security claiming, Roth conversion ladder). */
    adoptedStrategies?: AdoptedStrategies | null;
    /** Optional annual gross earned household income ($/yr) for working-age marginal tax calculations. */
    annualIncomeGross?: number | null;
    annualPensionOrOtherIncome?: number | null;
    /** Optional explicit annual pre-retirement Traditional 401(k)/IRA contribution ($/yr). */
    annualPreTaxContribution?: number | null;
    annualRetirementSpend: number;
    /** Optional explicit annual pre-retirement Roth/HSA tax-free contribution ($/yr). */
    annualRothContribution?: number | null;
    /** Optional explicit annual pre-retirement Taxable brokerage contribution ($/yr). */
    annualTaxableContribution?: number | null;
    /** Contiguous block length in years for circular block bootstrap (default `3`, clamped `1..=10`). */
    blockSizeYears?: number | null;
    currentAge: number;
    currentInvestedAssets: number;
    /** Explicit calendar year for `series[y].year = current_year + y` (defaults to `2026`, zero wall-clock I/O). */
    currentYear?: number | null;
    effectiveRetirementTaxRatePct?: number | null;
    essentialAnnualSpend?: number | null;
    expectedRealReturnPct: number;
    lifeEvents?: readonly PlanningLifeEvent[] | null;
    lifeExpectancyAge: number;
    monthlySavingsContribution: number;
    partnerAge?: number | null;
    partnerSocialSecurityMonthlyEst?: number | null;
    partnerSocialSecurityStartAge?: number | null;
    /** Macro sleeve weights used to blend historical real returns in block-bootstrap mode. */
    portfolioWeights?: HistoricalPortfolioWeights | null;
    retirementPreTaxAssets?: number | null;
    retirementRothAssets?: number | null;
    /** Return generation engine (`parametric` default in bare engine; `block_bootstrap` for 1928–2025). */
    returnModel?: ReturnModelMode | null;
    returnVolatilityPct: number;
    safeWithdrawalRatePct: number;
    seed?: number | null;
    simulations?: number | null;
    skipSensitivity?: boolean;
    /** Skip per-year percentile array construction & sorting (compute retirement/end scalars only). */
    skipSeries?: boolean;
    /** Deterministic FI waterfall / Coast-FI / after-tax progress only (0 Monte Carlo simulations). */
    skipSimulation?: boolean;
    socialSecurityMonthlyEst: number;
    socialSecurityStartAge: number;
    targetRetirementAge: number;
    taxableInvestedAssets?: number | null;
    /** Optional federal/state progressive or flat tax configuration (defaults to `Flat` in bare engine). */
    taxConfig?: TaxConfig | null;
    /** Retirement withdrawal rule (`fixed_real` default or `guardrails`). */
    withdrawalStrategy?: WithdrawalStrategyMode | null;
}
/** Full Monte Carlo retirement projection output (`camelCase` matching `personal-finance` & WASM contract). */
export interface MonteCarloResult {
    afterTaxFiProgressPct: number;
    afterTaxInvestedAssets: number;
    coastFiNumber: number;
    fatFiNumber: number;
    fiNumber: number;
    fiProgressPct: number;
    fiWaterfall: FiWaterfall;
    grossFiNumber: number;
    grossFiProgressPct: number;
    guardrails?: GuardrailsSummary | null;
    historicalDataSpan?: HistoricalDataSpan | null;
    isCoastFiReached: boolean;
    leanFiNumber: number;
    medianAtEnd: number;
    medianAtRetirement: number;
    p10AtEnd: number;
    p90AtEnd: number;
    projectedBucketsAtRetirement?: ProjectedBucketsSummary | null;
    projectedFiAgeP25: number | null;
    projectedFiAgeP50: number | null;
    projectedFiAgeP75: number | null;
    projectedFiYearP50: number | null;
    returnModel: ReturnModelMode;
    sensitivity?: MonteCarloSensitivity | null;
    series: readonly MonteCarloYearPoint[];
    spiaSummary?: MonteCarloSpiaSummary | null;
    successRatePct: number;
    taxMode: TaxRegimeMode;
    taxSummary?: MonteCarloTaxSummary | null;
    withdrawalStrategy: WithdrawalStrategyMode;
    yearsToFiP50: number | null;
}
/** Compact scenario summary used in the sensitivity matrix. */
export interface MonteCarloScenarioSnapshot {
    fiAgeP50: number | null;
    fiNumber: number;
    medianAtRetirement: number;
    successRatePct: number;
}
/** Sensitivity stress-test matrix around the baseline plan. */
export interface MonteCarloSensitivity {
    baseline: MonteCarloScenarioSnapshot;
    retire3YrsEarlier: MonteCarloScenarioSnapshot;
    retire3YrsLater: MonteCarloScenarioSnapshot;
    spendMinus15: MonteCarloScenarioSnapshot;
    spendPlus15: MonteCarloScenarioSnapshot;
    swr35FiNumber: number;
    swr45FiNumber: number;
}
/** Cross-path median execution summary when an adopted SPIA purchase executes in Monte Carlo. */
export interface MonteCarloSpiaSummary {
    executedPurchaseAge: number;
    fundedRoth: number;
    fundedTaxable: number;
    fundedTraditional: number;
    initialAnnualRealIncome: number;
    premiumPaid: number;
    upfrontTaxPaid: number;
}
/** Cross-path median lifetime tax, RMD, IRMAA, and Roth conversion statistics. */
export interface MonteCarloTaxSummary {
    medianEffectiveTaxRatePct: number;
    medianLifetimeFederalTax: number;
    medianLifetimeIrmaa: number;
    medianLifetimeRmdTotal: number;
    medianLifetimeRothConverted: number;
    medianLifetimeStateTax: number;
    medianPeakMarginalRatePct: number;
    medianTotalLifetimeTax: number;
    pctPathsHitIrmaa: number;
}
/** Single annual point along the Monte Carlo wealth fan curve. */
export interface MonteCarloYearPoint {
    age: number;
    p10: number;
    p25: number;
    p50: number;
    p75: number;
    p90: number;
    year: number;
}
/** Partner actuarial and Social Security inputs for Joint-and-Survivor SPIA evaluation. */
export interface PartnerSpiaInput {
    age: number;
    healthMultiplier?: number;
    reductionRule?: SurvivorReductionRule;
    sex?: Sex;
    ssAnnualReal?: number;
    ssStartAge?: number;
    /** Survivor continuation fraction (`0.50`, `0.75`, `1.00`; `0.0` falls back to single-life). */
    survivorPct?: number;
}
/** Partner configuration for couples Social Security claiming & survivor modeling. */
export interface PartnerSsInput {
    claimAge: number;
    currentAge: number;
    healthMultiplier?: number;
    piaMonthly: number;
    sex?: Sex;
}
/**
 * Recurring or one-time real cashflow event applied over `[start_age, end_age]` inclusive.
 *
 * Negative `annual_amount` represents an expense/outflow (e.g., pre-Medicare healthcare);
 * positive `annual_amount` represents an inflow or spend reduction (e.g., mortgage payoff).
 */
export interface PlanningLifeEvent {
    annualAmount: number;
    enabled?: boolean;
    endAge: number;
    id?: string;
    name?: string;
    startAge: number;
}
/** Projected 3-bucket balances at target retirement/purchase age across P25/P50/P75 percentiles. */
export interface ProjectedBucketsSummary {
    p25: AccountBalances;
    p50: AccountBalances;
    p75: AccountBalances;
}
/** Smooth fractional years-earlier impact of three actionable planning levers at the 90% odds threshold. */
export interface RetirementAgeLevers {
    extraSavings500MoYearsEarlier: number;
    guardrailsYearsEarlier: number;
    lowerSpend10kYrYearsEarlier: number;
}
/** One candidate retirement age evaluation along the full-lifecycle success curve. */
export interface RetirementAgePoint {
    calendarYear: number;
    medianAtEnd: number;
    medianAtRetirement: number;
    medianLifetimeTax: number;
    p10AtEnd: number;
    pre59BridgeYearsFunded: number;
    pre59BridgeYearsRequired: number;
    retirementAge: number;
    successRatePct: number;
}
/** Request payload for [`solve_retirement_age`]. */
export interface RetirementAgeSolverInput {
    computeLevers?: boolean;
    includeOptimalComparison?: boolean;
    maxAge?: number | null;
    minAge?: number | null;
    monteCarloBase: MonteCarloInput;
    optimalStrategies?: AdoptedStrategies | null;
    simulations?: number | null;
}
/** Complete output of [`solve_retirement_age`]. */
export interface RetirementAgeSolverResult {
    curve: readonly RetirementAgePoint[];
    earliestAge85Pct: number | null;
    earliestAge90Pct: number | null;
    earliestAge95Pct: number | null;
    levers: RetirementAgeLevers;
    optimalCurve?: readonly RetirementAgePoint[] | null;
    optimalEarliestAge90Pct?: number | null;
    strategyYearsEarlier?: number | null;
}
export type ReturnModelMode = "block_bootstrap" | "parametric";
/** One candidate point in the `0% / 12% / 22% / 24% / 32%` bracket sweep. */
export interface RothBracketSweepEntry {
    afterTaxWealthAt90: number;
    afterTaxWealthDelta: number;
    irmaaYears: number;
    irmaaYearsAvoided: number;
    lifetimeTax: number;
    lifetimeTaxSaved: number;
    peakMarginalRate: number;
    rmdReductionPctAtStart: number;
    targetBracketRatePct: number;
    totalConverted: number;
}
/** Complete inputs for `evaluate_roth_conversion_lab`. */
export interface RothConversionLabInput {
    /** Annual pension or other fixed ordinary income starting at `retirement_age`. */
    annualPensionIncome?: number;
    /** Target annual after-tax retirement spending in real (2026) dollars. */
    annualRetirementSpend: number;
    /** Cap conversions below the next Medicare IRMAA MAGI cliff in 2-year lookback years. */
    avoidIrmaaCliff?: boolean;
    /** Starting portfolio balances across Traditional, Taxable, and Roth accounts. */
    balances: AccountBalances;
    /** Starting age of the simulation (e.g. current age or retirement age). */
    currentAge: number;
    /** Last primary age for executing Roth conversions (inclusive). */
    endAge: number;
    /** Expected annual real return across invested buckets (decimal, default `0.05`). */
    expectedRealReturn?: number;
    /** Optional percentage-unit alias (e.g. `5.0` for 5%) overriding `expected_real_return` when set. */
    expectedRealReturnPct?: number | null;
    /**
     * Optional primary age when `tax_config.future_tax_rate_shift` / `tax_hike_multiplier` starts.
     * When `None`, tax stress parameters apply across all simulated years.
     */
    futureTaxHikeStartAge?: number | null;
    /** Prior 2-year MAGI used to seed the IRMAA lookback buffer before `current_age`. */
    initialLookbackMagi?: number;
    /** Optional partner age at simulation start (`None` for single filers). */
    partnerAge?: number | null;
    /** Partner gross annual Social Security benefit (real dollars, already claim-age adjusted). */
    partnerSsAnnual?: number;
    /** Partner Social Security claiming age (default `67`). */
    partnerSsStartAge?: number;
    /** Pay incremental conversion tax from Taxable brokerage first (`true`) vs. withhold from IRA (`false`). */
    payTaxFromTaxable?: boolean;
    /** Terminal age simulated (defaults to `95`). */
    planningAge?: number;
    /** Ordinary earned income in years before `retirement_age`. */
    preRetirementIncome?: number;
    /** Primary gross annual Social Security benefit (real dollars, already claim-age adjusted). */
    primarySsAnnual?: number;
    /** Primary Social Security claiming age (default `67`). */
    primarySsStartAge?: number;
    /** Real annual discount rate for lifetime tax PV (default `0.0` = undiscounted real dollars). */
    realDiscountRate?: number;
    /** Age at which retirement spending withdrawals begin. */
    retirementAge: number;
    /** Adopted SPIA real annual ordinary-taxable income stream. */
    spiaAnnualTaxableIncome?: number;
    /** Adopted SPIA real annual tax-free income stream (Roth SPIA or §72(b) excluded basis). */
    spiaAnnualTaxFreeIncome?: number;
    /** Age when adopted SPIA income begins (defaults to `retirement_age`). */
    spiaStartAge?: number | null;
    /** First primary age for executing Roth conversions (inclusive). */
    startAge: number;
    /** Optional primary age when a couple transitions to Single filing (widow's tax compression). */
    survivorSingleFilerAge?: number | null;
    /** Target federal statutory bracket ceiling percentage to fill (`0`, `12`, `22`, `24`, `32`). */
    targetBracketRatePct: number;
    /** Household federal & state tax configuration. */
    taxConfig?: TaxConfig;
}
/** Full output of the Roth Conversion & Bracket-Filling Lab. */
export interface RothConversionLabResult {
    afterTaxWealthAt90Baseline: number;
    afterTaxWealthAt90Converted: number;
    avgAnnualConversionRoom: number;
    baselineSchedule: readonly RothConversionYearRow[];
    bracketSweep: readonly RothBracketSweepEntry[];
    irmaaYearsAvoided: number;
    irmaaYearsBaseline: number;
    irmaaYearsConverted: number;
    lifetimeTaxBaseline: number;
    lifetimeTaxConverted: number;
    lifetimeTaxSaved: number;
    peakMarginalRateBaseline: number;
    peakMarginalRateConverted: number;
    recommendedBracketRatePct: number;
    rmdAtStartBaseline: number;
    rmdAtStartConverted: number;
    rmdReductionPctAtStart: number;
    rmdStartAge: number;
    schedule: readonly RothConversionYearRow[];
    totalConverted: number;
}
/** One simulated year in the Roth conversion schedule. */
export interface RothConversionYearRow {
    age: number;
    /** Gross ordinary income ceiling for the target bracket (`std_deduction + bracket_cap`). */
    bracketCapIncome: number;
    /** Incremental tax bill caused by the Roth conversion in this year. */
    conversionTax: number;
    endingRoth: number;
    endingTaxable: number;
    endingTraditional: number;
    /** Annual Medicare Part B + D IRMAA surcharge paid this year (2-year lookback). */
    irmaaSurcharge: number;
    /** Relevant Medicare IRMAA MAGI cliff threshold for this filing status. */
    irmaaThreshold: number;
    /** Peak federal ordinary marginal rate hit this year (decimal, e.g. `0.22`). */
    marginalRate: number;
    /** Net dollars deposited into Roth (equals `roth_conversion` when tax is paid from Taxable). */
    netToRoth: number;
    /**
     * Non-conversion AGI (ordinary income + taxable SS + realized LTCG).
     * Stacked with `roth_conversion`, total height equals year MAGI.
     */
    otherTaxableIncome: number;
    /** Mandatory Traditional IRA RMD taken this year. */
    rmdAmount: number;
    /** Gross Traditional IRA dollars converted to Roth (added to ordinary income). */
    rothConversion: number;
    /** Total federal + state + NIIT + IRMAA tax paid this year. */
    totalTax: number;
}
/** Selected-share evaluation metrics when comparing a user slider choice vs. optimal split. */
export interface SelectedAllocationSummary {
    aew: number;
    annuityDollars: number;
    annuityRothDollars: number;
    annuityShare: number;
    annuityTaxableDollars: number;
    annuityTraditionalDollars: number;
    initialAfterTaxSpiaIncome: number;
    liquidShareKept: number;
    upfrontTaxCostDollars: number;
}
/** Interactive input contract for the Social Security Claiming & Bridge Lab (Single or Couples). */
export interface SocialSecurityLabInput {
    /** Trust-fund depletion cut stress test as a decimal in `[0.0, 0.50]` (e.g. `0.0`, `0.15`, `0.23`). */
    benefitCutRate?: number;
    /** Optional primary age when the benefit cut begins (`None` = uniform cut across all years). */
    benefitCutStartAge?: number | null;
    bridgeFundingMode?: BridgeFundingMode;
    currentAge: number;
    filingStatus?: FilingStatus | null;
    marginalTaxRate?: number;
    otherTaxableIncome?: number;
    partner?: PartnerSsInput | null;
    portfolioRealReturn?: number;
    primaryClaimAge: number;
    primaryHealthMultiplier?: number;
    primaryPiaMonthly: number;
    primarySex?: Sex;
    realRate?: number;
    stateTaxesSocialSecurity?: boolean;
    stateTaxRate?: number;
    targetRetirementAge?: number;
    /**
     * Optional full progressive federal + 2026 state tax configuration.
     * When `Some` with `TaxRegimeMode::Progressive`, after-tax SS benefits are evaluated via
     * `compute_annual_tax_core` instead of flat `marginal_tax_rate` / `state_tax_rate`.
     */
    taxConfig?: TaxConfig | null;
}
/** Complete output of the Social Security Claiming & Bridge Lab. */
export interface SocialSecurityLabResult {
    ageGrid: readonly SsAgeGridEntry[];
    baseline62ExpectedPv: number;
    baseline67ExpectedPv: number;
    breakevenAgeVs62: number | null;
    bridgeCostNeeded: number;
    bridgeCostPortfolio: number;
    bridgeCostTreasuryLadder: number;
    bridgeYears: number;
    cumulativeSeries: readonly CumulativeSsPoint[];
    effectiveSsTaxRate: number;
    isCouple: boolean;
    optimalExpectedPv: number;
    optimalPartnerAge: number | null;
    optimalPrimaryAge: number;
    optimalPvGainVs62: number;
    partnerBenefitFactor: number | null;
    partnerMonthlyBenefit: number;
    primaryBenefitFactor: number;
    primaryMonthlyBenefit: number;
    probSurviveBreakeven: number | null;
    pvGainVs62: number;
    pvGainVs67: number;
    selectedExpectedPv: number;
    selectedPartnerAge: number | null;
    selectedPrimaryAge: number;
    spousalTopUpMonthly: number;
    survivorMonthlyBenefit: number;
    survivorMonthlyGainVs62: number;
}
/** Annual income-floor point for the `SpiaIncomeFloorChart` stacked area view. */
export interface SpiaIncomeFloorPoint {
    age: number;
    annuity: number;
    portfolioDrawdown: number;
    socialSecurity: number;
    survivalProb: number;
    totalIncome: number;
}
/** One cell in the claiming-age PV grid (9 ages for single; 4x4 key-age matrix for couples). */
export interface SsAgeGridEntry {
    combinedMonthlyBenefit: number;
    expectedPv: number;
    isOptimal: boolean;
    partnerClaimAge: number | null;
    primaryClaimAge: number;
    pvGainVs62: number;
    survivorMonthlyBenefit: number;
}
/**
 * Two-letter USPS jurisdiction code for all 50 U.S. states plus the District of Columbia.
 *
 * Variant order matches alphabetical full jurisdiction name (identical to `ALL_STATE_CODES`),
 * enabling O(1) index lookup into the embedded 51-state table.
 */
export type StateCode = "AL" | "AK" | "AZ" | "AR" | "CA" | "CO" | "CT" | "DE" | "DC" | "FL" | "GA" | "HI" | "ID" | "IL" | "IN" | "IA" | "KS" | "KY" | "LA" | "ME" | "MD" | "MA" | "MI" | "MN" | "MS" | "MO" | "MT" | "NE" | "NV" | "NH" | "NJ" | "NM" | "NY" | "NC" | "ND" | "OH" | "OK" | "OR" | "PA" | "RI" | "SC" | "SD" | "TN" | "TX" | "UT" | "VT" | "VA" | "WA" | "WV" | "WI" | "WY";
/** Broad state wage/ordinary income tax structure. */
export type StateTaxRegime = "none" | "flat" | "progressive";
/** Compact UI/dropdown summary for one U.S. state or DC. */
export interface StateTaxSummary {
    code: StateCode;
    name: string;
    regime: StateTaxRegime;
    retirementIncomeNote: string;
    taxesSocialSecurityNote: string;
    topMarginalRate: number;
}
/** Shared federal & state tax configuration for progressive/flat retirement tax calculations. */
export interface TaxConfig {
    /** Unrealized capital-gain fraction of taxable brokerage holdings (`0.0..=1.0`). */
    embeddedGainShare?: number;
    filingStatus?: FilingStatus;
    /** Effective flat retirement tax rate (decimal, e.g. `0.15`) used in `Flat` regime. */
    flatEffectiveRate?: number;
    /** Additive federal ordinary rate shift for sunset/tax-hike stress tests (e.g. `+0.03`). */
    futureTaxRateShift?: number;
    includeIrmaa?: boolean;
    includeNiit?: boolean;
    includeRmd?: boolean;
    /** Optional additive local/municipal income tax rate (decimal, e.g. `0.03876` for NYC). */
    localTaxRate?: number;
    partnerBirthYear?: number | null;
    /** Primary birth year for SECURE 2.0 RMD age (`<=1959` => 73; `>=1960` => 75). */
    primaryBirthYear?: number;
    regimeMode?: TaxRegimeMode;
    /**
     * Optional 2-letter U.S. state/DC code for 2026 progressive/flat state income tax modeling.
     * When `None`, falls back to legacy flat `state_tax_rate` + `state_taxes_social_security`.
     */
    stateCode?: StateCode | null;
    stateTaxesSocialSecurity?: boolean;
    /** Optional flat state income tax rate (decimal, e.g. `0.05` for 5%). */
    stateTaxRate?: number;
    /** Multiplicative rate stress factor (default `1.0`). */
    taxHikeMultiplier?: number;
}
export type TaxRegimeMode = "progressive" | "flat";
export type WithdrawalStrategyMode = "fixed_real" | "guardrails";
