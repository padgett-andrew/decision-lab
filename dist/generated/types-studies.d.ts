/** Gross investable balances across Traditional pre-tax, Taxable brokerage, and Roth buckets. */
export interface AccountBalances {
    roth: number;
    taxable: number;
    traditional: number;
}
export type AccountType = "traditional_ira" | "taxable" | "roth_ira";
export type ColaMode = "real_cpi" | "nominal" | "fixed_3pct";
/** Exact Bayesian posterior metrics and per-1,000 cohort counts. */
export interface ConfusionMetrics {
    fdr: number;
    fnPer1000: number;
    forRate: number;
    fpPer1000: number;
    fpPerTp: number | null;
    npv: number;
    positiveRate: number;
    ppv: number;
    tnPer1000: number;
    tpPer1000: number;
}
/** Pre-Social-Security bridge comparison between TIPS ladder, period-certain SPIA, and temp-life SPIA. */
export interface EarlyRetirementBridge {
    bridgeAnnualReal: number;
    bridgeShareOfWealth: number;
    bridgeYears: number;
    periodCertainCostDiff: number;
    periodCertainMortalityCreditBps: number;
    periodCertainPayoutRate: number;
    periodCertainSpiaCost: number;
    purchaseAge: number;
    remainingInvestableWealth: number;
    ssStartAge: number;
    tempLifeCumMortalityProb: number;
    tempLifeGrossPayoutRate: number;
    tempLifeMortalityCreditBps: number;
    tempLifeNetPayoutRate: number;
    tipsBridgeCost: number;
    tipsBridgePayoutRate: number;
}
export type FundingOrder = "optimal" | "trad_first" | "taxable_first";
/** Compact 5-year mortality anchor table (`camelCase` interactive wire contract). */
export interface MortalityAnchors {
    anchorAges: readonly number[];
    annuitantFemaleQx: readonly number[];
    annuitantMaleQx: readonly number[];
    femaleQx: readonly number[];
    maleQx: readonly number[];
    sourceLabel: string;
    terminalAge: number;
}
export type MortalityBasis = "general_pop" | "annuitant";
/** Request payload for `computeNflAirDensity`. */
export interface NflAirDensityRequest {
    altimeterInhg?: number | null;
    dewpointF?: number | null;
    elevationFt: number;
    isOutdoor: boolean;
    tempF: number;
}
/** Advanced half-aware `(gsr, hsr)` clock state. */
export interface NflClockState {
    gsr: number;
    hsr: number;
}
/** Request payload for `nflDomeEquivalentDistance`. */
export interface NflDomeEquivRequest {
    model: NflModelParams;
    targetEtaFixed: number;
}
/** Request payload for `evaluateNflFourthDown`. */
export interface NflEvalRequest {
    kicker: NflKickerProfile;
    model: NflModelParams;
    state: NflLabState;
}
/** One distance point along the interactive EWPA-vs-distance curve. */
export interface NflEwpaCurvePoint {
    distance: number;
    ewpaMean: number;
    ewpaP05: number;
    ewpaP95: number;
}
/** Request payload for `evaluateNflEwpaCurve`. */
export interface NflEwpaCurveRequest {
    distances: readonly number[];
    kicker: NflKickerProfile;
    model: NflModelParams;
    state: NflLabState;
}
/** Complete Study 01 4th-down evaluation result. */
export interface NflFourthDownEval {
    breakevenActive: number;
    breakevenBurn: number;
    breakevenKeep: number;
    closeFinishPct: number;
    domeEquiv: number;
    ewpaMean: number;
    ewpaP05: number;
    ewpaP95: number;
    ewpGo: number;
    ewpKickMean: number;
    pConv: number;
    post: NflKickPosterior;
    puntDelay: NflPuntSummary;
    puntNow: NflPuntSummary;
    recommended: NflRecommendedAction;
    timeoutCostPct: number;
    weatherPenalty: number;
    wpMake: number;
    wpMiss: number;
    yardline100: number;
}
/** Partial-pooled hierarchical kicker posterior parameters. */
export interface NflKickerProfile {
    covBetaTheta?: readonly number[] | null;
    thetaMean: number;
    thetaSd: number;
}
/** Posterior predictive field-goal make probability summary and decomposed atmosphere. */
export interface NflKickPosterior {
    axial: number;
    crosswind: number;
    /** Fixed-effects log-odds (used for exact dome-equivalent distance inversion). */
    etaMean: number;
    etaSd: number;
    /** Total log-odds including kicker random effect `theta_k`. */
    etaTotalMean: number;
    mean: number;
    p05: number;
    p95: number;
    rho: number;
}
/** Request payload for `predictNflKickPosterior`. */
export interface NflKickPosteriorRequest {
    elevationFt: number;
    hasPrecip?: boolean;
    isOutdoor: boolean;
    kickDistance: number;
    kicker: NflKickerProfile;
    model: NflModelParams;
    tempF: number;
    windAngleDeg: number;
    windMph: number;
}
/** Complete interactive 4th-down game state and atmospheric kicking conditions. */
export interface NflLabState {
    burnedTimeout?: boolean;
    defteamTimeouts: number;
    elevationFt: number;
    /** Game seconds remaining (`0..=3600` across Q1..Q4). */
    gsr: number;
    hasPrecip?: boolean;
    hsr?: number | null;
    isOutdoor: boolean;
    kickDistance: number;
    scoreDiff: number;
    spread: number;
    tempF: number;
    timeoutsBefore: number;
    totalLine?: number;
    /** Angle relative to field axis in degrees (`< 0` = unknown/isotropic `2/pi`). */
    windAngleDeg: number;
    windMph: number;
    yardline100?: number | null;
    ydstogo: number;
}
/** Fitted Study 01 model coefficients supplied by the static `decision-lab-nfl.json` bundle. */
export interface NflModelParams {
    closeFinishBeta: readonly number[];
    convBeta: readonly number[];
    kickBeta: readonly number[];
    kickCovFixed: readonly (readonly number[])[];
    lateToValueWp: number;
    puntLookup: Readonly<Record<string, NflPuntLookupEntry>>;
    seasonCenter?: number;
    standardDomeAirDensity?: number;
    wpBeta: readonly number[];
}
/** Empirical punt landing distribution quantiles for a given `yardline100` bucket. */
export interface NflPuntLookupEntry {
    medianOppOwn: number;
    oppYl100Quantiles: readonly number[];
    tbPct: number;
}
/** Expected punt win probability and landing field-position summary. */
export interface NflPuntSummary {
    ewp: number;
    medianOppOwn: number;
    tbPct: number;
}
/** Optimal 4th-down decision recommendation. */
export type NflRecommendedAction = "punt" | "delay_punt" | "field_goal" | "go_for_it";
/** Request payload for `nflTimeoutOptionValue` and `nflCloseFinishProb`. */
export interface NflTimeoutValueRequest {
    closeFinishBeta: readonly number[];
    gsr: number;
    hsr?: number | null;
    lateToValueWp: number;
    posteamSpread: number;
    scoreDiff: number;
    timeoutsBefore: number;
}
/** Request payload for `predictNflWinProb`. */
export interface NflWinProbRequest {
    defteamTo: number;
    down?: number;
    gsr: number;
    hsr?: number | null;
    posteamSpread: number;
    posteamTo: number;
    scoreDiff: number;
    totalLine?: number;
    wpBeta: readonly number[];
    yardline100: number;
    ydstogo?: number;
}
/** Complete 20-field optimal annuitization result (16 bundle fields + 4 WASM fields per `#5`). */
export interface OptimalResult {
    aewFullSpia: number;
    aewOptimal: number;
    annuityRothDollars: number;
    annuityTaxableDollars: number;
    annuityTraditionalDollars: number;
    baseReserveShare: number;
    effectiveAfterTaxMwr: number;
    guaranteedFloorShareAt85: number;
    initialAfterTaxGuaranteedIncome: number;
    initialAfterTaxSpiaIncome: number;
    liquidCeRealReturn: number;
    liquidEquityWeight: number;
    liquidRothDollars: number;
    liquidTaxableDollars: number;
    liquidTraditionalDollars: number;
    optimalAnnuityShare: number;
    optimalDrawdownShare: number;
    optimalReserveShare: number;
    upfrontTaxCostDollars: number;
    welfareGainDollars: number;
}
/** One log-spaced prevalence point for the interactive Study 02 PPV & regime curve. */
export interface PrevalenceCurvePoint {
    optimalRegime: ScreeningRegime;
    ppvSingle: number;
    ppvTwoStage: number;
    prevalence: number;
    singleNetBenefitPer1000: number;
}
/** Request payload for `build_prevalence_curve`. */
export interface PrevalenceCurveRequest {
    maxPrevalence?: number;
    minPrevalence?: number;
    nPoints?: number;
    params: ScreeningParams;
}
/** Contiguous piecewise-linear prevalence interval `[pMin, pMax]` where `regime` minimizes expected loss. */
export interface RegimeInterval {
    pMax: number;
    pMin: number;
    regime: ScreeningRegime;
}
/** Expected misclassification + testing losses across all 4 regimes (`camelCase` wire fields). */
export interface RegimeLosses {
    alwaysIntervene: number;
    neverTest: number;
    singleTest: number;
    twoStageConfirm: number;
}
/** Complete Study 02 interactive evaluation output. */
export interface ScreeningEvaluation {
    active: ConfusionMetrics;
    lossesPer1000: RegimeLosses;
    lossesPerCase: RegimeLosses;
    optimalRegime: ScreeningRegime;
    optimalSavingsVsNeverPer1000: number;
    regimeIntervals: readonly RegimeInterval[];
    single: ConfusionMetrics;
    singleTestNetBenefitPer1000: number;
    singleTestThresholds: SingleTestThresholds;
    thresholdPStar: number;
    twoStage: TwoStageMetrics;
    twoStageNetBenefitPer1000: number;
}
/** Interactive parameter payload for Study 02 (`evaluateScreening` / `buildScreeningPrevalenceCurve`). */
export interface ScreeningParams {
    confirmSensitivity: number;
    confirmSpecificity: number;
    confirmTestCost: number;
    correlation: number;
    fpCost: number;
    harmRatio: number;
    prevalence: number;
    sensitivity: number;
    specificity: number;
    testCost: number;
    twoStageEnabled?: boolean;
}
/** Four mutually exclusive screening decision regimes. */
export type ScreeningRegime = "never_test" | "single_test" | "two_stage_confirm" | "always_intervene";
export type Sex = "male" | "female" | "unisex";
/** Pauker-Kassirer (1980) single-test boundaries `(pTest, pStar, pTreat)`. */
export interface SingleTestThresholds {
    pStar: number;
    pTest: number;
    pTreat: number;
}
/** Interactive WASM evaluation response matching `apadgett-com/src/scripts/spia-lab/types.ts`. */
export interface SpiaEvaluation {
    earlyBridge: EarlyRetirementBridge | null;
    optimal: OptimalResult;
    pricing: SpiaPricing;
    strategies: readonly StrategySummary[];
    totalWealth: number;
}
/** Complete parameter specification for a multi-account SPIA pricing & lifecycle decision. */
export interface SpiaParams {
    bequestStrength: number;
    colaMode: ColaMode;
    embeddedGainShare: number;
    healthMultiplier: number;
    inflationRate: number;
    insurerLoad: number;
    ltcShockCost: number;
    ltcShockProb: number;
    marginalTaxRate: number;
    periodCertainYears: number;
    planningAge: number;
    purchaseAge: number;
    realRate: number;
    riskAversion: number;
    rothBalance: number;
    sex: Sex;
    ssAnnualReal: number;
    ssStartAge: number;
    targetAnnualSpending: number;
    taxableBalance: number;
    traditionalBalance: number;
}
/** Complete 32-field SPIA pricing result (29 bundle fields + 3 WASM fields per `#5` section 1). */
export interface SpiaPricing {
    adverseSelectionWedge: number;
    afterTaxBreakevenPvAge: number | null;
    afterTaxMwrBuyer: number;
    afterTaxMwrGeneralPop: number;
    annualInitialIncomePer100k: number;
    basisRecoveryYears: number;
    breakevenPvAge: number;
    breakevenRealAge: number;
    exclusionRatio: number;
    fairPayoutRateAnnuitant: number;
    fairPayoutRateGeneralPop: number;
    healthSelectionEdge: number;
    lifeExpectancyAnnuitant: number;
    lifeExpectancyBuyer: number;
    lifeExpectancyGeneralPop: number;
    loadWedge: number;
    ltcgRate: number;
    marketPayoutRate: number;
    mortalityCreditAnnualDollars: number;
    mortalityCreditRateBoost: number;
    mwrActuariallyFair: number;
    mwrAnnuitant: number;
    mwrBuyer: number;
    mwrGeneralPop: number;
    probBeatBreakevenPv: number;
    probSurvive85: number;
    probSurvive90: number;
    probSurvive95: number;
    taxableUpfrontRate: number;
    taxSummaryNote: string;
    tipsLadderPayoutRate: number;
    upfrontTaxRate: number;
}
export type StrategyId = "equities_100" | "self_insure_60_40" | "pre_ss_bridge" | "tips_ladder" | "optimal_partial_spia" | "full_spia";
/** Deterministic after-tax counterfactual comparison metrics for one retirement income strategy. */
export interface StrategySummary {
    aew: number;
    annuityShare: number;
    expectedRealBequest: number;
    incomeAt85Real: number;
    incomeAt95Real: number;
    initialAnnualRealIncome: number;
    label: string;
    liquidityAtAge80: number;
    shortfallAge: number | null;
    strategyId: StrategyId;
}
/** Complete single-life discrete survival distribution from `purchase_age` through `terminal_age`. */
export interface SurvivalCurve {
    ages: readonly number[];
    basis: MortalityBasis;
    deathProbs: readonly number[];
    healthMultiplier: number;
    lifeExpectancy: number;
    medianRemainingYears: number;
    midYearSurvival: readonly number[];
    probSurvive85: number;
    probSurvive90: number;
    probSurvive95: number;
    purchaseAge: number;
    qx: readonly number[];
    sex: Sex;
    survival: readonly number[];
}
export type SurvivorReductionRule = "either_death" | "primary_death_only";
/** Two-stage confirmatory screening metrics combining confusion counts and effective Se/Sp. */
export interface TwoStageMetrics {
    effectiveSe: number;
    effectiveSp: number;
    fdr: number;
    fnPer1000: number;
    forRate: number;
    fpPer1000: number;
    fpPerTp: number | null;
    jointFpr: number;
    npv: number;
    positiveRate: number;
    ppv: number;
    stage1PositivesPer1000: number;
    tnPer1000: number;
    tpPer1000: number;
}
/** Effective operating characteristics of serial confirmatory testing (T1+ AND T2+) under correlation `rho`. */
export interface TwoStageOperatingChars {
    effectiveSensitivity: number;
    effectiveSpecificity: number;
    jointFpr: number;
    rho: number;
    stage2CondFpr: number;
    stage2CondSe: number;
}
