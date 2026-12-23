/** Tax, Roth conversion, Monte Carlo, historical returns, guardrails, and Joint Optimizer types. */
import type { AccountBalances, ColaMode, FundingOrder, Sex } from "./types-spia.js";
export type FilingStatus = "single" | "mfj" | "SINGLE" | "MFJ";
export type TaxRegimeMode = "progressive" | "flat" | "PROGRESSIVE" | "FLAT";
export type ReturnModelMode = "block_bootstrap" | "parametric";
export type WithdrawalStrategyMode = "fixed_real" | "guardrails";
export type StateCode = "AL" | "AK" | "AZ" | "AR" | "CA" | "CO" | "CT" | "DE" | "DC" | "FL" | "GA" | "HI" | "ID" | "IL" | "IN" | "IA" | "KS" | "KY" | "LA" | "ME" | "MD" | "MA" | "MI" | "MN" | "MS" | "MO" | "MT" | "NE" | "NV" | "NH" | "NJ" | "NM" | "NY" | "NC" | "ND" | "OH" | "OK" | "OR" | "PA" | "RI" | "SC" | "SD" | "TN" | "TX" | "UT" | "VT" | "VA" | "WA" | "WV" | "WI" | "WY";
export type StateTaxRegime = "none" | "flat" | "progressive";
export interface StateTaxSummary {
    readonly code: StateCode;
    readonly name: string;
    readonly regime: StateTaxRegime;
    readonly topMarginalRate: number;
    readonly taxesSocialSecurityNote: string;
    readonly retirementIncomeNote: string;
}
export interface TaxConfig {
    readonly filingStatus?: FilingStatus;
    readonly regimeMode?: TaxRegimeMode;
    readonly mode?: TaxRegimeMode;
    readonly flatEffectiveRate?: number;
    readonly stateTaxRate?: number;
    readonly stateTaxesSocialSecurity?: boolean;
    readonly stateCode?: StateCode | null;
    readonly localTaxRate?: number;
    readonly includeNiit?: boolean;
    readonly enableNiit?: boolean;
    readonly includeIrmaa?: boolean;
    readonly enableIrmaa?: boolean;
    readonly includeRmd?: boolean;
    readonly enableRmd?: boolean;
    readonly embeddedGainShare?: number;
    readonly futureTaxRateShift?: number;
    readonly taxHikeMultiplier?: number;
    readonly primaryBirthYear?: number;
    readonly partnerBirthYear?: number | null;
}
export interface AdoptedSpiaStrategy {
    readonly enabled: boolean;
    readonly purchaseAge: number;
    readonly annuityShare: number;
    readonly survivorPct: number;
    readonly colaMode: ColaMode;
    readonly periodCertainYears: number;
    readonly insurerLoad: number;
    readonly fundingOrder: FundingOrder;
    readonly primarySex?: Sex;
    readonly partnerSex?: Sex;
    readonly primaryHealthMultiplier?: number;
    readonly partnerHealthMultiplier?: number;
}
export interface AdoptedSocialSecurityStrategy {
    readonly enabled: boolean;
    readonly primaryClaimAge: number;
    readonly partnerClaimAge: number | null;
    readonly primaryPiaMonthly: number;
    readonly partnerPiaMonthly: number;
}
export interface AdoptedRothConversionStrategy {
    readonly enabled: boolean;
    readonly targetBracketRatePct: number;
    readonly startAge: number;
    readonly endAge: number;
    readonly payTaxFromTaxable: boolean;
    readonly avoidIrmaaCliff: boolean;
}
export interface AdoptedContributionMixStrategy {
    readonly enabled: boolean;
    readonly roth401kSharePct: number;
    readonly partnerRoth401kSharePct?: number | null;
}
export interface AdoptedStrategies {
    readonly spia?: AdoptedSpiaStrategy | null;
    readonly socialSecurity?: AdoptedSocialSecurityStrategy | null;
    readonly rothConversion?: AdoptedRothConversionStrategy | null;
    readonly contributionMix?: AdoptedContributionMixStrategy | null;
}
export interface AnnualTaxInput {
    readonly ordinaryIncome: number;
    readonly ltcgIncome?: number;
    readonly longTermCapitalGains?: number;
    readonly ssGross?: number;
    readonly socialSecurityGross?: number;
    readonly otherNetInvestmentIncome?: number;
    readonly primaryAge: number;
    readonly partnerAge?: number | null;
    readonly irmaaLookbackMagi?: number | null;
    readonly priorMagiForIrmaa?: number | null;
    readonly retirementOrdinaryIncome?: number | null;
}
export interface BracketHeadroom {
    readonly rate: number;
    readonly statutoryRate: number;
    readonly upperTaxableIncome: number;
    readonly remainingRoom: number;
}
export interface AnnualTaxBreakdown {
    readonly grossIncome: number;
    readonly magi: number;
    readonly standardDeduction: number;
    readonly taxableSs: number;
    readonly taxableSsFraction: number;
    readonly ssTorpedoInclusion: number;
    readonly taxableOrdinaryIncome: number;
    readonly taxableLtcgIncome: number;
    readonly totalTaxableIncome: number;
    readonly federalOrdinaryTax: number;
    readonly federalLtcgTax: number;
    readonly niitTax: number;
    readonly federalTotalTax: number;
    readonly stateTaxableIncome: number;
    readonly stateTax: number;
    readonly irmaaSurcharge: number;
    readonly irmaaTier: number;
    readonly totalTax: number;
    readonly marginalOrdinaryRate: number;
    readonly effectiveMarginalRate: number;
    readonly effectiveTaxRate: number;
    readonly headroomToNextBracket: number;
    readonly headroomToNextIrmaaCliff: number | null;
    readonly bracketHeadroom: readonly BracketHeadroom[];
}
export interface RothConversionLabInput {
    readonly currentAge: number;
    readonly partnerAge?: number | null;
    readonly retirementAge: number;
    readonly planningAge?: number;
    readonly balances: AccountBalances;
    readonly annualRetirementSpend?: number;
    readonly annualSpending?: number;
    readonly expectedRealReturn?: number;
    readonly expectedRealReturnPct?: number;
    readonly preRetirementIncome?: number;
    readonly annualPensionIncome?: number;
    readonly primarySsAnnual?: number;
    readonly primarySsAnnualReal?: number;
    readonly primarySsStartAge?: number;
    readonly partnerSsAnnual?: number;
    readonly partnerSsAnnualReal?: number;
    readonly partnerSsStartAge?: number;
    readonly spiaAnnualTaxableIncome?: number;
    readonly annualPensionOrSpia?: number;
    readonly spiaAnnualTaxFreeIncome?: number;
    readonly spiaStartAge?: number | null;
    readonly pensionOrSpiaStartAge?: number | null;
    readonly targetBracketRatePct: number;
    readonly startAge: number;
    readonly endAge: number;
    readonly payTaxFromTaxable?: boolean;
    readonly avoidIrmaaCliff?: boolean;
    readonly taxConfig?: TaxConfig;
    readonly futureTaxHikeStartAge?: number | null;
    readonly realDiscountRate?: number;
    readonly initialLookbackMagi?: number;
    readonly survivorSingleFilerAge?: number | null;
}
export interface RothConversionYearRow {
    readonly age: number;
    readonly otherTaxableIncome: number;
    readonly rothConversion: number;
    readonly netToRoth: number;
    readonly conversionTax: number;
    readonly rmdAmount: number;
    readonly totalTax: number;
    readonly marginalRate: number;
    readonly irmaaSurcharge: number;
    readonly bracketCapIncome: number;
    readonly irmaaThreshold: number;
    readonly endingTraditional: number;
    readonly endingTaxable: number;
    readonly endingRoth: number;
}
export interface RothBracketSweepPoint {
    readonly targetBracketRatePct: number;
    readonly totalConverted: number;
    readonly lifetimeTax: number;
    readonly lifetimeTaxSaved: number;
    readonly rmdReductionPctAtStart: number;
    readonly peakMarginalRate: number;
    readonly afterTaxWealthAt90: number;
    readonly afterTaxWealthDelta: number;
    readonly irmaaYears: number;
    readonly irmaaYearsAvoided: number;
}
export interface RothConversionLabResult {
    readonly rmdStartAge: number;
    readonly totalConverted: number;
    readonly avgAnnualConversionRoom: number;
    readonly lifetimeTaxBaseline: number;
    readonly lifetimeTaxConverted: number;
    readonly lifetimeTaxSaved: number;
    readonly rmdAtStartBaseline: number;
    readonly rmdAtStartConverted: number;
    readonly rmdReductionPctAtStart: number;
    readonly peakMarginalRateBaseline: number;
    readonly peakMarginalRateConverted: number;
    readonly afterTaxWealthAt90Baseline: number;
    readonly afterTaxWealthAt90Converted: number;
    readonly irmaaYearsBaseline: number;
    readonly irmaaYearsConverted: number;
    readonly irmaaYearsAvoided: number;
    readonly recommendedBracketRatePct: number;
    readonly schedule: readonly RothConversionYearRow[];
    readonly baselineSchedule: readonly RothConversionYearRow[];
    readonly bracketSweep: readonly RothBracketSweepPoint[];
}
export interface PlanningLifeEvent {
    readonly id: string;
    readonly name: string;
    readonly startAge: number;
    readonly endAge: number;
    readonly annualAmount: number;
    readonly enabled: boolean;
}
export interface HistoricalPortfolioWeights {
    readonly equityWeight: number;
    readonly bondWeight: number;
    readonly cashWeight: number;
    readonly managedFuturesWeight?: number;
    readonly unclassifiedWeight?: number;
    readonly intlEquityShare?: number;
    readonly leverageRatio?: number;
}
export interface HistoricalDataSpan {
    readonly startYear: number;
    readonly endYear: number;
    readonly years: number;
    readonly blockSizeYears: number;
}
export interface HistoricalStatsSummary {
    readonly arithmeticMeanPct: number;
    readonly geometricMeanPct: number;
    readonly volatilityPct: number;
    readonly worstYearPct: number;
    readonly bestYearPct: number;
    readonly worstThreeYearCumulativePct: number;
}
export interface GuytonKlingerConfig {
    readonly upperGuardrailPct: number;
    readonly lowerGuardrailPct: number;
    readonly cutAdjustmentPct: number;
    readonly raiseAdjustmentPct: number;
    readonly capitalPreservationMinRemainingYears: number;
    readonly defaultInflationRate: number;
    readonly maxSpendMultiplier: number;
}
export type GuardrailAction = "none" | "inflation_freeze" | "capital_preservation" | "prosperity";
export interface GuardrailYearInput {
    readonly currentRealSpend: number;
    readonly baseAnnualSpend?: number;
    readonly guaranteedIncome: number;
    readonly portfolioBalance: number;
    readonly initialWithdrawalRate: number;
    readonly previousYearRealReturn: number;
    readonly inflationRate: number;
    readonly yearsRemaining: number;
    readonly config?: Partial<GuytonKlingerConfig>;
}
export interface GuardrailYearResult {
    readonly adjustedRealSpend: number;
    readonly netPortfolioWithdrawal: number;
    readonly effectiveWithdrawalRate: number;
    readonly action: GuardrailAction;
    readonly inflationFrozen: boolean;
    readonly capitalPreservationCut: boolean;
    readonly prosperityRaise: boolean;
}
export interface GuardrailsSummary {
    readonly guardrailSuccessRate: number;
    readonly medianAnnualSpendingFloor: number;
    readonly p10AnnualSpendingFloor: number;
    readonly medianAverageAnnualSpending: number;
    readonly avgCutYears: number;
    readonly avgFreezeYears: number;
    readonly avgRaiseYears: number;
    readonly pctPathsWithAnyCut: number;
}
export interface MonteCarloInput {
    readonly currentInvestedAssets: number;
    readonly currentAge: number;
    readonly targetRetirementAge: number;
    readonly lifeExpectancyAge: number;
    readonly monthlySavingsContribution: number;
    readonly annualRetirementSpend: number;
    readonly socialSecurityMonthlyEst: number;
    readonly socialSecurityStartAge: number;
    readonly expectedRealReturnPct: number;
    readonly returnVolatilityPct: number;
    readonly safeWithdrawalRatePct: number;
    readonly currentYear?: number;
    readonly partnerAge?: number | null;
    readonly partnerSocialSecurityMonthlyEst?: number;
    readonly partnerSocialSecurityStartAge?: number;
    readonly annualPensionOrOtherIncome?: number;
    readonly taxableInvestedAssets?: number;
    readonly retirementPreTaxAssets?: number;
    readonly retirementRothAssets?: number;
    readonly effectiveRetirementTaxRatePct?: number;
    readonly essentialAnnualSpend?: number;
    readonly lifeEvents?: readonly PlanningLifeEvent[];
    readonly returnModel?: ReturnModelMode;
    readonly portfolioWeights?: HistoricalPortfolioWeights;
    readonly blockSizeYears?: number;
    readonly withdrawalStrategy?: WithdrawalStrategyMode;
    readonly skipSensitivity?: boolean;
    readonly skipSeries?: boolean;
    readonly skipSimulation?: boolean;
    readonly simulations?: number;
    readonly seed?: number;
    readonly taxConfig?: TaxConfig;
    readonly adoptedStrategies?: AdoptedStrategies;
    readonly annualPreTaxContribution?: number;
    readonly annualRothContribution?: number;
    readonly annualTaxableContribution?: number;
    readonly annualIncomeGross?: number;
}
export interface FiWaterfall {
    readonly grossFiNumber: number;
    readonly guaranteedIncomeOffset: number;
    readonly preSsBridgeReserve: number;
    readonly lifeEventsPvImpact: number;
    readonly adjustedFiNumber: number;
    readonly annualGuaranteedIncome: number;
    readonly netAnnualWithdrawalPostSs: number;
}
export interface MonteCarloScenarioSnapshot {
    readonly fiNumber: number;
    readonly successRatePct: number;
    readonly fiAgeP50: number | null;
    readonly medianAtRetirement: number;
}
export interface MonteCarloSensitivity {
    readonly spendMinus15: MonteCarloScenarioSnapshot;
    readonly baseline: MonteCarloScenarioSnapshot;
    readonly spendPlus15: MonteCarloScenarioSnapshot;
    readonly retire3YrsEarlier: MonteCarloScenarioSnapshot;
    readonly retire3YrsLater: MonteCarloScenarioSnapshot;
    readonly swr35FiNumber: number;
    readonly swr45FiNumber: number;
}
export interface MonteCarloYearPoint {
    readonly age: number;
    readonly year: number;
    readonly p10: number;
    readonly p25: number;
    readonly p50: number;
    readonly p75: number;
    readonly p90: number;
}
export interface MonteCarloTaxSummary {
    readonly medianLifetimeFederalTax: number;
    readonly medianLifetimeStateTax: number;
    readonly medianLifetimeIrmaa: number;
    readonly medianTotalLifetimeTax: number;
    readonly medianEffectiveTaxRatePct: number;
    readonly medianPeakMarginalRatePct: number;
    readonly medianLifetimeRmdTotal: number;
    readonly medianLifetimeRothConverted: number;
    readonly pctPathsHitIrmaa: number;
}
export interface MonteCarloSpiaSummary {
    readonly executedPurchaseAge: number;
    readonly premiumPaid: number;
    readonly initialAnnualRealIncome: number;
    readonly fundedTraditional: number;
    readonly fundedTaxable: number;
    readonly fundedRoth: number;
    readonly upfrontTaxPaid: number;
}
export interface ProjectedBucketPercentiles {
    readonly p25: AccountBalances;
    readonly p50: AccountBalances;
    readonly p75: AccountBalances;
}
export interface MonteCarloResult {
    readonly grossFiNumber: number;
    readonly fiNumber: number;
    readonly fiWaterfall: FiWaterfall;
    readonly leanFiNumber: number;
    readonly fatFiNumber: number;
    readonly fiProgressPct: number;
    readonly grossFiProgressPct: number;
    readonly afterTaxInvestedAssets: number;
    readonly afterTaxFiProgressPct: number;
    readonly coastFiNumber: number;
    readonly isCoastFiReached: boolean;
    readonly projectedFiAgeP50: number | null;
    readonly projectedFiYearP50: number | null;
    readonly projectedFiAgeP25: number | null;
    readonly projectedFiAgeP75: number | null;
    readonly yearsToFiP50: number | null;
    readonly successRatePct: number;
    readonly medianAtRetirement: number;
    readonly medianAtEnd: number;
    readonly p10AtEnd: number;
    readonly p90AtEnd: number;
    readonly series: readonly MonteCarloYearPoint[];
    readonly returnModel: ReturnModelMode;
    readonly historicalDataSpan?: HistoricalDataSpan;
    readonly withdrawalStrategy: WithdrawalStrategyMode;
    readonly guardrails?: GuardrailsSummary;
    readonly sensitivity?: MonteCarloSensitivity;
    readonly taxMode: "flat" | "progressive";
    readonly taxSummary?: MonteCarloTaxSummary;
    readonly projectedBucketsAtRetirement?: ProjectedBucketPercentiles;
    readonly spiaSummary?: MonteCarloSpiaSummary;
}
export interface BucketProjectionInput {
    readonly currentAge: number;
    readonly targetAge: number;
    readonly balances: AccountBalances;
    readonly annualPreTaxContribution?: number;
    readonly annualRothContribution?: number;
    readonly annualTaxableContribution?: number;
    readonly expectedRealReturnPct: number;
    readonly returnVolatilityPct: number;
    readonly returnModel?: ReturnModelMode;
    readonly portfolioWeights?: HistoricalPortfolioWeights;
    readonly blockSizeYears?: number;
    readonly simulations?: number;
    readonly seed?: number;
}
export interface BucketProjectionResult extends ProjectedBucketPercentiles {
    readonly targetAge: number;
}
export interface RetirementAgeSolverInputBase {
    readonly minAge?: number | null;
    readonly maxAge?: number | null;
    readonly simulations?: number | null;
    readonly includeOptimalComparison?: boolean;
    readonly optimalStrategies?: AdoptedStrategies | null;
    readonly computeLevers?: boolean;
}
export type RetirementAgeSolverInput = (RetirementAgeSolverInputBase & {
    readonly monteCarloBase: MonteCarloInput;
    readonly baseline?: never;
}) | (RetirementAgeSolverInputBase & {
    readonly baseline: MonteCarloInput;
    readonly monteCarloBase?: never;
});
export interface RetirementAgePoint {
    readonly retirementAge: number;
    readonly calendarYear: number;
    readonly successRatePct: number;
    readonly medianAtRetirement: number;
    readonly p10AtEnd: number;
    readonly medianAtEnd: number;
    readonly pre59BridgeYearsRequired: number;
    readonly pre59BridgeYearsFunded: number;
    readonly medianLifetimeTax: number;
}
export interface RetirementAgeLevers {
    readonly extraSavings500MoYearsEarlier: number;
    readonly lowerSpend10kYrYearsEarlier: number;
    readonly guardrailsYearsEarlier: number;
}
export interface RetirementAgeSolverResult {
    readonly curve: readonly RetirementAgePoint[];
    readonly earliestAge85Pct: number | null;
    readonly earliestAge90Pct: number | null;
    readonly earliestAge95Pct: number | null;
    readonly optimalCurve?: readonly RetirementAgePoint[] | null;
    readonly optimalEarliestAge90Pct?: number | null;
    readonly strategyYearsEarlier?: number | null;
    readonly levers: RetirementAgeLevers;
}
export type JointOptimizationGoal = "highest_odds" | "balanced" | "tax_efficiency" | "early_retirement" | "max_legacy";
export type JointLeverId = "social_security" | "roth_conversion" | "spia" | "contribution_mix";
export interface JointOptimizerInputBase {
    readonly goal?: JointOptimizationGoal;
    readonly includeSocialSecurity?: boolean;
    readonly includeRothConversion?: boolean;
    readonly includeSpia?: boolean;
    readonly includeContributionMix?: boolean;
    readonly annualWorkplace401kTotal?: number;
    readonly annualIncomeGross?: number;
    readonly current401kRothSharePct?: number;
    readonly maxAnnuityShare?: number;
    readonly maxSpiaShare?: number;
    readonly avoidIrmaaCliff?: boolean;
    readonly useGuardrails?: boolean;
    readonly futureTaxHikeMultiplier?: number | null;
    readonly futureTaxRateShift?: number | null;
    readonly primaryPiaMonthly?: number;
    readonly partnerPiaMonthly?: number;
    readonly primarySex?: Sex;
    readonly partnerSex?: Sex;
    readonly primaryHealthMultiplier?: number;
    readonly partnerHealthMultiplier?: number;
    readonly spiaColaMode?: ColaMode;
    readonly spiaSurvivorPct?: number;
    readonly spiaInsurerLoad?: number;
    readonly spiaPeriodCertainYears?: number;
    readonly spiaFundingOrder?: FundingOrder;
    readonly spiaPurchaseAge?: number | null;
    readonly rothPayTaxFromTaxable?: boolean;
    readonly rothStartAge?: number | null;
    readonly rothEndAge?: number | null;
    readonly simulations?: number | null;
}
export type JointOptimizerInput = (JointOptimizerInputBase & {
    readonly monteCarloBase: MonteCarloInput;
    readonly baseline?: never;
}) | (JointOptimizerInputBase & {
    readonly baseline: MonteCarloInput;
    readonly monteCarloBase?: never;
});
export interface JointOptimizerDeltas {
    readonly successRateDeltaPct: number;
    readonly p10At85Delta: number;
    readonly p10EndDelta: number;
    readonly medianAt90Delta: number;
    readonly p50EndDelta: number;
    readonly lifetimeTaxSaved: number;
    readonly guaranteedMonthlyFloorAt70: number;
    readonly guaranteedFloorPctOfSpend: number;
    readonly fiAgeDeltaYears: number | null;
}
export interface JointOptimizerCandidate {
    readonly label: string;
    readonly score: number;
    readonly adoptedStrategies: AdoptedStrategies;
    readonly successRatePct: number;
    readonly p10At85: number;
    readonly p10AtEnd: number;
    readonly medianAt90: number;
    readonly medianAtEnd: number;
    readonly lifetimeTotalTax: number;
    readonly deltas: JointOptimizerDeltas;
}
export interface JointLeverAttribution {
    readonly lever: JointLeverId;
    readonly label: string;
    readonly included: boolean;
    readonly active: boolean;
    readonly recommendedSetting: string;
    readonly successRateDeltaPct: number;
    readonly lifetimeTaxSaved: number;
    readonly p10At85Delta: number;
    readonly medianAt90Delta: number;
    readonly guaranteedFloorMonthlyDelta: number;
    readonly primaryImpactSummary: string;
}
export interface JointComparisonPoint {
    readonly age: number;
    readonly baselineMedian: number;
    readonly baselineTough: number;
    readonly combinedMedian: number;
    readonly combinedTough: number;
}
export interface JointOptimizerResult {
    readonly goal: JointOptimizationGoal;
    readonly baseline: MonteCarloResult;
    readonly optimal: MonteCarloResult;
    readonly adoptedStrategies: AdoptedStrategies;
    readonly rankedCandidates: readonly JointOptimizerCandidate[];
    readonly leverBreakdown: readonly JointLeverAttribution[];
    readonly deltas: JointOptimizerDeltas;
    readonly comparisonSeries: readonly JointComparisonPoint[];
    readonly isCloseCall: boolean;
    readonly runnerUpGapPct: number;
    readonly earliestRetirementAgeBaseline?: number | null;
    readonly earliestRetirementAgeOptimal?: number | null;
}
