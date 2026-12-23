/** Shared actuarial, SPIA, and Social Security contract types for `@apadgett/decision-engine`. */
import type { TaxConfig } from "./types-planning.js";
export type Sex = "male" | "female" | "unisex";
export type MortalityBasis = "general_pop" | "annuitant";
export type SurvivorReductionRule = "either_death" | "primary_death_only";
export type ColaMode = "real_cpi" | "nominal" | "fixed_3pct";
export type AccountType = "traditional_ira" | "taxable" | "roth_ira";
export type StrategyId = "equities_100" | "self_insure_60_40" | "pre_ss_bridge" | "tips_ladder" | "optimal_partial_spia" | "full_spia";
export type FundingOrder = "optimal" | "trad_first" | "taxable_first";
export type BridgeFundingMode = "portfolio" | "treasury_ladder";
export interface AccountBalances {
    readonly traditional: number;
    readonly taxable: number;
    readonly roth: number;
}
/** Compact 5-year mortality anchor table (`snake_case` matching `spia-annuities.v1.schema.json`). */
export interface MortalityAnchors {
    readonly source_label: string;
    readonly terminal_age: number;
    readonly anchor_ages: readonly number[];
    readonly male_qx: readonly number[];
    readonly female_qx: readonly number[];
    readonly annuitant_male_qx: readonly number[];
    readonly annuitant_female_qx: readonly number[];
}
export interface AnnualQxRequest {
    readonly age: number;
    readonly sex?: Sex;
    readonly basis?: MortalityBasis;
    readonly healthMultiplier?: number;
    readonly anchors?: MortalityAnchors;
}
export interface SurvivalCurve {
    readonly purchaseAge: number;
    readonly sex: Sex;
    readonly basis: MortalityBasis;
    readonly healthMultiplier: number;
    readonly ages: readonly number[];
    readonly qx: readonly number[];
    readonly survival: readonly number[];
    readonly midYearSurvival: readonly number[];
    readonly deathProbs: readonly number[];
    readonly lifeExpectancy: number;
    readonly probSurvive85: number;
    readonly probSurvive90: number;
    readonly probSurvive95: number;
    readonly medianRemainingYears: number;
}
export interface JointSurvivalRequest {
    readonly primaryAge: number;
    readonly primarySex?: Sex;
    readonly primaryHealthMultiplier?: number;
    readonly partnerAge: number;
    readonly partnerSex?: Sex;
    readonly partnerHealthMultiplier?: number;
    readonly basis?: MortalityBasis;
    readonly anchors?: MortalityAnchors;
}
export interface JointSurvivalCurve {
    readonly primaryAge: number;
    readonly partnerAge: number;
    readonly primarySex: Sex;
    readonly partnerSex: Sex;
    readonly basis: MortalityBasis;
    readonly primaryHealthMultiplier: number;
    readonly partnerHealthMultiplier: number;
    readonly yearOffsets: readonly number[];
    readonly primaryAges: readonly number[];
    readonly partnerAges: readonly number[];
    readonly survivalPrimary: readonly number[];
    readonly survivalPartner: readonly number[];
    readonly sJointFirst: readonly number[];
    readonly sJointLast: readonly number[];
    readonly sOnlyPrimary: readonly number[];
    readonly sOnlyPartner: readonly number[];
    readonly midYearJointFirst: readonly number[];
    readonly midYearJointLast: readonly number[];
    readonly midYearOnlyPrimary: readonly number[];
    readonly midYearOnlyPartner: readonly number[];
    readonly lastSurvivorDeathProbs: readonly number[];
    readonly firstToDieLifeExpectancy: number;
    readonly lastSurvivorLifeExpectancy: number;
    readonly medianLastSurvivorYears: number;
    readonly probLastSurvivorPrimary85: number;
    readonly probLastSurvivorPrimary90: number;
    readonly probLastSurvivorPrimary95: number;
}
export interface JointAnnuityPvRequest extends JointSurvivalRequest {
    readonly survivorPct: number;
    readonly reductionRule?: SurvivorReductionRule;
    readonly realRate: number;
    readonly inflationRate: number;
    readonly colaMode?: ColaMode;
    readonly periodCertainYears?: number;
}
export interface SpiaParams {
    purchaseAge: number;
    sex: Sex;
    traditionalBalance: number;
    taxableBalance: number;
    rothBalance: number;
    targetAnnualSpending: number;
    ssAnnualReal: number;
    ssStartAge: number;
    realRate: number;
    inflationRate: number;
    insurerLoad: number;
    colaMode: ColaMode;
    periodCertainYears: number;
    healthMultiplier: number;
    riskAversion: number;
    bequestStrength: number;
    ltcShockProb: number;
    ltcShockCost: number;
    planningAge: number;
    marginalTaxRate: number;
    embeddedGainShare: number;
    taxConfig?: TaxConfig | null;
}
export interface SpiaPricing {
    readonly fairPayoutRateGeneralPop: number;
    readonly fairPayoutRateAnnuitant: number;
    readonly marketPayoutRate: number;
    readonly annualInitialIncomePer100k: number;
    readonly tipsLadderPayoutRate: number;
    readonly mortalityCreditRateBoost: number;
    readonly mortalityCreditAnnualDollars: number;
    readonly mwrActuariallyFair: number;
    readonly mwrAnnuitant: number;
    readonly mwrGeneralPop: number;
    readonly mwrBuyer: number;
    readonly loadWedge: number;
    readonly adverseSelectionWedge: number;
    readonly healthSelectionEdge: number;
    readonly breakevenRealAge: number;
    readonly breakevenPvAge: number;
    readonly probBeatBreakevenPv: number;
    readonly lifeExpectancyBuyer: number;
    readonly lifeExpectancyGeneralPop: number;
    readonly lifeExpectancyAnnuitant: number;
    readonly probSurvive85: number;
    readonly probSurvive90: number;
    readonly probSurvive95: number;
    readonly afterTaxMwrBuyer: number;
    readonly afterTaxMwrGeneralPop: number;
    readonly afterTaxBreakevenPvAge: number | null;
    readonly exclusionRatio: number;
    readonly basisRecoveryYears: number;
    readonly upfrontTaxRate: number;
    readonly taxableUpfrontRate: number;
    readonly ltcgRate: number;
    readonly taxSummaryNote: string;
}
export interface EarlyRetirementBridge {
    readonly purchaseAge: number;
    readonly ssStartAge: number;
    readonly bridgeYears: number;
    readonly bridgeAnnualReal: number;
    readonly tipsBridgeCost: number;
    readonly tipsBridgePayoutRate: number;
    readonly periodCertainSpiaCost: number;
    readonly periodCertainPayoutRate: number;
    readonly periodCertainCostDiff: number;
    readonly periodCertainMortalityCreditBps: number;
    readonly tempLifeGrossPayoutRate: number;
    readonly tempLifeNetPayoutRate: number;
    readonly tempLifeMortalityCreditBps: number;
    readonly tempLifeCumMortalityProb: number;
    readonly remainingInvestableWealth: number;
    readonly bridgeShareOfWealth: number;
}
export interface OptimalResult {
    readonly optimalAnnuityShare: number;
    readonly optimalReserveShare: number;
    readonly optimalDrawdownShare: number;
    readonly baseReserveShare: number;
    readonly annuityTraditionalDollars: number;
    readonly annuityTaxableDollars: number;
    readonly annuityRothDollars: number;
    readonly liquidTraditionalDollars: number;
    readonly liquidTaxableDollars: number;
    readonly liquidRothDollars: number;
    readonly effectiveAfterTaxMwr: number;
    readonly liquidEquityWeight: number;
    readonly liquidCeRealReturn: number;
    readonly upfrontTaxCostDollars: number;
    readonly initialAfterTaxSpiaIncome: number;
    readonly initialAfterTaxGuaranteedIncome: number;
    readonly aewOptimal: number;
    readonly aewFullSpia: number;
    readonly welfareGainDollars: number;
    readonly guaranteedFloorShareAt85: number;
}
export interface StrategySummary {
    readonly strategyId: StrategyId;
    readonly label: string;
    readonly annuityShare: number;
    readonly initialAnnualRealIncome: number;
    readonly incomeAt85Real: number;
    readonly incomeAt95Real: number;
    readonly expectedRealBequest: number;
    readonly liquidityAtAge80: number;
    readonly aew: number;
    readonly shortfallAge: number | null;
}
export interface SpiaEvaluation {
    readonly totalWealth: number;
    readonly pricing: SpiaPricing;
    readonly optimal: OptimalResult;
    readonly strategies: readonly StrategySummary[];
    readonly earlyBridge: EarlyRetirementBridge | null;
}
export interface CouplesSpiaPartnerInput {
    readonly age: number;
    readonly sex?: Sex;
    readonly healthMultiplier?: number;
    readonly ssAnnualReal?: number;
    readonly ssStartAge?: number;
    readonly survivorPct?: number;
    readonly reductionRule?: SurvivorReductionRule;
}
export interface CouplesSpiaNestedInput {
    readonly primary: SpiaParams;
    readonly partner?: CouplesSpiaPartnerInput | null;
    readonly survivorPct?: number;
    readonly reductionRule?: SurvivorReductionRule;
    readonly fundingOrder?: FundingOrder;
    readonly overrideAnnuityShare?: number | null;
    readonly taxConfig?: TaxConfig | null;
}
export interface CouplesSpiaFlatInput extends SpiaParams {
    readonly partner?: CouplesSpiaPartnerInput | null;
    readonly survivorPct?: number;
    readonly reductionRule?: SurvivorReductionRule;
    readonly fundingOrder?: FundingOrder;
    readonly overrideAnnuityShare?: number | null;
}
export type CouplesSpiaInput = CouplesSpiaNestedInput | CouplesSpiaFlatInput;
export interface SpiaIncomeFloorPoint {
    readonly age: number;
    readonly socialSecurity: number;
    readonly annuity: number;
    readonly portfolioDrawdown: number;
    readonly totalIncome: number;
    readonly survivalProb: number;
}
export interface SelectedAllocationSummary {
    readonly annuityShare: number;
    readonly annuityDollars: number;
    readonly annuityTraditionalDollars: number;
    readonly annuityTaxableDollars: number;
    readonly annuityRothDollars: number;
    readonly upfrontTaxCostDollars: number;
    readonly initialAfterTaxSpiaIncome: number;
    readonly aew: number;
    readonly liquidShareKept: number;
}
export interface CouplesSpiaResult {
    readonly isJoint: boolean;
    readonly survivorPct: number;
    readonly totalWealth: number;
    readonly pricing: SpiaPricing;
    readonly optimal: OptimalResult;
    readonly selected: SelectedAllocationSummary;
    readonly incomeFloorSeries: readonly SpiaIncomeFloorPoint[];
    readonly earlyBridge: EarlyRetirementBridge | null;
}
/** Alias preserving backward compatibility with earlier spec naming. */
export type CouplesSpiaEvaluation = CouplesSpiaResult;
export interface PartnerSsInput {
    readonly currentAge: number;
    readonly claimAge: number;
    readonly piaMonthly: number;
    readonly sex?: Sex;
    readonly healthMultiplier?: number;
}
export interface SocialSecurityLabInput {
    readonly currentAge?: number;
    readonly primaryAge?: number;
    readonly targetRetirementAge?: number;
    readonly primaryClaimAge: number;
    readonly primaryPiaMonthly: number;
    readonly primarySex?: Sex;
    readonly primaryHealthMultiplier?: number;
    readonly partner?: PartnerSsInput | null;
    readonly realRate?: number;
    readonly portfolioRealReturn?: number;
    readonly bridgeFundingMode?: BridgeFundingMode;
    readonly marginalTaxRate?: number;
    readonly stateTaxRate?: number;
    readonly stateTaxesSocialSecurity?: boolean;
    readonly filingStatus?: "single" | "mfj" | "SINGLE" | "MFJ";
    readonly otherTaxableIncome?: number;
    readonly benefitCutRate?: number;
    readonly benefitCutPct?: number;
    readonly benefitCutStartAge?: number | null;
    readonly taxConfig?: TaxConfig | null;
}
export interface SsCumulativePoint {
    readonly age: number;
    readonly claim62: number;
    readonly claim67: number;
    readonly selected: number;
}
export interface SsAgeGridCell {
    readonly primaryClaimAge: number;
    readonly partnerClaimAge: number | null;
    readonly combinedMonthlyBenefit: number;
    readonly survivorMonthlyBenefit: number;
    readonly expectedPv: number;
    readonly pvGainVs62: number;
    readonly isOptimal: boolean;
}
export interface SocialSecurityLabResult {
    readonly isCouple: boolean;
    readonly selectedPrimaryAge: number;
    readonly selectedPartnerAge: number | null;
    readonly primaryBenefitFactor: number;
    readonly partnerBenefitFactor: number | null;
    readonly primaryMonthlyBenefit: number;
    readonly partnerMonthlyBenefit: number;
    readonly spousalTopUpMonthly: number;
    readonly optimalPrimaryAge: number;
    readonly optimalPartnerAge: number | null;
    readonly optimalExpectedPv: number;
    readonly optimalPvGainVs62: number;
    readonly selectedExpectedPv: number;
    readonly baseline62ExpectedPv: number;
    readonly baseline67ExpectedPv: number;
    readonly pvGainVs62: number;
    readonly pvGainVs67: number;
    readonly breakevenAgeVs62: number | null;
    readonly probSurviveBreakeven: number | null;
    readonly survivorMonthlyBenefit: number;
    readonly survivorMonthlyGainVs62: number;
    readonly bridgeCostNeeded: number;
    readonly bridgeCostTreasuryLadder: number;
    readonly bridgeCostPortfolio: number;
    readonly bridgeYears: number;
    readonly effectiveSsTaxRate: number;
    readonly cumulativeSeries: readonly SsCumulativePoint[];
    readonly ageGrid: readonly SsAgeGridCell[];
}
export interface SocialSecurityBridgeRequest {
    readonly piaAnnualReal?: number;
    readonly realRate?: number;
    readonly inflationRate?: number;
    readonly insurerLoad?: number;
    readonly anchors?: MortalityAnchors;
}
/** Study 03 claiming table row (`snake_case` matching `spia-annuities.v1.schema.json`). */
export interface SocialSecurityClaimOptionResult {
    readonly claim_age: number;
    readonly benefit_factor: number;
    readonly annual_real_benefit: number;
    readonly pv_at_62_general_pop: number;
    readonly pv_at_62_healthy: number;
    readonly pv_at_62_female: number;
    readonly cumulative_real_at_85: number;
    readonly cumulative_real_at_90: number;
}
/** Study 03 Social Security 67->70 delay bridge comparison (`snake_case`). */
export interface SocialSecurityBridgeResult {
    readonly pia_annual_real: number;
    readonly real_rate: number;
    readonly insurer_load: number;
    readonly claiming_options: readonly SocialSecurityClaimOptionResult[];
    readonly bridge_tips_cost_at_67: number;
    readonly extra_annual_real_benefit: number;
    readonly implied_real_payout_rate_on_bridge_67: number;
    readonly implied_immediate_real_payout_rate_at_70: number;
    readonly private_real_spia_payout_rate_at_70: number;
    readonly private_nominal_spia_payout_rate_at_70: number;
    readonly mwr_delay_general_pop: number;
    readonly mwr_delay_healthy: number;
    readonly mwr_delay_female: number;
    readonly mwr_private_real_spia_general_pop: number;
    readonly mwr_private_real_spia_healthy: number;
    readonly breakeven_age_real: number;
    readonly breakeven_age_pv: number;
}
