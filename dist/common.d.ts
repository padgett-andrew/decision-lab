/** Shared runtime-agnostic wrappers, constants, and typed WASM bindings for `@apadgett/decision-engine`. */
import type { AnnualQxRequest, AnnualTaxBreakdown, AnnualTaxInput, BucketProjectionInput, BucketProjectionResult, CouplesSpiaInput, CouplesSpiaResult, EarlyRetirementBridge, GuardrailYearInput, GuardrailYearResult, GuytonKlingerConfig, HistoricalPortfolioWeights, HistoricalStatsSummary, JointAnnuityPvRequest, JointOptimizerInput, JointOptimizerResult, JointSurvivalCurve, JointSurvivalRequest, MonteCarloInput, MonteCarloResult, MortalityAnchors, MortalityBasis, RetirementAgeSolverInput, RetirementAgeSolverResult, RothConversionLabInput, RothConversionLabResult, Sex, SocialSecurityBridgeRequest, SocialSecurityBridgeResult, SocialSecurityLabInput, SocialSecurityLabResult, SpiaEvaluation, SpiaParams, SpiaPricing, StateTaxSummary, SurvivalCurve, TaxConfig } from "./types.js";
export declare const RISK_NEUTRAL_EPS = 0.05;
export declare const MIN_TABLE_AGE = 40;
export declare const MAX_PURCHASE_AGE = 80;
export declare const MIN_HEALTH_MULT = 0.25;
export declare const MAX_HEALTH_MULT = 3.5;
export declare const MIN_MARGINAL_TAX_RATE = 0.1;
export declare const MAX_MARGINAL_TAX_RATE = 0.37;
export declare const MIN_EMBEDDED_GAIN_SHARE = 0;
export declare const MAX_EMBEDDED_GAIN_SHARE = 0.8;
export declare const HISTORICAL_RETURNS_SPAN: {
    readonly startYear: 1928;
    readonly endYear: 2025;
    readonly years: 98;
    readonly defaultBlockSizeYears: 3;
};
export declare const DEFAULT_GUYTON_KLINGER_CONFIG: Readonly<GuytonKlingerConfig>;
/** Default SSA 2023 Period Life Table (2026 TR) & SOA 2012 IAM Basic 5-year anchor table. */
export declare const DEFAULT_MORTALITY_ANCHORS: MortalityAnchors;
/** Sum non-negative Traditional, Taxable, and Roth balances. */
export declare function totalWealth(params: Pick<SpiaParams, "traditionalBalance" | "taxableBalance" | "rothBalance">): number;
export interface EngineRuntimeHooks {
    readonly runtime: "workerd" | "node" | "browser";
    readonly isReady: () => boolean;
    readonly ensureSync: () => void;
    readonly init: () => Promise<void>;
}
export interface DecisionEngineApi {
    readonly initDecisionEngine: () => Promise<void>;
    readonly isDecisionEngineReady: () => boolean;
    readonly engineVersion: () => string;
    readonly getDefaultMortalityAnchors: () => MortalityAnchors;
    readonly computeAnnualQx: (request: AnnualQxRequest) => number;
    readonly survivalCurve: (purchaseAge: number, sex: Sex, basis?: MortalityBasis, healthMultiplier?: number, anchors?: MortalityAnchors) => SurvivalCurve;
    readonly computeJointSurvivalCurve: (request: JointSurvivalRequest) => JointSurvivalCurve;
    readonly computeJointAnnuityPvFactor: (request: JointAnnuityPvRequest) => number;
    readonly evaluateSpia: (params: SpiaParams, anchors?: MortalityAnchors, includeStrategies?: boolean) => SpiaEvaluation;
    readonly evaluateQuickAnnuityDollars: (params: SpiaParams, anchors?: MortalityAnchors) => number;
    readonly evaluateQuickAnnuityDollarsBatch: (paramsList: readonly SpiaParams[], anchors?: MortalityAnchors) => Float64Array;
    readonly priceSpia: (params: SpiaParams, anchors?: MortalityAnchors) => SpiaPricing;
    readonly evaluateEarlyRetirementBridge: (params: SpiaParams, anchors?: MortalityAnchors) => EarlyRetirementBridge | null;
    readonly evaluateSpiaCouples: (input: CouplesSpiaInput, anchors?: MortalityAnchors) => CouplesSpiaResult;
    readonly evaluateSocialSecurityLab: (input: SocialSecurityLabInput, anchors?: MortalityAnchors) => SocialSecurityLabResult;
    readonly evaluateSocialSecurityBridge: (request?: SocialSecurityBridgeRequest) => SocialSecurityBridgeResult;
    readonly ssBenefitFactor: (claimAge: number) => number;
    readonly inferPiaFromBenefit: (monthlyEst: number, claimAge: number) => number;
    readonly computeAnnualTax: (input: AnnualTaxInput, config?: TaxConfig) => AnnualTaxBreakdown;
    readonly listStateTaxSchedules: () => readonly StateTaxSummary[];
    readonly evaluateRothConversionLab: (input: RothConversionLabInput) => RothConversionLabResult;
    readonly runMonteCarloRetirement: (input: MonteCarloInput) => MonteCarloResult;
    readonly solveRetirementAge: (input: RetirementAgeSolverInput) => RetirementAgeSolverResult;
    readonly projectPreRetirementBuckets: (input: BucketProjectionInput) => BucketProjectionResult;
    readonly computePortfolioHistoricalReturns: (weights: HistoricalPortfolioWeights) => Float64Array;
    readonly computeHistoricalStats: (returns: ArrayLike<number>) => HistoricalStatsSummary;
    readonly evaluateGuytonKlingerYear: (input: GuardrailYearInput) => GuardrailYearResult;
    readonly optimizeJointStrategy: (input: JointOptimizerInput) => JointOptimizerResult;
}
/** Bind all 27 typed engine functions to a specific runtime's WASM initialization hooks. */
export declare function createEngineApi(hooks: EngineRuntimeHooks): DecisionEngineApi;
