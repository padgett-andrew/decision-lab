/**
 * Strongly-typed Study 01 (NFL), Study 02 (Screening), and Study 03 (SPIA & Mortality)
 * wrappers bound to a `WasmRuntime<StudiesWasmBindings>`.
 */
import { type StudiesWasmBindings, type WasmRuntime } from "./boundary.js";
import type { EarlyRetirementBridge, MortalityAnchors, MortalityBasis, NflAirDensityRequest, NflDomeEquivRequest, NflEvalRequest, NflEwpaCurvePoint, NflEwpaCurveRequest, NflFourthDownEval, NflKickPosterior, NflKickPosteriorRequest, NflTimeoutValueRequest, NflWinProbRequest, PrevalenceCurvePoint, PrevalenceCurveRequest, ScreeningEvaluation, ScreeningParams, Sex, SpiaEvaluation, SpiaParams, SpiaPricing, SurvivalCurve } from "./generated/types-studies.js";
export declare const RISK_NEUTRAL_EPS = 0.000001;
export declare const MIN_TABLE_AGE = 40;
export declare const MAX_PURCHASE_AGE = 80;
export declare const MIN_HEALTH_MULT = 0.25;
export declare const MAX_HEALTH_MULT = 3.5;
export declare const MIN_MARGINAL_TAX_RATE = 0.1;
export declare const MAX_MARGINAL_TAX_RATE = 0.37;
export declare const MIN_EMBEDDED_GAIN_SHARE = 0;
export declare const MAX_EMBEDDED_GAIN_SHARE = 0.8;
export declare const NFL_DOME_REFERENCE_ELEVATION_FT = 10;
export declare const NFL_STANDARD_DOME_AIR_DENSITY = 1.199;
export declare const NFL_ISOTROPIC_WIND_FACTOR: number;
export declare const MIN_SCREENING_PREVALENCE = 0.0005;
export declare const MAX_SCREENING_PREVALENCE = 0.5;
export declare function totalWealth(params: Pick<SpiaParams, "traditionalBalance" | "taxableBalance" | "rothBalance">): number;
export declare function createStudiesApi<TBindings extends StudiesWasmBindings>(runtime: WasmRuntime<TBindings>): {
    survivalCurve: (purchaseAge: number, sex?: Sex, basis?: MortalityBasis, healthMultiplier?: number, anchors?: MortalityAnchors) => SurvivalCurve;
    evaluateSpia: (params: SpiaParams, anchors?: MortalityAnchors, includeStrategies?: boolean) => SpiaEvaluation;
    evaluateQuickAnnuityDollars: (params: SpiaParams, anchors?: MortalityAnchors) => number;
    evaluateQuickAnnuityDollarsBatch: (paramsList: readonly SpiaParams[], anchors?: MortalityAnchors) => Float64Array;
    priceSpia: (params: SpiaParams, anchors?: MortalityAnchors) => SpiaPricing;
    evaluateEarlyRetirementBridge: (params: SpiaParams, anchors?: MortalityAnchors) => EarlyRetirementBridge | null;
    computeNflAirDensity: (input: NflAirDensityRequest) => number;
    predictNflKickPosterior: (input: NflKickPosteriorRequest) => NflKickPosterior;
    nflDomeEquivalentDistance: (input: NflDomeEquivRequest) => number;
    predictNflWinProb: (input: NflWinProbRequest) => number;
    nflCloseFinishProb: (input: NflTimeoutValueRequest) => number;
    nflTimeoutOptionValue: (input: NflTimeoutValueRequest) => number;
    nflMissedFgOppYardline100: (yardline100: number, kickDistance: number) => number;
    evaluateNflFourthDown: (input: NflEvalRequest) => NflFourthDownEval;
    evaluateNflEwpaCurve: (input: NflEwpaCurveRequest) => readonly NflEwpaCurvePoint[];
    bivariateNormalJointProb: (p1: number, p2: number, rho: number) => number;
    evaluateScreening: (params: ScreeningParams) => ScreeningEvaluation;
    buildScreeningPrevalenceCurve: (input: PrevalenceCurveRequest) => readonly PrevalenceCurvePoint[];
};
