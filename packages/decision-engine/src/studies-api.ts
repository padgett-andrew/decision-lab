/**
 * Strongly-typed Study 01 (NFL), Study 02 (Screening), and Study 03 (SPIA & Mortality)
 * wrappers bound to a `WasmRuntime<StudiesWasmBindings>`.
 */

import {
  decodeArray,
  decodeFiniteNumber,
  decodeFloat64Array,
  decodeNullableRecord,
  decodeRecord,
  type StudiesWasmBindings,
  type WasmRuntime,
} from "./boundary.js";
import type {
  EarlyRetirementBridge,
  MortalityAnchors,
  MortalityBasis,
  NflAirDensityRequest,
  NflDomeEquivRequest,
  NflEvalRequest,
  NflEwpaCurvePoint,
  NflEwpaCurveRequest,
  NflFourthDownEval,
  NflKickPosterior,
  NflKickPosteriorRequest,
  NflTimeoutValueRequest,
  NflWinProbRequest,
  PrevalenceCurvePoint,
  PrevalenceCurveRequest,
  ScreeningEvaluation,
  ScreeningParams,
  Sex,
  SpiaEvaluation,
  SpiaParams,
  SpiaPricing,
  SurvivalCurve,
} from "./generated/types-studies.js";

// Study 03 (SPIA & Mortality) domain bounds
export const RISK_NEUTRAL_EPS = 1e-6;
export const MIN_TABLE_AGE = 40;
export const MAX_PURCHASE_AGE = 80;
export const MIN_HEALTH_MULT = 0.25;
export const MAX_HEALTH_MULT = 3.5;
export const MIN_MARGINAL_TAX_RATE = 0.1;
export const MAX_MARGINAL_TAX_RATE = 0.37;
export const MIN_EMBEDDED_GAIN_SHARE = 0.0;
export const MAX_EMBEDDED_GAIN_SHARE = 0.8;

// Study 01 (NFL 4th-Down) physics constants
export const NFL_DOME_REFERENCE_ELEVATION_FT = 10;
export const NFL_STANDARD_DOME_AIR_DENSITY = 1.199;
export const NFL_ISOTROPIC_WIND_FACTOR = 2 / Math.PI;

// Study 02 (Screening) domain bounds
export const MIN_SCREENING_PREVALENCE = 0.0005;
export const MAX_SCREENING_PREVALENCE = 0.5;

export function totalWealth(
  params: Pick<SpiaParams, "traditionalBalance" | "taxableBalance" | "rothBalance">
): number {
  return params.traditionalBalance + params.taxableBalance + params.rothBalance;
}

const SURVIVAL_CURVE_KEYS = [
  "purchaseAge",
  "sex",
  "basis",
  "ages",
  "survival",
  "lifeExpectancy",
] as const satisfies readonly (keyof SurvivalCurve)[];

const SPIA_EVAL_KEYS = [
  "totalWealth",
  "pricing",
  "optimal",
  "strategies",
  "earlyBridge",
] as const satisfies readonly (keyof SpiaEvaluation)[];

const SPIA_PRICING_KEYS = [
  "marketPayoutRate",
  "mwrBuyer",
  "afterTaxMwrBuyer",
  "exclusionRatio",
] as const satisfies readonly (keyof SpiaPricing)[];

const EARLY_BRIDGE_KEYS = [
  "purchaseAge",
  "ssStartAge",
  "bridgeYears",
  "tipsBridgeCost",
] as const satisfies readonly (keyof EarlyRetirementBridge)[];

const NFL_POSTERIOR_KEYS = [
  "mean",
  "p05",
  "p95",
  "etaMean",
  "rho",
] as const satisfies readonly (keyof NflKickPosterior)[];

const NFL_EVAL_KEYS = [
  "yardline100",
  "post",
  "domeEquiv",
  "ewpaMean",
  "recommended",
] as const satisfies readonly (keyof NflFourthDownEval)[];

const NFL_CURVE_KEYS = [
  "distance",
  "ewpaMean",
  "ewpaP05",
  "ewpaP95",
] as const satisfies readonly (keyof NflEwpaCurvePoint)[];

const SCREENING_EVAL_KEYS = [
  "single",
  "twoStage",
  "active",
  "lossesPerCase",
  "lossesPer1000",
  "optimalRegime",
  "regimeIntervals",
] as const satisfies readonly (keyof ScreeningEvaluation)[];

const SCREENING_CURVE_KEYS = [
  "prevalence",
  "ppvSingle",
  "ppvTwoStage",
  "optimalRegime",
] as const satisfies readonly (keyof PrevalenceCurvePoint)[];

export function createStudiesApi<TBindings extends StudiesWasmBindings>(
  runtime: WasmRuntime<TBindings>
) {
  function survivalCurve(
    purchaseAge: number,
    sex: Sex = "unisex",
    basis: MortalityBasis = "general_pop",
    healthMultiplier = 1.0,
    anchors?: MortalityAnchors
  ): SurvivalCurve {
    const raw = runtime.requireBindings().computeSurvivalCurve({
      purchaseAge,
      sex,
      basis,
      healthMultiplier,
      anchors: anchors ?? null,
    });
    return decodeRecord<SurvivalCurve>(raw, "computeSurvivalCurve", SURVIVAL_CURVE_KEYS);
  }

  function evaluateSpia(
    params: SpiaParams,
    anchors?: MortalityAnchors,
    includeStrategies = false
  ): SpiaEvaluation {
    const raw = runtime.requireBindings().evaluateSpia({
      params,
      anchors: anchors ?? null,
      includeStrategies,
    });
    return decodeRecord<SpiaEvaluation>(raw, "evaluateSpia", SPIA_EVAL_KEYS);
  }

  function evaluateQuickAnnuityDollars(params: SpiaParams, anchors?: MortalityAnchors): number {
    return decodeFiniteNumber(
      runtime.requireBindings().evaluateQuickAnnuityDollars({
        params,
        anchors: anchors ?? null,
      }),
      "evaluateQuickAnnuityDollars"
    );
  }

  function evaluateQuickAnnuityDollarsBatch(
    paramsList: readonly SpiaParams[],
    anchors?: MortalityAnchors
  ): Float64Array {
    return decodeFloat64Array(
      runtime.requireBindings().evaluateQuickAnnuityDollarsBatch({
        paramsList,
        anchors: anchors ?? null,
      }),
      "evaluateQuickAnnuityDollarsBatch"
    );
  }

  function priceSpia(params: SpiaParams, anchors?: MortalityAnchors): SpiaPricing {
    const raw = runtime.requireBindings().priceSpia({
      params,
      anchors: anchors ?? null,
    });
    return decodeRecord<SpiaPricing>(raw, "priceSpia", SPIA_PRICING_KEYS);
  }

  function evaluateEarlyRetirementBridge(
    params: SpiaParams,
    anchors?: MortalityAnchors
  ): EarlyRetirementBridge | null {
    const raw = runtime.requireBindings().evaluateEarlyRetirementBridge({
      params,
      anchors: anchors ?? null,
    });
    return decodeNullableRecord<EarlyRetirementBridge>(
      raw,
      "evaluateEarlyRetirementBridge",
      EARLY_BRIDGE_KEYS
    );
  }

  function computeNflAirDensity(input: NflAirDensityRequest): number {
    return decodeFiniteNumber(
      runtime.requireBindings().computeNflAirDensity(input),
      "computeNflAirDensity"
    );
  }

  function predictNflKickPosterior(input: NflKickPosteriorRequest): NflKickPosterior {
    const raw = runtime.requireBindings().predictNflKickPosterior(input);
    return decodeRecord<NflKickPosterior>(raw, "predictNflKickPosterior", NFL_POSTERIOR_KEYS);
  }

  function nflDomeEquivalentDistance(input: NflDomeEquivRequest): number {
    return decodeFiniteNumber(
      runtime.requireBindings().nflDomeEquivalentDistance(input),
      "nflDomeEquivalentDistance"
    );
  }

  function predictNflWinProb(input: NflWinProbRequest): number {
    return decodeFiniteNumber(
      runtime.requireBindings().predictNflWinProb(input),
      "predictNflWinProb"
    );
  }

  function nflCloseFinishProb(input: NflTimeoutValueRequest): number {
    return decodeFiniteNumber(
      runtime.requireBindings().nflCloseFinishProb(input),
      "nflCloseFinishProb"
    );
  }

  function nflTimeoutOptionValue(input: NflTimeoutValueRequest): number {
    return decodeFiniteNumber(
      runtime.requireBindings().nflTimeoutOptionValue(input),
      "nflTimeoutOptionValue"
    );
  }

  function nflMissedFgOppYardline100(yardline100: number, kickDistance: number): number {
    return decodeFiniteNumber(
      runtime.requireBindings().nflMissedFgOppYardline100(yardline100, kickDistance),
      "nflMissedFgOppYardline100"
    );
  }

  function evaluateNflFourthDown(input: NflEvalRequest): NflFourthDownEval {
    const raw = runtime.requireBindings().evaluateNflFourthDown(input);
    return decodeRecord<NflFourthDownEval>(raw, "evaluateNflFourthDown", NFL_EVAL_KEYS);
  }

  function evaluateNflEwpaCurve(input: NflEwpaCurveRequest): readonly NflEwpaCurvePoint[] {
    const raw = runtime.requireBindings().evaluateNflEwpaCurve(input);
    return decodeArray<NflEwpaCurvePoint>(raw, "evaluateNflEwpaCurve", NFL_CURVE_KEYS);
  }

  function bivariateNormalJointProb(p1: number, p2: number, rho: number): number {
    return decodeFiniteNumber(
      runtime.requireBindings().bivariateNormalJointProb(p1, p2, rho),
      "bivariateNormalJointProb"
    );
  }

  function evaluateScreening(params: ScreeningParams): ScreeningEvaluation {
    const raw = runtime.requireBindings().evaluateScreening(params);
    return decodeRecord<ScreeningEvaluation>(raw, "evaluateScreening", SCREENING_EVAL_KEYS);
  }

  function buildScreeningPrevalenceCurve(
    input: PrevalenceCurveRequest
  ): readonly PrevalenceCurvePoint[] {
    const raw = runtime.requireBindings().buildScreeningPrevalenceCurve(input);
    return decodeArray<PrevalenceCurvePoint>(
      raw,
      "buildScreeningPrevalenceCurve",
      SCREENING_CURVE_KEYS
    );
  }

  return {
    survivalCurve,
    evaluateSpia,
    evaluateQuickAnnuityDollars,
    evaluateQuickAnnuityDollarsBatch,
    priceSpia,
    evaluateEarlyRetirementBridge,
    computeNflAirDensity,
    predictNflKickPosterior,
    nflDomeEquivalentDistance,
    predictNflWinProb,
    nflCloseFinishProb,
    nflTimeoutOptionValue,
    nflMissedFgOppYardline100,
    evaluateNflFourthDown,
    evaluateNflEwpaCurve,
    bivariateNormalJointProb,
    evaluateScreening,
    buildScreeningPrevalenceCurve,
  };
}
