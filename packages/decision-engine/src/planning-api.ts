/**
 * Strongly-typed Retirement Planning, 50-State 2026 Tax, Social Security, Roth Ladder,
 * 1928-2025 Historical Returns, Monte Carlo, and Joint Multi-Lever Optimizer wrappers.
 */

import {
  decodeArray,
  decodeFiniteNumber,
  decodeFloat64Array,
  decodeRecord,
  type PlanningWasmBindings,
  type WasmRuntime,
} from "./boundary.js";
import type {
  BucketProjectionInput,
  BucketProjectionResult,
  CouplesSpiaInput,
  CouplesSpiaResult,
  GuardrailYearInput,
  GuardrailYearResult,
  GuytonKlingerConfig,
  HistoricalAnnualReturn,
  HistoricalBlendRequest,
  HistoricalDataSpan,
  HistoricalPortfolioWeights,
  HistoricalStatsSummary,
  JointOptimizerInput,
  JointOptimizerResult,
  MonteCarloInput,
  MonteCarloResult,
  RetirementAgeSolverInput,
  RetirementAgeSolverResult,
  RothConversionLabInput,
  RothConversionLabResult,
  SocialSecurityLabInput,
  SocialSecurityLabResult,
  StateTaxSummary,
} from "./generated/types-planning.js";
import type { MortalityAnchors } from "./generated/types-studies.js";

export const HISTORICAL_RETURNS_SPAN: HistoricalDataSpan = {
  startYear: 1928,
  endYear: 2025,
  years: 98,
  blockSizeYears: 3,
};

export const DEFAULT_GUYTON_KLINGER_CONFIG: GuytonKlingerConfig = {
  upperGuardrailPct: 0.2,
  lowerGuardrailPct: 0.2,
  cutAdjustmentPct: 0.1,
  raiseAdjustmentPct: 0.1,
  capitalPreservationMinRemainingYears: 15,
  defaultInflationRate: 0.025,
  maxSpendMultiplier: 1.5,
};

const COUPLES_SPIA_KEYS = [
  "isJoint",
  "totalWealth",
  "pricing",
  "optimal",
  "selected",
  "incomeFloorSeries",
] as const satisfies readonly (keyof CouplesSpiaResult)[];

const SS_LAB_KEYS = [
  "isCouple",
  "optimalPrimaryAge",
  "selectedExpectedPv",
  "cumulativeSeries",
  "ageGrid",
] as const satisfies readonly (keyof SocialSecurityLabResult)[];

const STATE_TAX_KEYS = [
  "code",
  "name",
  "regime",
  "topMarginalRate",
] as const satisfies readonly (keyof StateTaxSummary)[];

const ROTH_LAB_KEYS = [
  "rmdStartAge",
  "totalConverted",
  "lifetimeTaxSaved",
  "schedule",
  "bracketSweep",
] as const satisfies readonly (keyof RothConversionLabResult)[];

const MC_RESULT_KEYS = [
  "fiNumber",
  "successRatePct",
  "medianAtRetirement",
  "medianAtEnd",
  "series",
] as const satisfies readonly (keyof MonteCarloResult)[];

const RETIRE_AGE_KEYS = [
  "curve",
  "earliestAge85Pct",
  "earliestAge90Pct",
  "levers",
] as const satisfies readonly (keyof RetirementAgeSolverResult)[];

const BUCKET_PROJ_KEYS = [
  "targetAge",
  "p25",
  "p50",
  "p75",
] as const satisfies readonly (keyof BucketProjectionResult)[];

const HIST_ROW_KEYS = [
  "year",
  "usEquity",
  "intlEquity",
  "bond",
  "cash",
  "cpi",
] as const satisfies readonly (keyof HistoricalAnnualReturn)[];

const HIST_WEIGHTS_KEYS = [
  "equityWeight",
  "bondWeight",
  "cashWeight",
] as const satisfies readonly (keyof HistoricalPortfolioWeights)[];

const HIST_STATS_KEYS = [
  "arithmeticMeanPct",
  "geometricMeanPct",
  "volatilityPct",
] as const satisfies readonly (keyof HistoricalStatsSummary)[];

const GK_YEAR_KEYS = [
  "adjustedRealSpend",
  "netPortfolioWithdrawal",
  "action",
] as const satisfies readonly (keyof GuardrailYearResult)[];

const JOINT_OPT_KEYS = [
  "goal",
  "baseline",
  "optimal",
  "adoptedStrategies",
  "rankedCandidates",
  "leverBreakdown",
  "deltas",
] as const satisfies readonly (keyof JointOptimizerResult)[];

export function createPlanningApi<TBindings extends PlanningWasmBindings>(
  runtime: WasmRuntime<TBindings>
) {
  function evaluateSpiaCouples(
    input: CouplesSpiaInput,
    anchors?: MortalityAnchors
  ): CouplesSpiaResult {
    const raw = runtime.requireBindings().evaluateSpiaCouples({
      ...input,
      anchors: anchors ?? null,
    });
    return decodeRecord<CouplesSpiaResult>(raw, "evaluateSpiaCouples", COUPLES_SPIA_KEYS);
  }

  function evaluateSocialSecurityLab(
    input: SocialSecurityLabInput,
    anchors?: MortalityAnchors
  ): SocialSecurityLabResult {
    const raw = runtime.requireBindings().evaluateSocialSecurityLab({
      ...input,
      anchors: anchors ?? null,
    });
    return decodeRecord<SocialSecurityLabResult>(raw, "evaluateSocialSecurityLab", SS_LAB_KEYS);
  }

  function ssBenefitFactor(claimAge: number): number {
    return decodeFiniteNumber(
      runtime.requireBindings().ssBenefitFactor(claimAge),
      "ssBenefitFactor"
    );
  }

  function listStateTaxSchedules(): readonly StateTaxSummary[] {
    const raw = runtime.requireBindings().listStateTaxSchedules();
    return decodeArray<StateTaxSummary>(raw, "listStateTaxSchedules", STATE_TAX_KEYS);
  }

  function evaluateRothConversionLab(input: RothConversionLabInput): RothConversionLabResult {
    const raw = runtime.requireBindings().evaluateRothConversionLab(input);
    return decodeRecord<RothConversionLabResult>(raw, "evaluateRothConversionLab", ROTH_LAB_KEYS);
  }

  function runMonteCarloRetirement(input: MonteCarloInput): MonteCarloResult {
    const raw = runtime.requireBindings().runMonteCarloRetirement(input);
    return decodeRecord<MonteCarloResult>(raw, "runMonteCarloRetirement", MC_RESULT_KEYS);
  }

  function solveRetirementAge(input: RetirementAgeSolverInput): RetirementAgeSolverResult {
    const raw = runtime.requireBindings().solveRetirementAge(input);
    return decodeRecord<RetirementAgeSolverResult>(raw, "solveRetirementAge", RETIRE_AGE_KEYS);
  }

  function projectPreRetirementBuckets(input: BucketProjectionInput): BucketProjectionResult {
    const raw = runtime.requireBindings().projectPreRetirementBuckets(input);
    return decodeRecord<BucketProjectionResult>(
      raw,
      "projectPreRetirementBuckets",
      BUCKET_PROJ_KEYS
    );
  }

  function getHistoricalAnnualReturns(): readonly HistoricalAnnualReturn[] {
    const raw = runtime.requireBindings().getHistoricalAnnualReturns();
    return decodeArray<HistoricalAnnualReturn>(raw, "getHistoricalAnnualReturns", HIST_ROW_KEYS);
  }

  function blendHistoricalYearReturn(input: HistoricalBlendRequest): number {
    return decodeFiniteNumber(
      runtime.requireBindings().blendHistoricalYearReturn(input),
      "blendHistoricalYearReturn"
    );
  }

  function inferHistoricalWeightsFromReturn(
    expectedRealReturnPct: number
  ): HistoricalPortfolioWeights {
    const raw = runtime.requireBindings().inferHistoricalWeightsFromReturn(expectedRealReturnPct);
    return decodeRecord<HistoricalPortfolioWeights>(
      raw,
      "inferHistoricalWeightsFromReturn",
      HIST_WEIGHTS_KEYS
    );
  }

  function computePortfolioHistoricalReturns(weights: HistoricalPortfolioWeights): Float64Array {
    return decodeFloat64Array(
      runtime.requireBindings().computePortfolioHistoricalReturns(weights),
      "computePortfolioHistoricalReturns"
    );
  }

  function computeHistoricalStats(returns: readonly number[] | Float64Array): HistoricalStatsSummary {
    const vec = returns instanceof Float64Array ? returns : Float64Array.from(returns);
    const raw = runtime.requireBindings().computeHistoricalStats(vec);
    return decodeRecord<HistoricalStatsSummary>(raw, "computeHistoricalStats", HIST_STATS_KEYS);
  }

  function evaluateGuytonKlingerYear(input: GuardrailYearInput): GuardrailYearResult {
    const raw = runtime.requireBindings().evaluateGuytonKlingerYear(input);
    return decodeRecord<GuardrailYearResult>(raw, "evaluateGuytonKlingerYear", GK_YEAR_KEYS);
  }

  function optimizeJointStrategy(input: JointOptimizerInput): JointOptimizerResult {
    const raw = runtime.requireBindings().optimizeJointStrategy(input);
    return decodeRecord<JointOptimizerResult>(raw, "optimizeJointStrategy", JOINT_OPT_KEYS);
  }

  return {
    evaluateSpiaCouples,
    evaluateSocialSecurityLab,
    ssBenefitFactor,
    listStateTaxSchedules,
    evaluateRothConversionLab,
    runMonteCarloRetirement,
    solveRetirementAge,
    projectPreRetirementBuckets,
    getHistoricalAnnualReturns,
    blendHistoricalYearReturn,
    inferHistoricalWeightsFromReturn,
    computePortfolioHistoricalReturns,
    computeHistoricalStats,
    evaluateGuytonKlingerYear,
    optimizeJointStrategy,
  };
}
