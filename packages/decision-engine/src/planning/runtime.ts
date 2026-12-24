/** Shared runtime singleton and bound planning exports for `@apadgett/decision-engine/planning`. */

import { createWasmRuntime, type PlanningWasmBindings } from "../boundary.js";
import { createPlanningApi } from "../planning-api.js";

export const planningRuntime = createWasmRuntime<PlanningWasmBindings>("planning");

export function isDecisionEngineReady(): boolean {
  return planningRuntime.isReady();
}

const api = createPlanningApi(planningRuntime);

export const {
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
} = api;

export { DEFAULT_GUYTON_KLINGER_CONFIG, HISTORICAL_RETURNS_SPAN } from "../planning-api.js";

export type * from "../generated/types-planning.js";
export type {
  AccountBalances,
  AccountType,
  ColaMode,
  EarlyRetirementBridge,
  FundingOrder,
  MortalityAnchors,
  MortalityBasis,
  OptimalResult,
  Sex,
  SpiaPricing,
  StrategyId,
  StrategySummary,
  SurvivalCurve,
  SurvivorReductionRule,
} from "../generated/types-studies.js";
export type { PlanningSpiaParams as SpiaParams } from "../generated/types-planning.js";
