/** Shared runtime singleton and bound planning exports for `@apadgett/decision-engine/planning`. */
import { createWasmRuntime } from "../boundary.js";
import { createPlanningApi } from "../planning-api.js";
export const planningRuntime = createWasmRuntime("planning");
export function isDecisionEngineReady() {
    return planningRuntime.isReady();
}
const api = createPlanningApi(planningRuntime);
export const { evaluateSpiaCouples, evaluateSocialSecurityLab, ssBenefitFactor, listStateTaxSchedules, evaluateRothConversionLab, runMonteCarloRetirement, solveRetirementAge, projectPreRetirementBuckets, getHistoricalAnnualReturns, blendHistoricalYearReturn, inferHistoricalWeightsFromReturn, computePortfolioHistoricalReturns, computeHistoricalStats, evaluateGuytonKlingerYear, optimizeJointStrategy, } = api;
export { DEFAULT_GUYTON_KLINGER_CONFIG, HISTORICAL_RETURNS_SPAN } from "../planning-api.js";
