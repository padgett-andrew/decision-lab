/**
 * Unified root runtime exposing both Studies (01-03) and Planning APIs over a single
 * `wasm-planning` WebAssembly instance (superset of `studies`).
 */

import { planningRuntime } from "./planning/runtime.js";
import { createStudiesApi } from "./studies-api.js";

export { planningRuntime as rootRuntime };

const studiesApi = createStudiesApi(planningRuntime);

export const {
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
} = studiesApi;

export {
  MAX_EMBEDDED_GAIN_SHARE,
  MAX_HEALTH_MULT,
  MAX_MARGINAL_TAX_RATE,
  MAX_PURCHASE_AGE,
  MAX_SCREENING_PREVALENCE,
  MIN_EMBEDDED_GAIN_SHARE,
  MIN_HEALTH_MULT,
  MIN_MARGINAL_TAX_RATE,
  MIN_SCREENING_PREVALENCE,
  MIN_TABLE_AGE,
  NFL_DOME_REFERENCE_ELEVATION_FT,
  NFL_ISOTROPIC_WIND_FACTOR,
  NFL_STANDARD_DOME_AIR_DENSITY,
  RISK_NEUTRAL_EPS,
  totalWealth,
} from "./studies-api.js";

export {
  blendHistoricalYearReturn,
  computeHistoricalStats,
  computePortfolioHistoricalReturns,
  DEFAULT_GUYTON_KLINGER_CONFIG,
  evaluateGuytonKlingerYear,
  evaluateRothConversionLab,
  evaluateSocialSecurityLab,
  evaluateSpiaCouples,
  getHistoricalAnnualReturns,
  HISTORICAL_RETURNS_SPAN,
  inferHistoricalWeightsFromReturn,
  isDecisionEngineReady,
  listStateTaxSchedules,
  optimizeJointStrategy,
  projectPreRetirementBuckets,
  runMonteCarloRetirement,
  solveRetirementAge,
  ssBenefitFactor,
} from "./planning/runtime.js";

export type * from "./types.js";
