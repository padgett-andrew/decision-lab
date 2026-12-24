/** Shared runtime singleton and bound Study 01-03 exports for `@apadgett/decision-engine/studies`. */

import { createWasmRuntime, type StudiesWasmBindings } from "../boundary.js";
import { createStudiesApi } from "../studies-api.js";

export const studiesRuntime = createWasmRuntime<StudiesWasmBindings>("studies");

export function isDecisionEngineReady(): boolean {
  return studiesRuntime.isReady();
}

const api = createStudiesApi(studiesRuntime);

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
} = api;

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
} from "../studies-api.js";

export type * from "../generated/types-studies.js";
