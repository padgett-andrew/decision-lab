/** Node 22/24, Astro SSG, and Vitest runtime entrypoint: synchronous `fs.readFileSync` + `initSync`. */

import { readFileSync } from "node:fs";
import { initSync } from "./wasm/decision_engine_wasm.js";
import { createEngineApi } from "./common.js";

let initialized = false;

function ensureSync(): void {
  if (initialized) return;
  const wasmBytes = readFileSync(new URL("./wasm/decision_engine_wasm_bg.wasm", import.meta.url));
  initSync({ module: wasmBytes });
  initialized = true;
}

const api = createEngineApi({
  runtime: "node",
  isReady: () => {
    ensureSync();
    return true;
  },
  ensureSync,
  init: () => {
    ensureSync();
    return Promise.resolve();
  },
});

export const {
  initDecisionEngine,
  isDecisionEngineReady,
  engineVersion,
  getDefaultMortalityAnchors,
  computeAnnualQx,
  survivalCurve,
  computeJointSurvivalCurve,
  computeJointAnnuityPvFactor,
  evaluateSpia,
  evaluateQuickAnnuityDollars,
  evaluateQuickAnnuityDollarsBatch,
  priceSpia,
  evaluateEarlyRetirementBridge,
  evaluateSpiaCouples,
  evaluateSocialSecurityLab,
  evaluateSocialSecurityBridge,
  ssBenefitFactor,
  inferPiaFromBenefit,
  computeAnnualTax,
  listStateTaxSchedules,
  evaluateRothConversionLab,
  runMonteCarloRetirement,
  solveRetirementAge,
  projectPreRetirementBuckets,
  computePortfolioHistoricalReturns,
  computeHistoricalStats,
  evaluateGuytonKlingerYear,
  optimizeJointStrategy,
} = api;

export {
  DEFAULT_GUYTON_KLINGER_CONFIG,
  DEFAULT_MORTALITY_ANCHORS,
  HISTORICAL_RETURNS_SPAN,
  MAX_EMBEDDED_GAIN_SHARE,
  MAX_HEALTH_MULT,
  MAX_MARGINAL_TAX_RATE,
  MAX_PURCHASE_AGE,
  MIN_EMBEDDED_GAIN_SHARE,
  MIN_HEALTH_MULT,
  MIN_MARGINAL_TAX_RATE,
  MIN_TABLE_AGE,
  RISK_NEUTRAL_EPS,
  totalWealth,
} from "./common.js";

export type * from "./types.js";
