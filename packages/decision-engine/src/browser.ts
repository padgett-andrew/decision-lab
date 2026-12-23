/** Browser runtime entrypoint: idempotent streaming `WebAssembly.instantiateStreaming` loader. */

import initWasm from "./wasm/decision_engine_wasm.js";
import { createEngineApi } from "./common.js";

let ready = false;
let initPromise: Promise<void> | null = null;

function init(): Promise<void> {
  if (ready) return Promise.resolve();
  if (initPromise) return initPromise;
  const wasmUrl = new URL("./wasm/decision_engine_wasm_bg.wasm", import.meta.url);
  initPromise = Promise.resolve(initWasm({ module_or_path: wasmUrl }))
    .then(() => {
      ready = true;
    })
    .catch((err: unknown) => {
      initPromise = null;
      throw err;
    });
  return initPromise;
}

function ensureSync(): void {
  if (!ready) {
    throw new Error(
      "@apadgett/decision-engine (browser): call `await initDecisionEngine()` before invoking WASM functions."
    );
  }
}

const api = createEngineApi({
  runtime: "browser",
  isReady: () => ready,
  ensureSync,
  init,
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
