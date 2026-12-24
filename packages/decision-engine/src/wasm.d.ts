/**
 * TypeScript ambient module declarations for build-time generated `wasm-bindgen` artifacts.
 *
 * `.wasm` binaries and `wasm-bindgen` JS glue are generated into `dist/wasm-studies/` and
 * `dist/wasm-planning/` by `scripts/build-engine-pkg.mjs` and published via orphan tags
 * (never committed to `main`).
 */

declare module "*/wasm-planning/decision_engine_wasm.js" {
  import type { PlanningWasmBindings } from "./boundary.js";
  const init: PlanningWasmBindings["default"];
  export default init;
  export const initSync: PlanningWasmBindings["initSync"];
  export const computeSurvivalCurve: PlanningWasmBindings["computeSurvivalCurve"];
  export const evaluateSpia: PlanningWasmBindings["evaluateSpia"];
  export const evaluateQuickAnnuityDollars: PlanningWasmBindings["evaluateQuickAnnuityDollars"];
  export const evaluateQuickAnnuityDollarsBatch: PlanningWasmBindings["evaluateQuickAnnuityDollarsBatch"];
  export const priceSpia: PlanningWasmBindings["priceSpia"];
  export const evaluateEarlyRetirementBridge: PlanningWasmBindings["evaluateEarlyRetirementBridge"];
  export const computeNflAirDensity: PlanningWasmBindings["computeNflAirDensity"];
  export const predictNflKickPosterior: PlanningWasmBindings["predictNflKickPosterior"];
  export const nflDomeEquivalentDistance: PlanningWasmBindings["nflDomeEquivalentDistance"];
  export const predictNflWinProb: PlanningWasmBindings["predictNflWinProb"];
  export const nflCloseFinishProb: PlanningWasmBindings["nflCloseFinishProb"];
  export const nflTimeoutOptionValue: PlanningWasmBindings["nflTimeoutOptionValue"];
  export const nflMissedFgOppYardline100: PlanningWasmBindings["nflMissedFgOppYardline100"];
  export const evaluateNflFourthDown: PlanningWasmBindings["evaluateNflFourthDown"];
  export const evaluateNflEwpaCurve: PlanningWasmBindings["evaluateNflEwpaCurve"];
  export const bivariateNormalJointProb: PlanningWasmBindings["bivariateNormalJointProb"];
  export const evaluateScreening: PlanningWasmBindings["evaluateScreening"];
  export const buildScreeningPrevalenceCurve: PlanningWasmBindings["buildScreeningPrevalenceCurve"];
  export const evaluateSpiaCouples: PlanningWasmBindings["evaluateSpiaCouples"];
  export const evaluateSocialSecurityLab: PlanningWasmBindings["evaluateSocialSecurityLab"];
  export const ssBenefitFactor: PlanningWasmBindings["ssBenefitFactor"];
  export const listStateTaxSchedules: PlanningWasmBindings["listStateTaxSchedules"];
  export const evaluateRothConversionLab: PlanningWasmBindings["evaluateRothConversionLab"];
  export const runMonteCarloRetirement: PlanningWasmBindings["runMonteCarloRetirement"];
  export const solveRetirementAge: PlanningWasmBindings["solveRetirementAge"];
  export const projectPreRetirementBuckets: PlanningWasmBindings["projectPreRetirementBuckets"];
  export const getHistoricalAnnualReturns: PlanningWasmBindings["getHistoricalAnnualReturns"];
  export const blendHistoricalYearReturn: PlanningWasmBindings["blendHistoricalYearReturn"];
  export const inferHistoricalWeightsFromReturn: PlanningWasmBindings["inferHistoricalWeightsFromReturn"];
  export const computePortfolioHistoricalReturns: PlanningWasmBindings["computePortfolioHistoricalReturns"];
  export const computeHistoricalStats: PlanningWasmBindings["computeHistoricalStats"];
  export const evaluateGuytonKlingerYear: PlanningWasmBindings["evaluateGuytonKlingerYear"];
  export const optimizeJointStrategy: PlanningWasmBindings["optimizeJointStrategy"];
}

declare module "*/wasm-studies/decision_engine_wasm.js" {
  import type { StudiesWasmBindings } from "./boundary.js";
  const init: StudiesWasmBindings["default"];
  export default init;
  export const initSync: StudiesWasmBindings["initSync"];
  export const computeSurvivalCurve: StudiesWasmBindings["computeSurvivalCurve"];
  export const evaluateSpia: StudiesWasmBindings["evaluateSpia"];
  export const evaluateQuickAnnuityDollars: StudiesWasmBindings["evaluateQuickAnnuityDollars"];
  export const evaluateQuickAnnuityDollarsBatch: StudiesWasmBindings["evaluateQuickAnnuityDollarsBatch"];
  export const priceSpia: StudiesWasmBindings["priceSpia"];
  export const evaluateEarlyRetirementBridge: StudiesWasmBindings["evaluateEarlyRetirementBridge"];
  export const computeNflAirDensity: StudiesWasmBindings["computeNflAirDensity"];
  export const predictNflKickPosterior: StudiesWasmBindings["predictNflKickPosterior"];
  export const nflDomeEquivalentDistance: StudiesWasmBindings["nflDomeEquivalentDistance"];
  export const predictNflWinProb: StudiesWasmBindings["predictNflWinProb"];
  export const nflCloseFinishProb: StudiesWasmBindings["nflCloseFinishProb"];
  export const nflTimeoutOptionValue: StudiesWasmBindings["nflTimeoutOptionValue"];
  export const nflMissedFgOppYardline100: StudiesWasmBindings["nflMissedFgOppYardline100"];
  export const evaluateNflFourthDown: StudiesWasmBindings["evaluateNflFourthDown"];
  export const evaluateNflEwpaCurve: StudiesWasmBindings["evaluateNflEwpaCurve"];
  export const bivariateNormalJointProb: StudiesWasmBindings["bivariateNormalJointProb"];
  export const evaluateScreening: StudiesWasmBindings["evaluateScreening"];
  export const buildScreeningPrevalenceCurve: StudiesWasmBindings["buildScreeningPrevalenceCurve"];
}

declare module "*.wasm" {
  const wasmModule: WebAssembly.Module;
  export default wasmModule;
}
