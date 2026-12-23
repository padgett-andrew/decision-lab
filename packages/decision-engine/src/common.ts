/** Shared runtime-agnostic wrappers, constants, and typed WASM bindings for `@apadgett/decision-engine`. */

import * as rawWasm from "./wasm/decision_engine_wasm.js";
import type {
  AnnualQxRequest,
  AnnualTaxBreakdown,
  AnnualTaxInput,
  BucketProjectionInput,
  BucketProjectionResult,
  CouplesSpiaInput,
  CouplesSpiaResult,
  EarlyRetirementBridge,
  GuardrailYearInput,
  GuardrailYearResult,
  GuytonKlingerConfig,
  HistoricalPortfolioWeights,
  HistoricalStatsSummary,
  JointAnnuityPvRequest,
  JointOptimizerInput,
  JointOptimizerResult,
  JointSurvivalCurve,
  JointSurvivalRequest,
  MonteCarloInput,
  MonteCarloResult,
  MortalityAnchors,
  MortalityBasis,
  RetirementAgeSolverInput,
  RetirementAgeSolverResult,
  RothConversionLabInput,
  RothConversionLabResult,
  Sex,
  SocialSecurityBridgeRequest,
  SocialSecurityBridgeResult,
  SocialSecurityLabInput,
  SocialSecurityLabResult,
  SpiaEvaluation,
  SpiaParams,
  SpiaPricing,
  StateTaxSummary,
  SurvivalCurve,
  TaxConfig,
} from "./types.js";

export const RISK_NEUTRAL_EPS = 0.05;
export const MIN_TABLE_AGE = 40;
export const MAX_PURCHASE_AGE = 80;
export const MIN_HEALTH_MULT = 0.25;
export const MAX_HEALTH_MULT = 3.5;
export const MIN_MARGINAL_TAX_RATE = 0.1;
export const MAX_MARGINAL_TAX_RATE = 0.37;
export const MIN_EMBEDDED_GAIN_SHARE = 0;
export const MAX_EMBEDDED_GAIN_SHARE = 0.8;

export const HISTORICAL_RETURNS_SPAN = {
  startYear: 1928,
  endYear: 2025,
  years: 98,
  defaultBlockSizeYears: 3,
} as const;

export const DEFAULT_GUYTON_KLINGER_CONFIG: Readonly<GuytonKlingerConfig> = {
  upperGuardrailPct: 0.2,
  lowerGuardrailPct: 0.2,
  cutAdjustmentPct: 0.1,
  raiseAdjustmentPct: 0.1,
  capitalPreservationMinRemainingYears: 15,
  defaultInflationRate: 0.025,
  maxSpendMultiplier: 2.5,
};

/** Default SSA 2023 Period Life Table (2026 TR) & SOA 2012 IAM Basic 5-year anchor table. */
export const DEFAULT_MORTALITY_ANCHORS: MortalityAnchors = {
  source_label: "SSA 2023 Period Life Table (2026 TR) & SOA 2012 IAM Basic (IDs 2581/2582)",
  terminal_age: 115,
  anchor_ages: [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115],
  male_qx: [
    0.003115, 0.003931, 0.005126, 0.007491, 0.011337, 0.016455, 0.022903, 0.033802, 0.055633,
    0.09268, 0.159458, 0.262268, 0.366568, 0.467998, 0.597297, 0.762319,
  ],
  female_qx: [
    0.001643, 0.002187, 0.00303, 0.004532, 0.006923, 0.010188, 0.014769, 0.023846, 0.041183,
    0.071752, 0.129176, 0.216846, 0.32968, 0.451031, 0.597297, 0.762319,
  ],
  annuitant_male_qx: [
    0.000955, 0.001355, 0.002285, 0.003616, 0.005662, 0.009007, 0.012619, 0.020905, 0.036927,
    0.066505, 0.122214, 0.205844, 0.298452, 0.4, 0.4, 0.4,
  ],
  annuitant_female_qx: [
    0.000613, 0.000866, 0.00129, 0.002166, 0.003844, 0.006829, 0.010083, 0.015869, 0.027579,
    0.054441, 0.098197, 0.162722, 0.256357, 0.367898, 0.4, 0.4,
  ],
};

/** Sum non-negative Traditional, Taxable, and Roth balances. */
export function totalWealth(
  params: Pick<SpiaParams, "traditionalBalance" | "taxableBalance" | "rothBalance">
): number {
  return (
    Math.max(0, params.traditionalBalance) +
    Math.max(0, params.taxableBalance) +
    Math.max(0, params.rothBalance)
  );
}

export interface EngineRuntimeHooks {
  readonly runtime: "workerd" | "node" | "browser";
  readonly isReady: () => boolean;
  readonly ensureSync: () => void;
  readonly init: () => Promise<void>;
}

type WasmFn = (...args: unknown[]) => unknown;

function getWasmExports(): Record<string, unknown> {
  return rawWasm as unknown as Record<string, unknown>;
}

function callWasm<T>(hooks: EngineRuntimeHooks, exportName: string, ...args: unknown[]): T {
  hooks.ensureSync();
  const candidate = getWasmExports()[exportName];
  if (typeof candidate !== "function") {
    throw new Error(
      `@apadgett/decision-engine (${hooks.runtime}): WASM export "${exportName}" is not available in this build.`
    );
  }
  return (candidate as WasmFn)(...args) as T;
}

function toFloat64Array(raw: Float64Array | readonly number[]): Float64Array {
  return raw instanceof Float64Array ? raw : Float64Array.from(raw);
}

function withDefaultYear(input: MonteCarloInput): MonteCarloInput {
  return {
    ...input,
    currentYear: input.currentYear ?? new Date().getUTCFullYear(),
  };
}

export interface DecisionEngineApi {
  readonly initDecisionEngine: () => Promise<void>;
  readonly isDecisionEngineReady: () => boolean;
  readonly engineVersion: () => string;
  readonly getDefaultMortalityAnchors: () => MortalityAnchors;
  readonly computeAnnualQx: (request: AnnualQxRequest) => number;
  readonly survivalCurve: (
    purchaseAge: number,
    sex: Sex,
    basis?: MortalityBasis,
    healthMultiplier?: number,
    anchors?: MortalityAnchors
  ) => SurvivalCurve;
  readonly computeJointSurvivalCurve: (request: JointSurvivalRequest) => JointSurvivalCurve;
  readonly computeJointAnnuityPvFactor: (request: JointAnnuityPvRequest) => number;
  readonly evaluateSpia: (
    params: SpiaParams,
    anchors?: MortalityAnchors,
    includeStrategies?: boolean
  ) => SpiaEvaluation;
  readonly evaluateQuickAnnuityDollars: (
    params: SpiaParams,
    anchors?: MortalityAnchors
  ) => number;
  readonly evaluateQuickAnnuityDollarsBatch: (
    paramsList: readonly SpiaParams[],
    anchors?: MortalityAnchors
  ) => Float64Array;
  readonly priceSpia: (params: SpiaParams, anchors?: MortalityAnchors) => SpiaPricing;
  readonly evaluateEarlyRetirementBridge: (
    params: SpiaParams,
    anchors?: MortalityAnchors
  ) => EarlyRetirementBridge | null;
  readonly evaluateSpiaCouples: (
    input: CouplesSpiaInput,
    anchors?: MortalityAnchors
  ) => CouplesSpiaResult;
  readonly evaluateSocialSecurityLab: (
    input: SocialSecurityLabInput,
    anchors?: MortalityAnchors
  ) => SocialSecurityLabResult;
  readonly evaluateSocialSecurityBridge: (
    request?: SocialSecurityBridgeRequest
  ) => SocialSecurityBridgeResult;
  readonly ssBenefitFactor: (claimAge: number) => number;
  readonly inferPiaFromBenefit: (monthlyEst: number, claimAge: number) => number;
  readonly computeAnnualTax: (input: AnnualTaxInput, config?: TaxConfig) => AnnualTaxBreakdown;
  readonly listStateTaxSchedules: () => readonly StateTaxSummary[];
  readonly evaluateRothConversionLab: (input: RothConversionLabInput) => RothConversionLabResult;
  readonly runMonteCarloRetirement: (input: MonteCarloInput) => MonteCarloResult;
  readonly solveRetirementAge: (input: RetirementAgeSolverInput) => RetirementAgeSolverResult;
  readonly projectPreRetirementBuckets: (input: BucketProjectionInput) => BucketProjectionResult;
  readonly computePortfolioHistoricalReturns: (
    weights: HistoricalPortfolioWeights
  ) => Float64Array;
  readonly computeHistoricalStats: (returns: ArrayLike<number>) => HistoricalStatsSummary;
  readonly evaluateGuytonKlingerYear: (input: GuardrailYearInput) => GuardrailYearResult;
  readonly optimizeJointStrategy: (input: JointOptimizerInput) => JointOptimizerResult;
}

/** Bind all 27 typed engine functions to a specific runtime's WASM initialization hooks. */
export function createEngineApi(hooks: EngineRuntimeHooks): DecisionEngineApi {
  return {
    initDecisionEngine: () => hooks.init(),
    isDecisionEngineReady: () => hooks.isReady(),
    engineVersion: () => callWasm<string>(hooks, "engine_version"),
    getDefaultMortalityAnchors: () =>
      callWasm<MortalityAnchors>(hooks, "get_default_mortality_anchors"),
    computeAnnualQx: (request) => callWasm<number>(hooks, "compute_annual_qx", request),
    survivalCurve: (purchaseAge, sex, basis = "general_pop", healthMultiplier = 1, anchors) =>
      callWasm<SurvivalCurve>(hooks, "compute_survival_curve", {
        purchaseAge,
        sex,
        basis,
        healthMultiplier,
        ...(anchors ? { anchors } : {}),
      }),
    computeJointSurvivalCurve: (request) =>
      callWasm<JointSurvivalCurve>(hooks, "compute_joint_survival_curve", request),
    computeJointAnnuityPvFactor: (request) =>
      callWasm<number>(hooks, "compute_joint_annuity_pv_factor", request),
    evaluateSpia: (params, anchors, includeStrategies = false) =>
      callWasm<SpiaEvaluation>(hooks, "evaluate_spia", {
        params,
        ...(anchors ? { anchors } : {}),
        includeStrategies,
      }),
    evaluateQuickAnnuityDollars: (params, anchors) =>
      callWasm<number>(hooks, "evaluate_quick_annuity_dollars", {
        params,
        ...(anchors ? { anchors } : {}),
      }),
    evaluateQuickAnnuityDollarsBatch: (paramsList, anchors) =>
      toFloat64Array(
        callWasm<Float64Array | number[]>(hooks, "evaluate_quick_annuity_dollars_batch", {
          paramsList,
          ...(anchors ? { anchors } : {}),
        })
      ),
    priceSpia: (params, anchors) =>
      callWasm<SpiaPricing>(hooks, "price_spia", {
        params,
        ...(anchors ? { anchors } : {}),
      }),
    evaluateEarlyRetirementBridge: (params, anchors) =>
      callWasm<EarlyRetirementBridge | null>(hooks, "evaluate_early_retirement_bridge", {
        params,
        ...(anchors ? { anchors } : {}),
      }),
    evaluateSpiaCouples: (input, anchors) =>
      callWasm<CouplesSpiaResult>(hooks, "evaluate_spia_couples", {
        ...input,
        ...(anchors ? { anchors } : {}),
      }),
    evaluateSocialSecurityLab: (input, anchors) =>
      callWasm<SocialSecurityLabResult>(hooks, "evaluate_social_security_lab", {
        ...input,
        ...(anchors ? { anchors } : {}),
      }),
    evaluateSocialSecurityBridge: (request = {}) =>
      callWasm<SocialSecurityBridgeResult>(hooks, "evaluate_social_security_bridge", request),
    ssBenefitFactor: (claimAge) => callWasm<number>(hooks, "ss_benefit_factor", claimAge),
    inferPiaFromBenefit: (monthlyEst, claimAge) =>
      callWasm<number>(hooks, "infer_pia_from_benefit", monthlyEst, claimAge),
    computeAnnualTax: (input, config) =>
      callWasm<AnnualTaxBreakdown>(hooks, "compute_annual_tax", {
        input,
        ...(config ? { config } : {}),
      }),
    listStateTaxSchedules: () =>
      callWasm<StateTaxSummary[]>(hooks, "list_state_tax_schedules"),
    evaluateRothConversionLab: (input) =>
      callWasm<RothConversionLabResult>(hooks, "evaluate_roth_conversion_lab", input),
    runMonteCarloRetirement: (input) =>
      callWasm<MonteCarloResult>(hooks, "run_monte_carlo_retirement", withDefaultYear(input)),
    solveRetirementAge: (input) => {
      const base =
        "monteCarloBase" in input && input.monteCarloBase ? input.monteCarloBase : input.baseline;
      const { baseline: _omitBase, monteCarloBase: _omitMc, ...rest } = input;
      return callWasm<RetirementAgeSolverResult>(hooks, "solve_retirement_age", {
        ...rest,
        monteCarloBase: withDefaultYear(base),
      });
    },
    projectPreRetirementBuckets: (input) =>
      callWasm<BucketProjectionResult>(hooks, "project_pre_retirement_buckets", input),
    computePortfolioHistoricalReturns: (weights) =>
      toFloat64Array(
        callWasm<Float64Array | number[]>(hooks, "compute_portfolio_historical_returns", weights)
      ),
    computeHistoricalStats: (returns) =>
      callWasm<HistoricalStatsSummary>(
        hooks,
        "compute_historical_stats",
        returns instanceof Float64Array ? returns : Float64Array.from(returns)
      ),
    evaluateGuytonKlingerYear: (input) =>
      callWasm<GuardrailYearResult>(hooks, "evaluate_guyton_klinger_year", input),
    optimizeJointStrategy: (input) => {
      const base = "monteCarloBase" in input && input.monteCarloBase
        ? input.monteCarloBase
        : input.baseline;
      const { baseline: _omitBase, monteCarloBase: _omitMc, ...rest } = input;
      return callWasm<JointOptimizerResult>(hooks, "optimize_joint_strategy", {
        ...rest,
        monteCarloBase: withDefaultYear(base),
      });
    },
  };
}
