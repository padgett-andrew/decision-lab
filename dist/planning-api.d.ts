/**
 * Strongly-typed Retirement Planning, 50-State 2026 Tax, Social Security, Roth Ladder,
 * 1928-2025 Historical Returns, Monte Carlo, and Joint Multi-Lever Optimizer wrappers.
 */
import { type PlanningWasmBindings, type WasmRuntime } from "./boundary.js";
import type { BucketProjectionInput, BucketProjectionResult, CouplesSpiaInput, CouplesSpiaResult, GuardrailYearInput, GuardrailYearResult, GuytonKlingerConfig, HistoricalAnnualReturn, HistoricalBlendRequest, HistoricalDataSpan, HistoricalPortfolioWeights, HistoricalStatsSummary, JointOptimizerInput, JointOptimizerResult, MonteCarloInput, MonteCarloResult, RetirementAgeSolverInput, RetirementAgeSolverResult, RothConversionLabInput, RothConversionLabResult, SocialSecurityLabInput, SocialSecurityLabResult, StateTaxSummary } from "./generated/types-planning.js";
import type { MortalityAnchors } from "./generated/types-studies.js";
export declare const HISTORICAL_RETURNS_SPAN: HistoricalDataSpan;
export declare const DEFAULT_GUYTON_KLINGER_CONFIG: GuytonKlingerConfig;
export declare function createPlanningApi<TBindings extends PlanningWasmBindings>(runtime: WasmRuntime<TBindings>): {
    evaluateSpiaCouples: (input: CouplesSpiaInput, anchors?: MortalityAnchors) => CouplesSpiaResult;
    evaluateSocialSecurityLab: (input: SocialSecurityLabInput, anchors?: MortalityAnchors) => SocialSecurityLabResult;
    ssBenefitFactor: (claimAge: number) => number;
    listStateTaxSchedules: () => readonly StateTaxSummary[];
    evaluateRothConversionLab: (input: RothConversionLabInput) => RothConversionLabResult;
    runMonteCarloRetirement: (input: MonteCarloInput) => MonteCarloResult;
    solveRetirementAge: (input: RetirementAgeSolverInput) => RetirementAgeSolverResult;
    projectPreRetirementBuckets: (input: BucketProjectionInput) => BucketProjectionResult;
    getHistoricalAnnualReturns: () => readonly HistoricalAnnualReturn[];
    blendHistoricalYearReturn: (input: HistoricalBlendRequest) => number;
    inferHistoricalWeightsFromReturn: (expectedRealReturnPct: number) => HistoricalPortfolioWeights;
    computePortfolioHistoricalReturns: (weights: HistoricalPortfolioWeights) => Float64Array;
    computeHistoricalStats: (returns: readonly number[] | Float64Array) => HistoricalStatsSummary;
    evaluateGuytonKlingerYear: (input: GuardrailYearInput) => GuardrailYearResult;
    optimizeJointStrategy: (input: JointOptimizerInput) => JointOptimizerResult;
};
