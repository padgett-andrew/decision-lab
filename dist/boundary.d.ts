/**
 * Strongly-typed WebAssembly runtime container and runtime-verified boundary decoders.
 *
 * Eliminates blind `as T` casts: every WASM binding is declared explicitly on
 * `StudiesWasmBindings` / `PlanningWasmBindings`, and every return value is validated
 * at runtime via TypeScript assertion predicates (`asserts value is T`).
 */
export interface WasmInitInput {
    readonly module: WebAssembly.Module | BufferSource | Response | URL | string;
}
export interface WasmLifecycleBindings {
    default(module_or_path?: WasmInitInput | URL | string | BufferSource | Response): Promise<unknown>;
    initSync(module: WasmInitInput | WebAssembly.Module | BufferSource): unknown;
}
/** Exact `camelCase` WASM exports compiled under `--features studies`. */
export interface StudiesWasmBindings extends WasmLifecycleBindings {
    computeSurvivalCurve(input: unknown): unknown;
    evaluateSpia(input: unknown): unknown;
    evaluateQuickAnnuityDollars(input: unknown): number;
    evaluateQuickAnnuityDollarsBatch(input: unknown): Float64Array;
    priceSpia(input: unknown): unknown;
    evaluateEarlyRetirementBridge(input: unknown): unknown;
    computeNflAirDensity(input: unknown): number;
    predictNflKickPosterior(input: unknown): unknown;
    nflDomeEquivalentDistance(input: unknown): number;
    predictNflWinProb(input: unknown): number;
    nflCloseFinishProb(input: unknown): number;
    nflTimeoutOptionValue(input: unknown): number;
    nflMissedFgOppYardline100(yardline100: number, kickDistance: number): number;
    evaluateNflFourthDown(input: unknown): unknown;
    evaluateNflEwpaCurve(input: unknown): unknown;
    bivariateNormalJointProb(p1: number, p2: number, rho: number): number;
    evaluateScreening(input: unknown): unknown;
    buildScreeningPrevalenceCurve(input: unknown): unknown;
}
/** Exact `camelCase` WASM exports compiled under `--features planning` (superset of `studies`). */
export interface PlanningWasmBindings extends StudiesWasmBindings {
    evaluateSpiaCouples(input: unknown): unknown;
    evaluateSocialSecurityLab(input: unknown): unknown;
    ssBenefitFactor(claimAge: number): number;
    listStateTaxSchedules(): unknown;
    evaluateRothConversionLab(input: unknown): unknown;
    runMonteCarloRetirement(input: unknown): unknown;
    solveRetirementAge(input: unknown): unknown;
    projectPreRetirementBuckets(input: unknown): unknown;
    getHistoricalAnnualReturns(): unknown;
    blendHistoricalYearReturn(input: unknown): number;
    inferHistoricalWeightsFromReturn(expectedRealReturnPct: number): unknown;
    computePortfolioHistoricalReturns(weights: unknown): Float64Array;
    computeHistoricalStats(returns: Float64Array): unknown;
    evaluateGuytonKlingerYear(input: unknown): unknown;
    optimizeJointStrategy(input: unknown): unknown;
}
/** Idempotent, deduplicated lifecycle controller for one WASM module instance. */
export interface WasmRuntime<TBindings extends WasmLifecycleBindings> {
    isReady(): boolean;
    requireBindings(): TBindings;
    markReady(bindings: TBindings): void;
    initOnce(loader: () => Promise<TBindings>): Promise<void>;
}
export declare function createWasmRuntime<TBindings extends WasmLifecycleBindings>(label: string): WasmRuntime<TBindings>;
export declare function decodeRecord<T extends object>(value: unknown, fnName: string, requiredKeys: readonly (keyof T & string)[]): T;
export declare function decodeNullableRecord<T extends object>(value: unknown, fnName: string, requiredKeys: readonly (keyof T & string)[]): T | null;
export declare function decodeArray<T extends object>(value: unknown, fnName: string, itemKeys: readonly (keyof T & string)[]): readonly T[];
export declare function decodeFiniteNumber(value: unknown, fnName: string): number;
export declare function decodeFloat64Array(value: unknown, fnName: string): Float64Array;
