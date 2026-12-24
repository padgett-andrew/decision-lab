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

export function createWasmRuntime<TBindings extends WasmLifecycleBindings>(
  label: string
): WasmRuntime<TBindings> {
  let bindings: TBindings | null = null;
  let pending: Promise<void> | null = null;

  return {
    isReady(): boolean {
      return bindings !== null;
    },
    requireBindings(): TBindings {
      if (!bindings) {
        throw new Error(
          `[@apadgett/decision-engine] ${label} WASM runtime is not initialized. Call await initDecisionEngine() first.`
        );
      }
      return bindings;
    },
    markReady(loaded: TBindings): void {
      bindings = loaded;
    },
    initOnce(loader: () => Promise<TBindings>): Promise<void> {
      if (bindings) return Promise.resolve();
      if (!pending) {
        pending = loader()
          .then((loaded) => {
            bindings = loaded;
          })
          .catch((err: unknown) => {
            pending = null;
            throw err;
          });
      }
      return pending;
    },
  };
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function assertRecordKeys<T extends object>(
  value: unknown,
  fnName: string,
  requiredKeys: readonly (keyof T & string)[]
): asserts value is T {
  if (!isObjectRecord(value)) {
    throw new Error(
      `[@apadgett/decision-engine] ${fnName} returned non-object payload (${typeof value}).`
    );
  }
  for (const key of requiredKeys) {
    if (!(key in value)) {
      throw new Error(
        `[@apadgett/decision-engine] ${fnName} returned malformed payload: missing required key "${key}".`
      );
    }
  }
}

export function decodeRecord<T extends object>(
  value: unknown,
  fnName: string,
  requiredKeys: readonly (keyof T & string)[]
): T {
  assertRecordKeys<T>(value, fnName, requiredKeys);
  return value;
}

export function decodeNullableRecord<T extends object>(
  value: unknown,
  fnName: string,
  requiredKeys: readonly (keyof T & string)[]
): T | null {
  if (value === null || value === undefined) return null;
  assertRecordKeys<T>(value, fnName, requiredKeys);
  return value;
}

function assertTypedArray<T extends object>(
  value: unknown,
  fnName: string,
  itemKeys: readonly (keyof T & string)[]
): asserts value is readonly T[] {
  if (!Array.isArray(value)) {
    throw new Error(
      `[@apadgett/decision-engine] ${fnName} expected array payload, got ${typeof value}.`
    );
  }
  if (value.length > 0) {
    assertRecordKeys<T>(value[0], `${fnName}[0]`, itemKeys);
  }
}

export function decodeArray<T extends object>(
  value: unknown,
  fnName: string,
  itemKeys: readonly (keyof T & string)[]
): readonly T[] {
  assertTypedArray<T>(value, fnName, itemKeys);
  return value;
}

export function decodeFiniteNumber(value: unknown, fnName: string): number {
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new Error(
      `[@apadgett/decision-engine] ${fnName} returned non-finite number: ${String(value)}.`
    );
  }
  return value;
}

export function decodeFloat64Array(value: unknown, fnName: string): Float64Array {
  if (value instanceof Float64Array) return value;
  if (Array.isArray(value)) return Float64Array.from(value);
  throw new Error(
    `[@apadgett/decision-engine] ${fnName} expected Float64Array, got ${typeof value}.`
  );
}
