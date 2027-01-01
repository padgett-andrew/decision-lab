/**
 * Strongly-typed Retirement Planning, 50-State 2026 Tax, Social Security, Roth Ladder,
 * 1928-2025 Historical Returns, Monte Carlo, and Joint Multi-Lever Optimizer wrappers.
 */
import { decodeArray, decodeFiniteNumber, decodeFloat64Array, decodeRecord, } from "./boundary.js";
export const HISTORICAL_RETURNS_SPAN = {
    startYear: 1928,
    endYear: 2025,
    years: 98,
    blockSizeYears: 3,
};
export const DEFAULT_GUYTON_KLINGER_CONFIG = {
    upperGuardrailPct: 0.2,
    lowerGuardrailPct: 0.2,
    cutAdjustmentPct: 0.1,
    raiseAdjustmentPct: 0.1,
    capitalPreservationMinRemainingYears: 15,
    defaultInflationRate: 0.025,
    maxSpendMultiplier: 1.5,
};
const COUPLES_SPIA_KEYS = [
    "isJoint",
    "totalWealth",
    "pricing",
    "optimal",
    "selected",
    "incomeFloorSeries",
];
const SS_LAB_KEYS = [
    "isCouple",
    "optimalPrimaryAge",
    "selectedExpectedPv",
    "cumulativeSeries",
    "ageGrid",
];
const STATE_TAX_KEYS = [
    "code",
    "name",
    "regime",
    "topMarginalRate",
];
const ROTH_LAB_KEYS = [
    "rmdStartAge",
    "totalConverted",
    "lifetimeTaxSaved",
    "schedule",
    "bracketSweep",
];
const MC_RESULT_KEYS = [
    "fiNumber",
    "successRatePct",
    "medianAtRetirement",
    "medianAtEnd",
    "series",
];
const RETIRE_AGE_KEYS = [
    "curve",
    "earliestAge85Pct",
    "earliestAge90Pct",
    "levers",
];
const BUCKET_PROJ_KEYS = [
    "targetAge",
    "p25",
    "p50",
    "p75",
];
const HIST_ROW_KEYS = [
    "year",
    "usEquity",
    "intlEquity",
    "bond",
    "cash",
    "cpi",
];
const HIST_WEIGHTS_KEYS = [
    "equityWeight",
    "bondWeight",
    "cashWeight",
];
const HIST_STATS_KEYS = [
    "arithmeticMeanPct",
    "geometricMeanPct",
    "volatilityPct",
];
const GK_YEAR_KEYS = [
    "adjustedRealSpend",
    "netPortfolioWithdrawal",
    "action",
];
const JOINT_OPT_KEYS = [
    "goal",
    "baseline",
    "optimal",
    "adoptedStrategies",
    "rankedCandidates",
    "leverBreakdown",
    "deltas",
];
export function createPlanningApi(runtime) {
    function evaluateSpiaCouples(input, anchors) {
        const raw = runtime.requireBindings().evaluateSpiaCouples({
            ...input,
            anchors: anchors ?? null,
        });
        return decodeRecord(raw, "evaluateSpiaCouples", COUPLES_SPIA_KEYS);
    }
    function evaluateSocialSecurityLab(input, anchors) {
        const raw = runtime.requireBindings().evaluateSocialSecurityLab({
            ...input,
            anchors: anchors ?? null,
        });
        return decodeRecord(raw, "evaluateSocialSecurityLab", SS_LAB_KEYS);
    }
    function ssBenefitFactor(claimAge) {
        return decodeFiniteNumber(runtime.requireBindings().ssBenefitFactor(claimAge), "ssBenefitFactor");
    }
    function listStateTaxSchedules() {
        const raw = runtime.requireBindings().listStateTaxSchedules();
        return decodeArray(raw, "listStateTaxSchedules", STATE_TAX_KEYS);
    }
    function evaluateRothConversionLab(input) {
        const raw = runtime.requireBindings().evaluateRothConversionLab(input);
        return decodeRecord(raw, "evaluateRothConversionLab", ROTH_LAB_KEYS);
    }
    function runMonteCarloRetirement(input) {
        const raw = runtime.requireBindings().runMonteCarloRetirement(input);
        return decodeRecord(raw, "runMonteCarloRetirement", MC_RESULT_KEYS);
    }
    function solveRetirementAge(input) {
        const raw = runtime.requireBindings().solveRetirementAge(input);
        return decodeRecord(raw, "solveRetirementAge", RETIRE_AGE_KEYS);
    }
    function projectPreRetirementBuckets(input) {
        const raw = runtime.requireBindings().projectPreRetirementBuckets(input);
        return decodeRecord(raw, "projectPreRetirementBuckets", BUCKET_PROJ_KEYS);
    }
    function getHistoricalAnnualReturns() {
        const raw = runtime.requireBindings().getHistoricalAnnualReturns();
        return decodeArray(raw, "getHistoricalAnnualReturns", HIST_ROW_KEYS);
    }
    function blendHistoricalYearReturn(input) {
        return decodeFiniteNumber(runtime.requireBindings().blendHistoricalYearReturn(input), "blendHistoricalYearReturn");
    }
    function inferHistoricalWeightsFromReturn(expectedRealReturnPct) {
        const raw = runtime.requireBindings().inferHistoricalWeightsFromReturn(expectedRealReturnPct);
        return decodeRecord(raw, "inferHistoricalWeightsFromReturn", HIST_WEIGHTS_KEYS);
    }
    function computePortfolioHistoricalReturns(weights) {
        return decodeFloat64Array(runtime.requireBindings().computePortfolioHistoricalReturns(weights), "computePortfolioHistoricalReturns");
    }
    function computeHistoricalStats(returns) {
        const vec = returns instanceof Float64Array ? returns : Float64Array.from(returns);
        const raw = runtime.requireBindings().computeHistoricalStats(vec);
        return decodeRecord(raw, "computeHistoricalStats", HIST_STATS_KEYS);
    }
    function evaluateGuytonKlingerYear(input) {
        const raw = runtime.requireBindings().evaluateGuytonKlingerYear(input);
        return decodeRecord(raw, "evaluateGuytonKlingerYear", GK_YEAR_KEYS);
    }
    function optimizeJointStrategy(input) {
        const raw = runtime.requireBindings().optimizeJointStrategy(input);
        return decodeRecord(raw, "optimizeJointStrategy", JOINT_OPT_KEYS);
    }
    return {
        evaluateSpiaCouples,
        evaluateSocialSecurityLab,
        ssBenefitFactor,
        listStateTaxSchedules,
        evaluateRothConversionLab,
        runMonteCarloRetirement,
        solveRetirementAge,
        projectPreRetirementBuckets,
        getHistoricalAnnualReturns,
        blendHistoricalYearReturn,
        inferHistoricalWeightsFromReturn,
        computePortfolioHistoricalReturns,
        computeHistoricalStats,
        evaluateGuytonKlingerYear,
        optimizeJointStrategy,
    };
}
