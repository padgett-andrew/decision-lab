/**
 * Strongly-typed Study 01 (NFL), Study 02 (Screening), and Study 03 (SPIA & Mortality)
 * wrappers bound to a `WasmRuntime<StudiesWasmBindings>`.
 */
import { decodeArray, decodeFiniteNumber, decodeFloat64Array, decodeNullableRecord, decodeRecord, } from "./boundary.js";
// Study 03 (SPIA & Mortality) domain bounds
export const RISK_NEUTRAL_EPS = 1e-6;
export const MIN_TABLE_AGE = 40;
export const MAX_PURCHASE_AGE = 80;
export const MIN_HEALTH_MULT = 0.25;
export const MAX_HEALTH_MULT = 3.5;
export const MIN_MARGINAL_TAX_RATE = 0.1;
export const MAX_MARGINAL_TAX_RATE = 0.37;
export const MIN_EMBEDDED_GAIN_SHARE = 0.0;
export const MAX_EMBEDDED_GAIN_SHARE = 0.8;
// Study 01 (NFL 4th-Down) physics constants
export const NFL_DOME_REFERENCE_ELEVATION_FT = 10;
export const NFL_STANDARD_DOME_AIR_DENSITY = 1.199;
export const NFL_ISOTROPIC_WIND_FACTOR = 2 / Math.PI;
// Study 02 (Screening) domain bounds
export const MIN_SCREENING_PREVALENCE = 0.0005;
export const MAX_SCREENING_PREVALENCE = 0.5;
export function totalWealth(params) {
    return params.traditionalBalance + params.taxableBalance + params.rothBalance;
}
const SURVIVAL_CURVE_KEYS = [
    "purchaseAge",
    "sex",
    "basis",
    "ages",
    "survival",
    "lifeExpectancy",
];
const SPIA_EVAL_KEYS = [
    "totalWealth",
    "pricing",
    "optimal",
    "strategies",
    "earlyBridge",
];
const SPIA_PRICING_KEYS = [
    "marketPayoutRate",
    "mwrBuyer",
    "afterTaxMwrBuyer",
    "exclusionRatio",
];
const EARLY_BRIDGE_KEYS = [
    "purchaseAge",
    "ssStartAge",
    "bridgeYears",
    "tipsBridgeCost",
];
const NFL_POSTERIOR_KEYS = [
    "mean",
    "p05",
    "p95",
    "etaMean",
    "rho",
];
const NFL_EVAL_KEYS = [
    "yardline100",
    "post",
    "domeEquiv",
    "ewpaMean",
    "recommended",
];
const NFL_CURVE_KEYS = [
    "distance",
    "ewpaMean",
    "ewpaP05",
    "ewpaP95",
];
const SCREENING_EVAL_KEYS = [
    "single",
    "twoStage",
    "active",
    "lossesPerCase",
    "lossesPer1000",
    "optimalRegime",
    "regimeIntervals",
];
const SCREENING_CURVE_KEYS = [
    "prevalence",
    "ppvSingle",
    "ppvTwoStage",
    "optimalRegime",
];
export function createStudiesApi(runtime) {
    function survivalCurve(purchaseAge, sex = "unisex", basis = "general_pop", healthMultiplier = 1.0, anchors) {
        const raw = runtime.requireBindings().computeSurvivalCurve({
            purchaseAge,
            sex,
            basis,
            healthMultiplier,
            anchors: anchors ?? null,
        });
        return decodeRecord(raw, "computeSurvivalCurve", SURVIVAL_CURVE_KEYS);
    }
    function evaluateSpia(params, anchors, includeStrategies = false) {
        const raw = runtime.requireBindings().evaluateSpia({
            params,
            anchors: anchors ?? null,
            includeStrategies,
        });
        return decodeRecord(raw, "evaluateSpia", SPIA_EVAL_KEYS);
    }
    function evaluateQuickAnnuityDollars(params, anchors) {
        return decodeFiniteNumber(runtime.requireBindings().evaluateQuickAnnuityDollars({
            params,
            anchors: anchors ?? null,
        }), "evaluateQuickAnnuityDollars");
    }
    function evaluateQuickAnnuityDollarsBatch(paramsList, anchors) {
        return decodeFloat64Array(runtime.requireBindings().evaluateQuickAnnuityDollarsBatch({
            paramsList,
            anchors: anchors ?? null,
        }), "evaluateQuickAnnuityDollarsBatch");
    }
    function priceSpia(params, anchors) {
        const raw = runtime.requireBindings().priceSpia({
            params,
            anchors: anchors ?? null,
        });
        return decodeRecord(raw, "priceSpia", SPIA_PRICING_KEYS);
    }
    function evaluateEarlyRetirementBridge(params, anchors) {
        const raw = runtime.requireBindings().evaluateEarlyRetirementBridge({
            params,
            anchors: anchors ?? null,
        });
        return decodeNullableRecord(raw, "evaluateEarlyRetirementBridge", EARLY_BRIDGE_KEYS);
    }
    function computeNflAirDensity(input) {
        return decodeFiniteNumber(runtime.requireBindings().computeNflAirDensity(input), "computeNflAirDensity");
    }
    function predictNflKickPosterior(input) {
        const raw = runtime.requireBindings().predictNflKickPosterior(input);
        return decodeRecord(raw, "predictNflKickPosterior", NFL_POSTERIOR_KEYS);
    }
    function nflDomeEquivalentDistance(input) {
        return decodeFiniteNumber(runtime.requireBindings().nflDomeEquivalentDistance(input), "nflDomeEquivalentDistance");
    }
    function predictNflWinProb(input) {
        return decodeFiniteNumber(runtime.requireBindings().predictNflWinProb(input), "predictNflWinProb");
    }
    function nflCloseFinishProb(input) {
        return decodeFiniteNumber(runtime.requireBindings().nflCloseFinishProb(input), "nflCloseFinishProb");
    }
    function nflTimeoutOptionValue(input) {
        return decodeFiniteNumber(runtime.requireBindings().nflTimeoutOptionValue(input), "nflTimeoutOptionValue");
    }
    function nflMissedFgOppYardline100(yardline100, kickDistance) {
        return decodeFiniteNumber(runtime.requireBindings().nflMissedFgOppYardline100(yardline100, kickDistance), "nflMissedFgOppYardline100");
    }
    function evaluateNflFourthDown(input) {
        const raw = runtime.requireBindings().evaluateNflFourthDown(input);
        return decodeRecord(raw, "evaluateNflFourthDown", NFL_EVAL_KEYS);
    }
    function evaluateNflEwpaCurve(input) {
        const raw = runtime.requireBindings().evaluateNflEwpaCurve(input);
        return decodeArray(raw, "evaluateNflEwpaCurve", NFL_CURVE_KEYS);
    }
    function bivariateNormalJointProb(p1, p2, rho) {
        return decodeFiniteNumber(runtime.requireBindings().bivariateNormalJointProb(p1, p2, rho), "bivariateNormalJointProb");
    }
    function evaluateScreening(params) {
        const raw = runtime.requireBindings().evaluateScreening(params);
        return decodeRecord(raw, "evaluateScreening", SCREENING_EVAL_KEYS);
    }
    function buildScreeningPrevalenceCurve(input) {
        const raw = runtime.requireBindings().buildScreeningPrevalenceCurve(input);
        return decodeArray(raw, "buildScreeningPrevalenceCurve", SCREENING_CURVE_KEYS);
    }
    return {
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
    };
}
