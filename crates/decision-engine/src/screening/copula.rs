//! Exact bivariate standard normal CDF via Plackett's identity and 32-point
//! Gauss-Legendre quadrature (zero Monte Carlo variance).
//!
//! Matches `src/decision_lab/studies/screening_thresholds/models.py::bivariate_normal_joint_prob`
//! to `< 1e-12` across the full valid domain `rho in [-0.95, 0.95]`.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use crate::error::EngineError;

/// Maximum supported absolute latent correlation `|rho|` for Plackett quadrature.
pub const MAX_ABS_RHO: f64 = 0.95;

/// Exact 32-point Gauss-Legendre nodes on `[-1, 1]` (`numpy.polynomial.legendre.leggauss(32)`).
#[rustfmt::skip]
const GL32_NODES: [f64; 32] = [
    -9.972_638_618_494_816e-1, -9.856_115_115_452_684e-1, -9.647_622_555_875_064e-1, -9.349_060_759_377_397e-1,
    -8.963_211_557_660_521e-1, -8.493_676_137_325_7e-1, -7.944_837_959_679_424e-1, -7.321_821_187_402_897e-1,
    -6.630_442_669_302_152e-1, -5.877_157_572_407_623e-1, -5.068_999_089_322_294e-1, -4.213_512_761_306_353e-1,
    -3.318_686_022_821_277e-1, -2.392_873_622_521_371e-1, -1.444_719_615_827_965e-1, -4.830_766_568_773_832e-2,
     4.830_766_568_773_832e-2,  1.444_719_615_827_965e-1,  2.392_873_622_521_371e-1,  3.318_686_022_821_277e-1,
     4.213_512_761_306_353e-1,  5.068_999_089_322_294e-1,  5.877_157_572_407_623e-1,  6.630_442_669_302_152e-1,
     7.321_821_187_402_897e-1,  7.944_837_959_679_424e-1,  8.493_676_137_325_7e-1,  8.963_211_557_660_521e-1,
     9.349_060_759_377_397e-1,  9.647_622_555_875_064e-1,  9.856_115_115_452_684e-1,  9.972_638_618_494_816e-1,
];

/// Exact 32-point Gauss-Legendre weights on `[-1, 1]` (`numpy.polynomial.legendre.leggauss(32)`).
#[rustfmt::skip]
const GL32_WEIGHTS: [f64; 32] = [
    7.018_610_009_470_506e-3, 1.627_439_473_090_574e-2, 2.539_206_530_926_202e-2, 3.427_386_291_302_176e-2,
    4.283_589_802_222_684e-2, 5.099_805_926_237_609e-2, 5.868_409_347_853_557e-2, 6.582_222_277_636_168e-2,
    7.234_579_410_884_834e-2, 7.819_389_578_707_023e-2, 8.331_192_422_694_671e-2, 8.765_209_300_440_378e-2,
    9.117_387_869_576_378e-2, 9.384_439_908_080_451e-2, 9.563_872_007_927_471e-2, 9.654_008_851_472_766e-2,
    9.654_008_851_472_766e-2, 9.563_872_007_927_471e-2, 9.384_439_908_080_451e-2, 9.117_387_869_576_378e-2,
    8.765_209_300_440_378e-2, 8.331_192_422_694_671e-2, 7.819_389_578_707_023e-2, 7.234_579_410_884_834e-2,
    6.582_222_277_636_168e-2, 5.868_409_347_853_557e-2, 5.099_805_926_237_609e-2, 4.283_589_802_222_684e-2,
    3.427_386_291_302_176e-2, 2.539_206_530_926_202e-2, 1.627_439_473_090_574e-2, 7.018_610_009_470_506e-3,
];

/// Full IEEE-754 double-precision complementary error function `erfc(x)` using W. J. Cody's
/// Chebyshev rational approximations (max relative error `< 1e-15` across all `f64`).
#[allow(clippy::excessive_precision)]
fn erfc_cody(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc_cody(-x);
    }
    if x == 0.0 {
        return 1.0;
    }
    if x > 26.55 {
        return 0.0;
    }
    if x <= 0.46875 {
        // Compute erf(x) directly, then 1 - erf(x).
        const A: [f64; 5] = [
            3.161_123_743_870_565_60e0,
            1.138_641_541_510_501_56e2,
            3.774_852_376_853_020_21e2,
            3.209_377_589_138_469_47e3,
            1.857_777_061_846_031_53e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_09e1,
            2.440_246_379_344_441_73e2,
            1.282_616_526_077_372_28e3,
            2.844_236_833_439_170_62e3,
        ];
        let ysq = x * x;
        let mut xnum = A[4] * ysq;
        let mut xden = ysq;
        for i in 0..3 {
            xnum = (xnum + A[i]) * ysq;
            xden = (xden + B[i]) * ysq;
        }
        let erf_val = x * (xnum + A[3]) / (xden + B[3]);
        return 1.0 - erf_val;
    }
    if x <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_89e-1,
            8.883_149_794_388_375_94e0,
            6.611_919_063_714_162_95e1,
            2.986_351_381_974_001_31e2,
            8.819_522_212_417_690_90e2,
            1.712_047_612_634_070_58e3,
            2.051_078_377_826_071_47e3,
            1.230_339_354_797_997_25e3,
            2.153_115_354_744_038_46e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_47e1,
            1.176_939_508_913_124_99e2,
            5.371_811_018_620_098_58e2,
            1.621_389_574_566_690_19e3,
            3.290_799_235_733_459_63e3,
            4.362_619_090_143_247_16e3,
            3.439_367_674_143_721_64e3,
            1.230_339_354_803_749_42e3,
        ];
        let mut xnum = C[8] * x;
        let mut xden = x;
        for i in 0..7 {
            xnum = (xnum + C[i]) * x;
            xden = (xden + D[i]) * x;
        }
        let result = (xnum + C[7]) / (xden + D[7]);
        let ysq = (x * 16.0).floor() / 16.0;
        let del = (x - ysq) * (x + ysq);
        return (-ysq * ysq).exp() * (-del).exp() * result;
    }

    const P: [f64; 6] = [
        3.053_266_349_612_323_44e-1,
        3.603_448_999_498_044_39e-1,
        1.257_817_261_112_292_46e-1,
        1.608_378_514_874_227_66e-2,
        6.587_491_615_298_378_03e-4,
        1.631_538_713_730_209_78e-2,
    ];
    const Q: [f64; 5] = [
        2.568_520_192_289_822_42e0,
        1.872_952_849_923_460_47e0,
        5.279_051_029_514_284_12e-1,
        6.051_834_131_244_131_91e-2,
        2.335_204_976_268_691_85e-3,
    ];
    const FRAC_1_SQRT_PI: f64 = 0.564_189_583_547_756_286_95;
    let ysq = 1.0 / (x * x);
    let mut xnum = P[5] * ysq;
    let mut xden = ysq;
    for i in 0..4 {
        xnum = (xnum + P[i]) * ysq;
        xden = (xden + Q[i]) * ysq;
    }
    let result = ysq * (xnum + P[4]) / (xden + Q[4]);
    let result = (FRAC_1_SQRT_PI - result) / x;
    let ysq_split = (x * 16.0).floor() / 16.0;
    let del = (x - ysq_split) * (x + ysq_split);
    (-ysq_split * ysq_split).exp() * (-del).exp() * result
}

/// Standard normal CDF `Phi(z)` accurate to `< 1e-15` across all `f64`.
#[must_use]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_cody(-z * FRAC_1_SQRT_2)
}

/// Standard normal quantile `Phi^-1(p)` via Acklam's rational approximation followed by
/// one Halley refinement step using `erfc_cody`, matching `scipy.stats.norm.ppf` to `< 1e-14`.
#[must_use]
#[allow(clippy::excessive_precision)]
pub fn normal_inv_cdf(p: f64) -> f64 {
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Single Halley refinement step boosts Acklam (1e-9) to full f64 precision (~1e-15).
    let err = 0.5 * erfc_cody(-x * FRAC_1_SQRT_2) - p;
    let pdf = (-0.5 * x * x).exp() / (SQRT_2 * PI.sqrt());
    if pdf > 0.0 {
        let u = err / pdf;
        let denom = 1.0 - 0.5 * x * u;
        if denom.abs() > 1e-12 {
            x -= u / denom;
        }
    }
    x
}

/// Compute `P(Z1 <= Phi^-1(p1), Z2 <= Phi^-1(p2))` for standard bivariate normal with correlation `rho`.
///
/// Uses Plackett's identity integrated via 32-point Gauss-Legendre quadrature for exact,
/// deterministic evaluation with zero Monte Carlo variance.
pub fn bivariate_normal_joint_prob(p1: f64, p2: f64, rho: f64) -> Result<f64, EngineError> {
    if !p1.is_finite() || !p2.is_finite() || !rho.is_finite() {
        return Err(EngineError::InvalidInput(format!(
            "p1, p2, and rho must all be finite, got ({p1}, {p2}, {rho})"
        )));
    }
    if !(-MAX_ABS_RHO..=MAX_ABS_RHO).contains(&rho) {
        return Err(EngineError::out_of_range(
            "rho",
            rho,
            -MAX_ABS_RHO,
            MAX_ABS_RHO,
        ));
    }
    if p1 <= 0.0 || p2 <= 0.0 {
        return Ok(0.0);
    }
    if p1 >= 1.0 || p2 >= 1.0 {
        return Ok((if p1 >= 1.0 { p2 } else { p1 }).clamp(0.0, 1.0));
    }
    if rho == 0.0 {
        return Ok(p1 * p2);
    }

    let a = normal_inv_cdf(p1);
    let b = normal_inv_cdf(p2);
    if !a.is_finite() || !b.is_finite() {
        if a < 0.0 || b < 0.0 {
            return Ok(0.0);
        }
        return Ok(if !a.is_finite() { p2 } else { p1 });
    }

    let two_pi = 2.0 * PI;
    let mut sum = 0.0;
    for i in 0..32 {
        let r = 0.5 * rho * (GL32_NODES[i] + 1.0);
        let one_minus_r2 = 1.0 - r * r;
        let exponent = -(a * a - 2.0 * r * a * b + b * b) / (2.0 * one_minus_r2);
        let integrand = exponent.exp() / (two_pi * one_minus_r2.sqrt());
        sum += GL32_WEIGHTS[i] * integrand;
    }
    let integral = 0.5 * rho * sum;
    let lo = (p1 + p2 - 1.0).max(0.0);
    let hi = p1.min(p2);
    Ok((p1 * p2 + integral).clamp(lo, hi))
}
