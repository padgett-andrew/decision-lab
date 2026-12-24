#!/usr/bin/env node
/**
 * End-to-end runtime smoke tests for `@apadgett/decision-engine` v2.0.0 across:
 *   1. Node 24 (`dist/studies/node.js`, `dist/planning/node.js`, `dist/node.js`)
 *   2. Browser/Vite ESM instantiation (`dist/studies/browser.js`, `dist/planning/browser.js`)
 *   3. Real Cloudflare Workers `workerd` runtime via Miniflare (`dist/studies/workerd.js`,
 *      `dist/planning/workerd.js`) using static ES `.wasm` module bindings!
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PKG_DIR = path.join(REPO_ROOT, "packages", "decision-engine");
const DIST_DIR = path.join(PKG_DIR, "dist");

const BASE_SPIA_PARAMS = {
  purchaseAge: 65,
  sex: "unisex",
  traditionalBalance: 300_000,
  taxableBalance: 150_000,
  rothBalance: 50_000,
  targetAnnualSpending: 52_000,
  ssAnnualReal: 28_000,
  ssStartAge: 65,
  realRate: 0.02,
  inflationRate: 0.0225,
  insurerLoad: 0.05,
  colaMode: "real_cpi",
  periodCertainYears: 0,
  healthMultiplier: 0.72,
  riskAversion: 3.0,
  bequestStrength: 0.6,
  ltcShockProb: 0.56,
  ltcShockCost: 125_000,
  planningAge: 95,
  marginalTaxRate: 0.22,
  embeddedGainShare: 0.4,
};

const SAMPLE_NFL_MODEL = {
  standardDomeAirDensity: 1.199,
  seasonCenter: 5.0,
  kickBeta: [1.15, -0.105, -0.055, 0.04, -0.12, -0.25, -0.18, -0.045, -0.015, -0.1],
  kickCovFixed: Array.from({ length: 10 }, (_, i) =>
    Array.from({ length: 10 }, (__, j) => (i === j ? 0.0005 : 0))
  ),
  wpBeta: [0.0, 5.5, 0.35, 0.25, 0.65, -0.35, -0.22, 0.18, 0.14, 0.12, 0.3, 0.15, -0.04],
  closeFinishBeta: [2.4, -0.22, 0.55, -2.1, 0.1],
  lateToValueWp: 0.028,
  convBeta: [1.6, -0.18, -0.85, -0.3, 0.15],
  puntLookup: {
    36: { oppYl100Quantiles: [78, 83, 88, 92, 95], medianOppOwn: 12, tbPct: 12.5 },
    41: { oppYl100Quantiles: [75, 80, 85, 90, 93], medianOppOwn: 15, tbPct: 10.0 },
  },
};

const SAMPLE_NFL_STATE = {
  kickDistance: 54,
  yardline100: 36,
  isOutdoor: true,
  tempF: 18,
  windMph: 16,
  windAngleDeg: 90,
  elevationFt: 640,
  hasPrecip: true,
  scoreDiff: -2,
  gsr: 620,
  spread: -1.5,
  totalLine: 43.5,
  timeoutsBefore: 2,
  defteamTimeouts: 3,
  burnedTimeout: false,
  ydstogo: 4,
};

const SAMPLE_SCREENING_PARAMS = {
  prevalence: 0.02,
  sensitivity: 0.88,
  specificity: 0.92,
  fpCost: 200,
  harmRatio: 15,
  testCost: 15,
  confirmSensitivity: 0.94,
  confirmSpecificity: 0.985,
  confirmTestCost: 80,
  correlation: 0.35,
  twoStageEnabled: true,
};

async function runNodeStudiesSmoke() {
  const studies = await import(pathToFileURL(path.join(DIST_DIR, "studies", "node.js")).href);
  assert.equal(studies.isDecisionEngineReady(), false);
  await studies.initDecisionEngine();
  assert.equal(studies.isDecisionEngineReady(), true);

  // Study 03 SPIA + zero-wealth guard + batch sparklines
  const spiaEval = studies.evaluateSpia(BASE_SPIA_PARAMS, undefined, true);
  assert.equal(spiaEval.strategies.length, 5);
  assert.ok(spiaEval.optimal.optimalAnnuityShare > 0.2);

  const zeroEval = studies.evaluateSpia({
    ...BASE_SPIA_PARAMS,
    traditionalBalance: 0,
    taxableBalance: 0,
    rothBalance: 0,
  });
  assert.equal(zeroEval.totalWealth, 0);
  assert.equal(zeroEval.optimal.optimalAnnuityShare, 0);

  const batch = studies.evaluateQuickAnnuityDollarsBatch([
    BASE_SPIA_PARAMS,
    { ...BASE_SPIA_PARAMS, healthMultiplier: 1.5 },
  ]);
  assert.ok(batch instanceof Float64Array && batch.length === 2);
  assert.ok((batch[0] ?? 0) > 0 && batch[1] === 0);

  // Study 01 NFL 4th-Down
  const rho = studies.computeNflAirDensity({ tempF: 10, elevationFt: 640, isOutdoor: true });
  assert.ok(Math.abs(rho - 1.3211215101289224) < 1e-12);

  const nflEval = studies.evaluateNflFourthDown({
    model: SAMPLE_NFL_MODEL,
    state: SAMPLE_NFL_STATE,
    kicker: { thetaMean: 0.15, thetaSd: 0.12 },
  });
  assert.ok(nflEval.weatherPenalty > 2.0);
  assert.ok(nflEval.timeoutCostPct > 0);

  const nflCurve = studies.evaluateNflEwpaCurve({
    model: SAMPLE_NFL_MODEL,
    state: SAMPLE_NFL_STATE,
    kicker: { thetaMean: 0, thetaSd: 0 },
    distances: [45, 50, 55, 60],
  });
  assert.equal(nflCurve.length, 4);
  assert.ok((nflCurve[0]?.ewpaMean ?? 0) > (nflCurve[3]?.ewpaMean ?? 0));

  // Study 02 Screening + 32-pt Gauss-Legendre Plackett copula (< 1e-12 parity)
  const bvn = studies.bivariateNormalJointProb(0.85, 0.9, 0.35);
  assert.ok(Math.abs(bvn - 0.7827735714954102) < 1e-12);

  const scEval = studies.evaluateScreening(SAMPLE_SCREENING_PARAMS);
  assert.equal(scEval.optimalRegime, "two_stage_confirm");
  assert.equal(scEval.regimeIntervals.length, 4);
  assert.ok(Math.abs(scEval.lossesPerCase.twoStageConfirm - 33.23236323642944) < 1e-11);

  const scCurve = studies.buildScreeningPrevalenceCurve({
    params: SAMPLE_SCREENING_PARAMS,
    nPoints: 35,
  });
  assert.equal(scCurve.length, 35);
  console.log("  [OK] Node 24 ./studies smoke test passed (Study 01 NFL + Study 02 Screening + Study 03 SPIA)");
}

async function runNodePlanningAndRootSmoke() {
  const planning = await import(pathToFileURL(path.join(DIST_DIR, "planning", "node.js")).href);
  await planning.initDecisionEngine();
  assert.equal(planning.isDecisionEngineReady(), true);

  // 51 state tax jurisdictions
  const states = planning.listStateTaxSchedules();
  assert.equal(states.length, 51);
  assert.ok(states.some((s) => s.code === "MN" && s.regime === "progressive"));

  // Canonical 98-year 1928-2025 historical returns + blend + weight inference
  const histRows = planning.getHistoricalAnnualReturns();
  assert.equal(histRows.length, 98);
  assert.equal(histRows[0]?.year, 1928);
  assert.equal(histRows[97]?.year, 2025);
  const weights = planning.inferHistoricalWeightsFromReturn(5.5);
  assert.ok(weights.equityWeight > 0 && weights.equityWeight <= 1);
  const blended1928 = planning.blendHistoricalYearReturn({ row: histRows[0], weights });
  assert.ok(Number.isFinite(blended1928));
  const series98 = planning.computePortfolioHistoricalReturns(weights);
  assert.equal(series98.length, 98);
  const stats = planning.computeHistoricalStats(series98);
  assert.ok(stats.geometricMeanPct > 0);

  // Couples SPIA (v2.0 canonical nested shape)
  const couples = planning.evaluateSpiaCouples({
    primary: { ...BASE_SPIA_PARAMS, taxConfig: { filingStatus: "mfj", stateCode: "MN" } },
    partner: { age: 63, sex: "female", healthMultiplier: 0.75, survivorPct: 0.75 },
    fundingOrder: "optimal",
  });
  assert.equal(couples.isJoint, true);

  // Social Security Lab
  const ss = planning.evaluateSocialSecurityLab({
    currentAge: 60,
    primaryClaimAge: 70,
    primaryPiaMonthly: 3200,
    primaryHealthMultiplier: 0.8,
    filingStatus: "single",
  });
  assert.equal(ss.optimalPrimaryAge, 70);

  // Roth Conversion Lab
  const roth = planning.evaluateRothConversionLab({
    currentAge: 62,
    retirementAge: 62,
    balances: { traditional: 900_000, taxable: 200_000, roth: 50_000 },
    annualRetirementSpend: 70_000,
    targetBracketRatePct: 22,
    startAge: 62,
    endAge: 70,
    taxConfig: { filingStatus: "single", regimeMode: "progressive", stateCode: "MN" },
  });
  assert.equal(roth.bracketSweep.length, 5);

  // Monte Carlo + Retire Age + Bucket Projection + Joint Optimizer
  const mcBase = {
    currentInvestedAssets: 1_400_000,
    currentAge: 56,
    targetRetirementAge: 62,
    lifeExpectancyAge: 92,
    monthlySavingsContribution: 2_500,
    annualRetirementSpend: 80_000,
    socialSecurityMonthlyEst: 2_800,
    socialSecurityStartAge: 67,
    expectedRealReturnPct: 5.5,
    returnVolatilityPct: 12.0,
    safeWithdrawalRatePct: 4.0,
    returnModel: "block_bootstrap",
    withdrawalStrategy: "guardrails",
    taxConfig: { filingStatus: "single", regimeMode: "progressive", stateCode: "MN" },
    skipSensitivity: true,
    simulations: 150,
  };
  const mc = planning.runMonteCarloRetirement(mcBase);
  assert.ok(mc.successRatePct >= 0 && mc.successRatePct <= 100);

  const retire = planning.solveRetirementAge({
    monteCarloBase: mcBase,
    minAge: 58,
    maxAge: 66,
    simulations: 100,
  });
  assert.equal(retire.curve.length, 9);

  const buckets = planning.projectPreRetirementBuckets({
    currentAge: 45,
    targetAge: 60,
    balances: { traditional: 300_000, taxable: 150_000, roth: 50_000 },
    annualPreTaxContribution: 20_000,
    annualRothContribution: 7_000,
    annualTaxableContribution: 10_000,
    expectedRealReturnPct: 5.5,
    returnVolatilityPct: 12.0,
    simulations: 100,
  });
  assert.equal(buckets.targetAge, 60);
  assert.ok(buckets.p50.traditional > 300_000);

  const opt = planning.optimizeJointStrategy({
    monteCarloBase: mcBase,
    goal: "balanced",
    primaryPiaMonthly: 2_800,
    simulations: 100,
  });
  assert.ok(opt.rankedCandidates.length >= 1);

  // Root unified entrypoint shares the initialized planningRuntime seamlessly
  const root = await import(pathToFileURL(path.join(DIST_DIR, "node.js")).href);
  await root.initDecisionEngine();
  assert.equal(root.isDecisionEngineReady(), true);
  assert.ok(Math.abs(root.bivariateNormalJointProb(0.85, 0.9, 0.35) - 0.7827735714954102) < 1e-12);
  assert.equal(root.listStateTaxSchedules().length, 51);
  console.log("  [OK] Node 24 ./planning & root smoke tests passed (15 planning + 18 study exports)");
}

async function runBrowserInstantiationSmoke() {
  const studiesBrowser = await import(
    pathToFileURL(path.join(DIST_DIR, "studies", "browser.js")).href
  );
  const studiesWasmBytes = fs.readFileSync(
    path.join(DIST_DIR, "wasm-studies", "decision_engine_wasm_bg.wasm")
  );
  const studiesModule = new WebAssembly.Module(studiesWasmBytes);
  await studiesBrowser.initDecisionEngine(studiesModule);
  assert.equal(studiesBrowser.isDecisionEngineReady(), true);
  assert.ok(
    Math.abs(studiesBrowser.bivariateNormalJointProb(0.85, 0.9, 0.35) - 0.7827735714954102) < 1e-12
  );
  console.log("  [OK] Browser ESM WebAssembly.Module init smoke test passed");
}

function collectDistModules(dir, prefix = "", out = {}) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const abs = path.join(dir, entry.name);
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    if (entry.isDirectory()) {
      collectDistModules(abs, rel, out);
    } else if (entry.name.endsWith(".js")) {
      out[rel] = { type: "esm", contents: fs.readFileSync(abs, "utf8") };
    } else if (entry.name.endsWith(".wasm")) {
      const buf = fs.readFileSync(abs);
      out[rel] = {
        type: "wasm",
        contents: new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength),
      };
    }
  }
  return out;
}

async function runWorkerdMiniflareSmoke() {
  const pkgRequire = createRequire(path.join(PKG_DIR, "package.json"));
  const { Miniflare } = pkgRequire("miniflare");

  const workerEntry = `
    import * as studies from "./studies/workerd.js";
    import * as planning from "./planning/workerd.js";

    export default {
      async fetch(request) {
        const url = new URL(request.url);
        if (url.pathname === "/studies") {
          await studies.initDecisionEngine();
          const bvn = studies.bivariateNormalJointProb(0.85, 0.9, 0.35);
          const rho = studies.computeNflAirDensity({ tempF: 10, elevationFt: 640, isOutdoor: true });
          const spia = studies.evaluateSpia(${JSON.stringify(BASE_SPIA_PARAMS)});
          return Response.json({ bvn, rho, optShare: spia.optimal.optimalAnnuityShare });
        }
        if (url.pathname === "/planning") {
          await planning.initDecisionEngine();
          const states = planning.listStateTaxSchedules();
          const hist = planning.getHistoricalAnnualReturns();
          const ss = planning.evaluateSocialSecurityLab({
            currentAge: 62,
            primaryClaimAge: 70,
            primaryPiaMonthly: 3000,
            primaryHealthMultiplier: 0.8,
          });
          return Response.json({
            stateCount: states.length,
            histYears: hist.length,
            optimalSsAge: ss.optimalPrimaryAge,
          });
        }
        return new Response("not found", { status: 404 });
      },
    };
  `;

  const modules = collectDistModules(DIST_DIR);
  modules["_workerd-smoke.mjs"] = { type: "esm", contents: workerEntry };

  const mf = new Miniflare({
    workers: [
      {
        config: {
          name: "decision-engine-smoke",
          compatibilityDate: "2026-03-01",
          manifest: {
            mainModule: "_workerd-smoke.mjs",
            modules,
          },
        },
      },
    ],
  });

  try {
    const studiesRes = await mf.dispatchFetch("http://localhost/studies");
    assert.equal(studiesRes.status, 200);
    const studiesJson = await studiesRes.json();
    assert.ok(Math.abs(studiesJson.bvn - 0.7827735714954102) < 1e-12);
    assert.ok(Math.abs(studiesJson.rho - 1.3211215101289224) < 1e-12);
    assert.ok(studiesJson.optShare > 0.2);

    const planningRes = await mf.dispatchFetch("http://localhost/planning");
    assert.equal(planningRes.status, 200);
    const planningJson = await planningRes.json();
    assert.equal(planningJson.stateCount, 51);
    assert.equal(planningJson.histYears, 98);
    assert.equal(planningJson.optimalSsAge, 70);
    console.log("  [OK] Real Cloudflare workerd (Miniflare) smoke test passed for BOTH ./studies and ./planning!");
  } finally {
    await mf.dispose();
  }
}

async function main() {
  console.log("Running @apadgett/decision-engine v2.0.0 multi-runtime smoke tests...");
  await runNodeStudiesSmoke();
  await runNodePlanningAndRootSmoke();
  await runBrowserInstantiationSmoke();
  await runWorkerdMiniflareSmoke();
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
