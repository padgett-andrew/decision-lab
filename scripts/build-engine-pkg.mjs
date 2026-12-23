#!/usr/bin/env node
/**
 * Zero-dependency build, optimization, all-27-export Node smoke test, and orphan-tag
 * release staging script for `@apadgett/decision-engine` (workerd, Node 22/24, browser).
 *
 * Usage:
 *   node scripts/build-engine-pkg.mjs
 *   node scripts/build-engine-pkg.mjs --skip-cargo
 *   node scripts/build-engine-pkg.mjs --stage-release <dir> --version 1.1.0
 */

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { gzipSync } from "node:zlib";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PKG_DIR = path.join(REPO_ROOT, "packages", "decision-engine");
const DIST_DIR = path.join(PKG_DIR, "dist");
const WASM_OUT_DIR = path.join(DIST_DIR, "wasm");
const RELEASE_WASM = path.join(
  REPO_ROOT,
  "target",
  "wasm32-unknown-unknown",
  "release",
  "decision_engine_wasm.wasm"
);

const WASM_OPT_FLAGS = [
  "-Oz",
  "--enable-bulk-memory",
  "--enable-nontrapping-float-to-int",
  "--enable-sign-ext",
  "--enable-reference-types",
];

const EXPECTED_WASM_EXPORTS = [
  "init_panic_hook",
  "engine_version",
  "get_default_mortality_anchors",
  "compute_annual_qx",
  "compute_survival_curve",
  "compute_joint_survival_curve",
  "compute_joint_annuity_pv_factor",
  "evaluate_spia",
  "evaluate_spia_couples",
  "evaluate_quick_annuity_dollars",
  "evaluate_quick_annuity_dollars_batch",
  "price_spia",
  "evaluate_early_retirement_bridge",
  "evaluate_social_security_lab",
  "evaluate_social_security_bridge",
  "ss_benefit_factor",
  "infer_pia_from_benefit",
  "compute_annual_tax",
  "list_state_tax_schedules",
  "evaluate_roth_conversion_lab",
  "run_monte_carlo_retirement",
  "solve_retirement_age",
  "project_pre_retirement_buckets",
  "compute_portfolio_historical_returns",
  "compute_historical_stats",
  "evaluate_guyton_klinger_year",
  "optimize_joint_strategy",
];

function parseArgs(argv) {
  const opts = { skipCargo: false, stageReleaseDir: null, releaseVersion: null };
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "--skip-cargo") {
      opts.skipCargo = true;
    } else if (arg === "--stage-release") {
      const next = argv[++i];
      if (!next) throw new Error("--stage-release requires a directory path");
      opts.stageReleaseDir = path.resolve(next);
    } else if (arg === "--version") {
      const next = argv[++i];
      if (!next || !/^\d+\.\d+\.\d+$/.test(next)) {
        throw new Error(`--version requires semver X.Y.Z, got "${next ?? ""}"`);
      }
      opts.releaseVersion = next;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return opts;
}

function run(cmd, args, cwd = REPO_ROOT) {
  console.log(`$ ${cmd} ${args.join(" ")}`);
  execFileSync(cmd, args, { cwd, stdio: "inherit" });
}

function commandExists(cmd) {
  return spawnSync(cmd, ["--version"], { stdio: "ignore" }).status === 0;
}

function resolveTsc() {
  const envBin = process.env.TSC_BIN?.trim();
  if (envBin) return { cmd: envBin, prefix: [] };

  const candidates = [
    path.join(PKG_DIR, "node_modules", ".bin", "tsc"),
    path.join(REPO_ROOT, "node_modules", ".bin", "tsc"),
    path.resolve(REPO_ROOT, "..", "apadgett-com", "node_modules", ".bin", "tsc"),
    path.resolve(REPO_ROOT, "..", "personal-finance", "node_modules", ".bin", "tsc"),
  ];
  for (const bin of candidates) {
    if (fs.existsSync(bin)) return { cmd: bin, prefix: [] };
  }
  if (commandExists("tsc")) return { cmd: "tsc", prefix: [] };
  return { cmd: "npx", prefix: ["--yes", "-p", "typescript@5.8.3", "tsc"] };
}

function buildWasm(skipCargo) {
  if (!skipCargo) {
    run("cargo", [
      "build",
      "-p",
      "decision-engine-wasm",
      "--target",
      "wasm32-unknown-unknown",
      "--release",
    ]);
  }
  if (!fs.existsSync(RELEASE_WASM)) {
    throw new Error(`Expected compiled WASM binary missing at ${RELEASE_WASM}`);
  }

  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  fs.mkdirSync(WASM_OUT_DIR, { recursive: true });

  run("wasm-bindgen", ["--target", "web", "--out-dir", WASM_OUT_DIR, RELEASE_WASM]);

  const generatedGitignore = path.join(WASM_OUT_DIR, ".gitignore");
  if (fs.existsSync(generatedGitignore)) fs.unlinkSync(generatedGitignore);

  fs.writeFileSync(
    path.join(WASM_OUT_DIR, "decision_engine_wasm_bg.wasm.d.ts"),
    "declare const wasmModule: WebAssembly.Module;\nexport default wasmModule;\n",
    "utf8"
  );

  const wasmFile = path.join(WASM_OUT_DIR, "decision_engine_wasm_bg.wasm");
  const sizeBefore = fs.statSync(wasmFile).size;
  run("wasm-opt", [...WASM_OPT_FLAGS, "-o", wasmFile, wasmFile]);
  const optimizedBytes = fs.readFileSync(wasmFile);
  const gzippedBytes = gzipSync(optimizedBytes, { level: 9 });
  console.log(
    `[wasm-opt] ${(sizeBefore / 1024).toFixed(1)} KB -> ${(optimizedBytes.length / 1024).toFixed(1)} KB raw (${(gzippedBytes.length / 1024).toFixed(1)} KB gzip)`
  );
  return { rawBytes: optimizedBytes.length, gzipBytes: gzippedBytes.length };
}

function compileTypeScript() {
  const tsc = resolveTsc();
  run(tsc.cmd, [...tsc.prefix, "-p", path.join(PKG_DIR, "tsconfig.json")]);
}

function verifyPackageArtifacts() {
  const required = [
    "workerd.js",
    "node.js",
    "browser.js",
    "common.js",
    "index.js",
    "index.d.ts",
    "types.d.ts",
    "types-spia.d.ts",
    "types-planning.d.ts",
    path.join("wasm", "decision_engine_wasm.js"),
    path.join("wasm", "decision_engine_wasm_bg.wasm"),
  ];
  for (const rel of required) {
    assert.ok(fs.existsSync(path.join(DIST_DIR, rel)), `Missing build artifact: dist/${rel}`);
  }

  const pkg = JSON.parse(fs.readFileSync(path.join(PKG_DIR, "package.json"), "utf8"));
  assert.equal(pkg.name, "@apadgett/decision-engine");
  assert.equal(pkg.type, "module");
  assert.equal(pkg.sideEffects, false);
  assert.equal(pkg.dependencies, undefined, "Package must have zero runtime dependencies");
  assert.equal(pkg.scripts?.prepare, undefined, "Package must not define a prepare script");
  assert.equal(pkg.scripts?.postinstall, undefined, "Package must not define a postinstall script");
  assert.deepEqual(Object.keys(pkg.exports["."]), [
    "types",
    "workerd",
    "node",
    "browser",
    "default",
  ]);

  const workerdJs = fs.readFileSync(path.join(DIST_DIR, "workerd.js"), "utf8");
  assert.match(
    workerdJs,
    /import\s+\w+\s+from\s+["']\.\/wasm\/decision_engine_wasm_bg\.wasm["']/,
    "dist/workerd.js must statically import ./wasm/decision_engine_wasm_bg.wasm"
  );
  assert.ok(!workerdJs.includes("node:fs"), "dist/workerd.js must not import node:fs");
  assert.ok(!workerdJs.includes("fetch("), "dist/workerd.js must not call fetch()");

  const browserJs = fs.readFileSync(path.join(DIST_DIR, "browser.js"), "utf8");
  assert.ok(
    browserJs.includes('new URL("./wasm/decision_engine_wasm_bg.wasm", import.meta.url)'),
    "dist/browser.js must resolve WASM URL via import.meta.url"
  );
  assert.ok(!browserJs.includes("node:fs"), "dist/browser.js must not import node:fs");

  const nodeJs = fs.readFileSync(path.join(DIST_DIR, "node.js"), "utf8");
  assert.ok(nodeJs.includes("node:fs"), "dist/node.js must load WASM synchronously via node:fs");

  const indexDts = fs.readFileSync(path.join(DIST_DIR, "index.d.ts"), "utf8");
  assert.ok(!indexDts.includes("node:fs"), "dist/index.d.ts must not reference node:fs");
  assert.ok(!indexDts.includes("declare module"), "dist/index.d.ts must not leak ambient modules");

  const wasmGlue = fs.readFileSync(path.join(WASM_OUT_DIR, "decision_engine_wasm.js"), "utf8");
  for (const sym of EXPECTED_WASM_EXPORTS) {
    assert.ok(
      wasmGlue.includes(`export function ${sym}(`),
      `Missing expected wasm-bindgen export "${sym}" in dist/wasm/decision_engine_wasm.js`
    );
  }
}

function smokeTestMortality(mod) {
  assert.equal(mod.isDecisionEngineReady(), true);
  const version = mod.engineVersion();
  assert.match(version, /^\d+\.\d+\.\d+/);

  const anchors = mod.getDefaultMortalityAnchors();
  assert.equal(anchors.terminal_age, 115);
  assert.equal(anchors.anchor_ages.length, 16);
  assert.deepEqual(anchors, mod.DEFAULT_MORTALITY_ANCHORS);

  const q65 = mod.computeAnnualQx({ age: 65, sex: "male", basis: "general_pop", healthMultiplier: 1 });
  assert.ok(Math.abs(q65 - 0.016455) < 1e-9, `Unexpected q_65 male: ${q65}`);

  const curve = mod.survivalCurve(65, "unisex", "general_pop", 0.72);
  assert.equal(curve.purchaseAge, 65);
  assert.ok(curve.lifeExpectancy > 20 && curve.lifeExpectancy < 30);

  const joint = mod.computeJointSurvivalCurve({
    primaryAge: 65,
    primarySex: "male",
    primaryHealthMultiplier: 0.8,
    partnerAge: 63,
    partnerSex: "female",
    partnerHealthMultiplier: 0.8,
    basis: "general_pop",
  });
  assert.ok(joint.lastSurvivorLifeExpectancy > joint.firstToDieLifeExpectancy);

  const pvJoint = mod.computeJointAnnuityPvFactor({
    primaryAge: 65,
    primarySex: "male",
    partnerAge: 63,
    partnerSex: "female",
    basis: "annuitant",
    survivorPct: 0.75,
    realRate: 0.02,
    inflationRate: 0.0225,
    colaMode: "real_cpi",
    periodCertainYears: 0,
  });
  assert.ok(Number.isFinite(pvJoint) && pvJoint > 15 && pvJoint < 30);
  return { version, q65, lifeExpectancy: curve.lifeExpectancy, pvJoint };
}

function smokeTestSpia(mod) {
  const baseline = {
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
  assert.equal(mod.totalWealth(baseline), 500_000);

  const pricing = mod.priceSpia(baseline);
  assert.ok(pricing.marketPayoutRate > 0.04 && pricing.taxableUpfrontRate > 0.05);
  assert.ok(pricing.afterTaxBreakevenPvAge !== null && pricing.afterTaxBreakevenPvAge > 75);

  const ev = mod.evaluateSpia(baseline, undefined, true);
  assert.equal(ev.totalWealth, 500_000);
  assert.equal(ev.strategies.length, 5);
  assert.ok(ev.optimal.optimalAnnuityShare > 0.2 && ev.optimal.baseReserveShare >= 0);

  const zeroEv = mod.evaluateSpia({
    ...baseline,
    traditionalBalance: 0,
    taxableBalance: 0,
    rothBalance: 0,
  });
  assert.equal(zeroEv.totalWealth, 0);
  assert.equal(zeroEv.optimal.optimalAnnuityShare, 0);
  assert.equal(zeroEv.earlyBridge, null);

  const quickOne = mod.evaluateQuickAnnuityDollars(baseline);
  const batch = mod.evaluateQuickAnnuityDollarsBatch([
    baseline,
    { ...baseline, traditionalBalance: 0, taxableBalance: 0, rothBalance: 0 },
  ]);
  assert.ok(batch instanceof Float64Array && batch.length === 2);
  assert.ok(Math.abs(batch[0] - quickOne) < 1e-6);
  assert.equal(batch[1], 0);

  const bridge50 = mod.evaluateEarlyRetirementBridge({
    ...baseline,
    purchaseAge: 50,
    ssStartAge: 70,
  });
  assert.ok(bridge50 !== null && bridge50.bridgeYears === 20 && bridge50.tipsBridgeCost > 0);
  assert.equal(mod.evaluateEarlyRetirementBridge(baseline), null);

  const couples = mod.evaluateSpiaCouples({
    ...baseline,
    partner: { age: 63, sex: "female", healthMultiplier: 0.75, ssAnnualReal: 20_000, ssStartAge: 67 },
    survivorPct: 0.75,
    fundingOrder: "optimal",
  });
  assert.equal(couples.isJoint, true);
  assert.equal(couples.survivorPct, 0.75);
  assert.ok(couples.incomeFloorSeries.length >= 25);
  return { optShare: ev.optimal.optimalAnnuityShare, couplesPayout: couples.pricing.marketPayoutRate };
}

function smokeTestSocialSecurityAndTax(mod) {
  assert.ok(Math.abs(mod.ssBenefitFactor(62) - 0.7) < 1e-9);
  assert.ok(Math.abs(mod.ssBenefitFactor(70) - 1.24) < 1e-9);
  assert.ok(Math.abs(mod.inferPiaFromBenefit(3_100, 70) - 2_500) < 1e-6);

  const bridge = mod.evaluateSocialSecurityBridge({ piaAnnualReal: 30_000, realRate: 0.02 });
  assert.equal(bridge.claiming_options.length, 3);
  assert.ok(bridge.mwr_delay_healthy > 1.0);

  const ssLab = mod.evaluateSocialSecurityLab({
    primaryAge: 60,
    primarySex: "male",
    primaryHealthMultiplier: 0.85,
    primaryPiaMonthly: 3_200,
    primaryClaimAge: 70,
    targetRetirementAge: 62,
    partner: { currentAge: 58, sex: "female", healthMultiplier: 0.8, piaMonthly: 1_900, claimAge: 67 },
  });
  assert.equal(ssLab.isCouple, true);
  assert.equal(ssLab.ageGrid.length, 16);
  assert.ok(ssLab.cumulativeSeries.length >= 30);
  assert.ok(ssLab.selectedExpectedPv > ssLab.baseline62ExpectedPv);

  const tax = mod.computeAnnualTax(
    { ordinaryIncome: 85_000, longTermCapitalGains: 20_000, socialSecurityGross: 36_000, primaryAge: 67, partnerAge: 65 },
    { filingStatus: "mfj", regimeMode: "progressive", stateCode: "MN" }
  );
  assert.ok(tax.totalTax > 0 && tax.taxableSs > 0 && tax.stateTax > 0 && tax.bracketHeadroom.length > 0);

  const stateList = mod.listStateTaxSchedules();
  assert.equal(stateList.length, 51, "Expected 50 states + DC from listStateTaxSchedules()");
  const mnSummary = stateList.find((s) => s.code === "MN");
  assert.ok(mnSummary && mnSummary.regime === "progressive" && mnSummary.topMarginalRate > 0.09);
  const txSummary = stateList.find((s) => s.code === "TX");
  assert.ok(txSummary && txSummary.regime === "none" && txSummary.topMarginalRate === 0);

  const roth = mod.evaluateRothConversionLab({
    currentAge: 60,
    partnerAge: 58,
    retirementAge: 60,
    planningAge: 95,
    balances: { traditional: 1_200_000, taxable: 350_000, roth: 150_000 },
    annualRetirementSpend: 95_000,
    expectedRealReturnPct: 5.0,
    targetBracketRatePct: 22,
    startAge: 60,
    endAge: 72,
    payTaxFromTaxable: true,
    avoidIrmaaCliff: true,
    primarySsAnnual: 38_000,
    primarySsStartAge: 70,
    partnerSsAnnual: 22_000,
    partnerSsStartAge: 67,
    taxConfig: { filingStatus: "mfj", regimeMode: "progressive", primaryBirthYear: 1966 },
  });
  assert.equal(roth.rmdStartAge, 75);
  assert.equal(roth.bracketSweep.length, 5);
  assert.ok(roth.schedule.length > 20 && roth.totalConverted > 0);
  return {
    ssOptimal: `${ssLab.optimalPrimaryAge}/${ssLab.optimalPartnerAge}`,
    rothTaxSaved: roth.lifetimeTaxSaved,
    statesCount: stateList.length,
  };
}

function smokeTestMonteCarloAndOptimizer(mod) {
  const hist = mod.computePortfolioHistoricalReturns({ equityWeight: 0.7, bondWeight: 0.3, cashWeight: 0 });
  assert.ok(hist instanceof Float64Array && hist.length === 98);
  const stats = mod.computeHistoricalStats(hist);
  assert.ok(stats.geometricMeanPct > 3 && stats.volatilityPct > 8);

  const gk = mod.evaluateGuytonKlingerYear({
    currentRealSpend: 80_000,
    baseAnnualSpend: 80_000,
    guaranteedIncome: 20_000,
    portfolioBalance: 1_000_000,
    initialWithdrawalRate: 0.04,
    previousYearRealReturn: -0.15,
    inflationRate: 0.03,
    yearsRemaining: 25,
  });
  assert.equal(gk.capitalPreservationCut, true);

  const mcBase = {
    currentInvestedAssets: 1_500_000,
    taxableInvestedAssets: 350_000,
    retirementPreTaxAssets: 950_000,
    retirementRothAssets: 200_000,
    currentAge: 55,
    partnerAge: 53,
    targetRetirementAge: 62,
    lifeExpectancyAge: 92,
    monthlySavingsContribution: 3_500,
    annualPreTaxContribution: 28_000,
    annualRothContribution: 10_000,
    annualTaxableContribution: 4_000,
    annualIncomeGross: 220_000,
    annualRetirementSpend: 95_000,
    socialSecurityMonthlyEst: 2_800,
    socialSecurityStartAge: 67,
    partnerSocialSecurityMonthlyEst: 1_800,
    partnerSocialSecurityStartAge: 67,
    expectedRealReturnPct: 5.5,
    returnVolatilityPct: 12.0,
    safeWithdrawalRatePct: 4.0,
    returnModel: "block_bootstrap",
    withdrawalStrategy: "guardrails",
    simulations: 200,
    seed: 20261118,
    skipSensitivity: true,
    taxConfig: { filingStatus: "mfj", regimeMode: "progressive", stateCode: "MN", primaryBirthYear: 1971 },
  };

  const mc = mod.runMonteCarloRetirement({
    ...mcBase,
    adoptedStrategies: {
      spia: {
        enabled: true,
        purchaseAge: 65,
        annuityShare: 0.15,
        survivorPct: 0.75,
        colaMode: "real_cpi",
        periodCertainYears: 0,
        insurerLoad: 0.05,
        fundingOrder: "optimal",
      },
      rothConversion: {
        enabled: true,
        targetBracketRatePct: 22,
        startAge: 62,
        endAge: 72,
        payTaxFromTaxable: true,
        avoidIrmaaCliff: true,
      },
    },
  });
  assert.equal(mc.taxMode, "progressive");
  assert.ok(mc.taxSummary && mc.taxSummary.medianTotalLifetimeTax >= 0);
  assert.ok(mc.spiaSummary && mc.spiaSummary.premiumPaid > 0);
  assert.ok(mc.guardrails && mc.series.length === 38);

  const retireRes = mod.solveRetirementAge({
    baseline: mcBase,
    minAge: 56,
    maxAge: 66,
    simulations: 100,
    computeLevers: true,
  });
  assert.equal(retireRes.curve.length, 11);
  assert.ok(retireRes.earliestAge90Pct !== null && retireRes.earliestAge90Pct >= 56);
  assert.ok(Number.isFinite(retireRes.levers.extraSavings500MoYearsEarlier));

  const proj = mod.projectPreRetirementBuckets({
    currentAge: 55,
    targetAge: 62,
    balances: { traditional: 950_000, taxable: 350_000, roth: 200_000 },
    annualPreTaxContribution: 28_000,
    annualRothContribution: 10_000,
    annualTaxableContribution: 4_000,
    expectedRealReturnPct: 5.5,
    returnVolatilityPct: 12.0,
    simulations: 200,
    seed: 20261118,
  });
  assert.equal(proj.targetAge, 62);
  const sumBal = (b) => b.traditional + b.taxable + b.roth;
  assert.ok(sumBal(proj.p25) <= sumBal(proj.p50) && sumBal(proj.p50) <= sumBal(proj.p75));

  const opt = mod.optimizeJointStrategy({
    baseline: mcBase,
    goal: "balanced",
    primaryPiaMonthly: 2_800,
    partnerPiaMonthly: 1_800,
    maxAnnuityShare: 0.3,
    simulations: 100,
  });
  assert.equal(opt.leverBreakdown.length, 3);
  assert.equal(typeof opt.isCloseCall, "boolean");
  assert.ok(Number.isFinite(opt.runnerUpGapPct));
  assert.ok(opt.rankedCandidates.length >= 1 && opt.comparisonSeries.length > 10);
  return {
    mcSuccess: mc.successRatePct,
    optSuccess: opt.optimal.successRatePct,
    retire90: retireRes.earliestAge90Pct,
  };
}

async function runNodeSmokeTest() {
  const nodeEntryUrl = `${pathToFileURL(path.join(DIST_DIR, "node.js")).href}?t=${Date.now()}`;
  const mod = await import(nodeEntryUrl);
  await mod.initDecisionEngine();

  const m = smokeTestMortality(mod);
  const s = smokeTestSpia(mod);
  const t = smokeTestSocialSecurityAndTax(mod);
  const o = smokeTestMonteCarloAndOptimizer(mod);

  console.log(
    `[smoke-test] PASS (all 27 WASM exports): v${m.version} | states=${t.statesCount} | spia_opt=${(s.optShare * 100).toFixed(1)}% | ss_opt=${t.ssOptimal} | roth_saved=$${Math.round(t.rothTaxSaved)} | retire90=${o.retire90} | mc=${o.mcSuccess}% | joint_opt=${o.optSuccess}%`
  );
}

function stageReleaseTree(stageDir, releaseVersion) {
  fs.rmSync(stageDir, { recursive: true, force: true });
  fs.mkdirSync(stageDir, { recursive: true });

  const pkg = JSON.parse(fs.readFileSync(path.join(PKG_DIR, "package.json"), "utf8"));
  if (releaseVersion) pkg.version = releaseVersion;
  fs.writeFileSync(path.join(stageDir, "package.json"), `${JSON.stringify(pkg, null, 2)}\n`, "utf8");
  fs.copyFileSync(path.join(PKG_DIR, "README.md"), path.join(stageDir, "README.md"));
  fs.cpSync(DIST_DIR, path.join(stageDir, "dist"), { recursive: true });

  const wasmBytes = fs.readFileSync(
    path.join(stageDir, "dist", "wasm", "decision_engine_wasm_bg.wasm")
  );
  const wasmGz = gzipSync(wasmBytes, { level: 9 });
  console.log(
    `[stage-release] Staged @apadgett/decision-engine@${pkg.version} -> ${stageDir} (wasm: ${(wasmBytes.length / 1024).toFixed(1)} KB raw / ${(wasmGz.length / 1024).toFixed(1)} KB gzip)`
  );
}

async function main() {
  const opts = parseArgs(process.argv.slice(2));
  buildWasm(opts.skipCargo);
  compileTypeScript();
  verifyPackageArtifacts();
  await runNodeSmokeTest();
  if (opts.stageReleaseDir) {
    stageReleaseTree(opts.stageReleaseDir, opts.releaseVersion);
  }
}

main().catch((err) => {
  console.error("[build-engine-pkg] FAILED:", err);
  process.exit(1);
});
