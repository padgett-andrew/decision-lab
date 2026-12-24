#!/usr/bin/env node
/**
 * Build, optimize, verify, and optionally stage `@apadgett/decision-engine` v2.0.0.
 *
 * Produces TWO feature-split WebAssembly artifacts (never committed to `main`):
 *   1. `dist/wasm-studies/`  (`--features studies`)  — lean Studies 01-03 (zero state_taxes_2026.json)
 *   2. `dist/wasm-planning/` (`--features planning`) — full Retirement/Tax/MC/Optimizer engine
 *
 * Usage:
 *   node scripts/build-engine-pkg.mjs [--stage-dir <path>] [--skip-smoke]
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const PKG_DIR = path.join(REPO_ROOT, "packages", "decision-engine");
const DIST_DIR = path.join(PKG_DIR, "dist");
const WASM_TARGET_OUT = path.join(
  REPO_ROOT,
  "target",
  "wasm32-unknown-unknown",
  "release",
  "decision_engine_wasm.wasm"
);

const STUDIES_EXPORTS = [
  "computeSurvivalCurve",
  "evaluateSpia",
  "evaluateQuickAnnuityDollars",
  "evaluateQuickAnnuityDollarsBatch",
  "priceSpia",
  "evaluateEarlyRetirementBridge",
  "computeNflAirDensity",
  "predictNflKickPosterior",
  "nflDomeEquivalentDistance",
  "predictNflWinProb",
  "nflCloseFinishProb",
  "nflTimeoutOptionValue",
  "nflMissedFgOppYardline100",
  "evaluateNflFourthDown",
  "evaluateNflEwpaCurve",
  "bivariateNormalJointProb",
  "evaluateScreening",
  "buildScreeningPrevalenceCurve",
];

const PLANNING_ONLY_EXPORTS = [
  "evaluateSpiaCouples",
  "evaluateSocialSecurityLab",
  "ssBenefitFactor",
  "listStateTaxSchedules",
  "evaluateRothConversionLab",
  "runMonteCarloRetirement",
  "solveRetirementAge",
  "projectPreRetirementBuckets",
  "getHistoricalAnnualReturns",
  "blendHistoricalYearReturn",
  "inferHistoricalWeightsFromReturn",
  "computePortfolioHistoricalReturns",
  "computeHistoricalStats",
  "evaluateGuytonKlingerYear",
  "optimizeJointStrategy",
];

function parseArgs(argv) {
  let stageDir = null;
  let skipSmoke = false;
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === "--stage-dir") {
      stageDir = argv[i + 1] ? path.resolve(argv[i + 1]) : null;
      i += 1;
    } else if (arg === "--skip-smoke") {
      skipSmoke = true;
    } else {
      throw new Error(`Unknown argument: ${arg}`);
    }
  }
  return { stageDir, skipSmoke };
}

function run(cmd, args, cwd = REPO_ROOT) {
  console.log(`$ ${cmd} ${args.join(" ")}`);
  execFileSync(cmd, args, { cwd, stdio: "inherit" });
}

function resolveExecutable(name, localBin = null) {
  if (localBin && fs.existsSync(localBin)) return localBin;
  const whichCmd = process.platform === "win32" ? "where" : "which";
  try {
    const found = execFileSync(whichCmd, [name], { encoding: "utf8" }).trim().split(/\r?\n/)[0];
    if (found) return found;
  } catch {
    // Fall through to helpful error below.
  }
  throw new Error(`Required executable \`${name}\` not found on PATH.`);
}

function buildWasmVariant(variantName, features, wasmBindgen, wasmOpt) {
  const outDir = path.join(DIST_DIR, `wasm-${variantName}`);
  fs.mkdirSync(outDir, { recursive: true });

  run("cargo", [
    "build",
    "-p",
    "decision-engine-wasm",
    "--target",
    "wasm32-unknown-unknown",
    "--release",
    "--no-default-features",
    "--features",
    features,
  ]);
  if (!fs.existsSync(WASM_TARGET_OUT)) {
    throw new Error(`Expected compiled WASM artifact at ${WASM_TARGET_OUT}`);
  }

  run(wasmBindgen, [
    "--target",
    "web",
    "--out-dir",
    outDir,
    "--out-name",
    "decision_engine_wasm",
    WASM_TARGET_OUT,
  ]);

  const wasmPath = path.join(outDir, "decision_engine_wasm_bg.wasm");
  run(wasmOpt, [
    "-Oz",
    "--enable-bulk-memory",
    "--enable-nontrapping-float-to-int",
    "--enable-sign-ext",
    "--enable-reference-types",
    wasmPath,
    "-o",
    wasmPath,
  ]);

  const rawBytes = fs.readFileSync(wasmPath);
  const gzipBytes = gzipSync(rawBytes, { level: 9 });
  return {
    variantName,
    outDir,
    wasmPath,
    jsPath: path.join(outDir, "decision_engine_wasm.js"),
    rawBytes,
    gzipBytes,
  };
}

function verifyArtifacts(studiesBuild, planningBuild) {
  const pkgJson = JSON.parse(fs.readFileSync(path.join(PKG_DIR, "package.json"), "utf8"));
  if (pkgJson.dependencies && Object.keys(pkgJson.dependencies).length > 0) {
    throw new Error("package.json must have zero runtime dependencies");
  }

  const requiredFiles = [
    "dist/index.d.ts",
    "dist/browser.js",
    "dist/node.js",
    "dist/workerd.js",
    "dist/studies/index.d.ts",
    "dist/studies/browser.js",
    "dist/studies/node.js",
    "dist/studies/workerd.js",
    "dist/planning/index.d.ts",
    "dist/planning/browser.js",
    "dist/planning/node.js",
    "dist/planning/workerd.js",
    "dist/wasm-studies/decision_engine_wasm.js",
    "dist/wasm-studies/decision_engine_wasm_bg.wasm",
    "dist/wasm-planning/decision_engine_wasm.js",
    "dist/wasm-planning/decision_engine_wasm_bg.wasm",
  ];
  for (const rel of requiredFiles) {
    const abs = path.join(PKG_DIR, rel);
    if (!fs.existsSync(abs)) {
      throw new Error(`Missing required build artifact: ${rel}`);
    }
  }

  // Verify lean studies WASM excludes state_taxes_2026.json and planning-only exports!
  const studiesJs = fs.readFileSync(studiesBuild.jsPath, "utf8");
  const planningJs = fs.readFileSync(planningBuild.jsPath, "utf8");
  const studiesWasmLatin1 = studiesBuild.rawBytes.toString("latin1");

  for (const forbidden of ["Minnesota", "California", "South Dakota", "state_taxes_2026"]) {
    if (studiesWasmLatin1.includes(forbidden)) {
      throw new Error(`Lean studies WASM unexpectedly contains "${forbidden}"!`);
    }
  }
  for (const fn of STUDIES_EXPORTS) {
    if (!studiesJs.includes(`export function ${fn}(`)) {
      throw new Error(`wasm-studies missing expected camelCase export: ${fn}`);
    }
    if (!planningJs.includes(`export function ${fn}(`)) {
      throw new Error(`wasm-planning missing expected camelCase export: ${fn}`);
    }
  }
  for (const fn of PLANNING_ONLY_EXPORTS) {
    if (studiesJs.includes(`export function ${fn}(`)) {
      throw new Error(`wasm-studies unexpectedly exports planning symbol: ${fn}`);
    }
    if (!planningJs.includes(`export function ${fn}(`)) {
      throw new Error(`wasm-planning missing expected camelCase export: ${fn}`);
    }
  }

  // Verify static workerd entrypoints use static .wasm import with zero node:fs/fetch.
  for (const rel of ["dist/studies/workerd.js", "dist/planning/workerd.js"]) {
    const src = fs.readFileSync(path.join(PKG_DIR, rel), "utf8");
    if (!src.includes("decision_engine_wasm_bg.wasm") || src.includes("node:fs") || src.includes("fetch(")) {
      throw new Error(`${rel} must use static .wasm import without node:fs or fetch`);
    }
  }

  // Verify studies WASM is strictly leaner than planning WASM.
  if (studiesBuild.rawBytes.length >= planningBuild.rawBytes.length) {
    throw new Error(
      `Expected studies WASM (${studiesBuild.rawBytes.length} B) < planning WASM (${planningBuild.rawBytes.length} B)`
    );
  }

  const fmtKb = (b) => `${(b / 1024).toFixed(1)} KB`;
  const savedPct = (
    ((planningBuild.rawBytes.length - studiesBuild.rawBytes.length) /
      planningBuild.rawBytes.length) *
    100
  ).toFixed(1);
  console.log("\nWASM artifact sizes (after wasm-opt -Oz):");
  console.log(
    `  studies : ${fmtKb(studiesBuild.rawBytes.length)} raw / ${fmtKb(studiesBuild.gzipBytes.length)} gzip (-${savedPct}% raw vs planning)`
  );
  console.log(
    `  planning: ${fmtKb(planningBuild.rawBytes.length)} raw / ${fmtKb(planningBuild.gzipBytes.length)} gzip`
  );
}

function stageReleaseTree(stageDir) {
  fs.rmSync(stageDir, { recursive: true, force: true });
  fs.mkdirSync(stageDir, { recursive: true });
  const pkgJson = JSON.parse(fs.readFileSync(path.join(PKG_DIR, "package.json"), "utf8"));
  // Strip devDependencies & build script from staged orphan release tarball so consumers stay zero-dep.
  delete pkgJson.devDependencies;
  delete pkgJson.scripts;
  fs.writeFileSync(path.join(stageDir, "package.json"), `${JSON.stringify(pkgJson, null, 2)}\n`);
  fs.copyFileSync(path.join(PKG_DIR, "README.md"), path.join(stageDir, "README.md"));
  fs.cpSync(DIST_DIR, path.join(stageDir, "dist"), { recursive: true });
  console.log(`Staged clean zero-dep release tree -> ${stageDir}`);
}

function main() {
  const { stageDir, skipSmoke } = parseArgs(process.argv.slice(2));
  const localTsc = path.join(PKG_DIR, "node_modules", ".bin", "tsc");
  const tsc = resolveExecutable("tsc", localTsc);
  const wasmBindgen = resolveExecutable("wasm-bindgen");
  const wasmOpt = resolveExecutable("wasm-opt");

  // 1. Verify Rust -> TypeScript generated types have zero drift.
  run(process.execPath, [path.join(REPO_ROOT, "scripts", "generate-ts-types.mjs"), "--check"]);

  // 2. Rebuild clean dist/ with both WASM variants + compiled TypeScript entrypoints.
  fs.rmSync(DIST_DIR, { recursive: true, force: true });
  const studiesBuild = buildWasmVariant(
    "studies",
    "console_error_panic_hook,studies",
    wasmBindgen,
    wasmOpt
  );
  const planningBuild = buildWasmVariant(
    "planning",
    "console_error_panic_hook,planning",
    wasmBindgen,
    wasmOpt
  );

  run(tsc, ["-p", path.join(PKG_DIR, "tsconfig.json")]);
  verifyArtifacts(studiesBuild, planningBuild);

  // 3. Run real Node + Browser + Cloudflare workerd (Miniflare) smoke tests.
  if (!skipSmoke) {
    run(process.execPath, [path.join(REPO_ROOT, "scripts", "smoke-test-engine.mjs")]);
  }

  // 4. Optional clean release staging directory for orphan tag push.
  if (stageDir) {
    stageReleaseTree(stageDir);
  }
}

main();
