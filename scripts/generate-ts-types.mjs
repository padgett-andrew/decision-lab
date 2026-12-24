#!/usr/bin/env node
/**
 * Zero-dependency Rust (`schemars` Draft 2020-12) -> TypeScript contract generator.
 *
 * Single source of truth: runs `decision-engine-cli export-schema --target studies-api`
 * and `--target planning-api`, then deterministically compiles their `$defs` into:
 *   - `packages/decision-engine/src/generated/types-studies.ts`
 *   - `packages/decision-engine/src/generated/types-planning.ts`
 *
 * Usage:
 *   node scripts/generate-ts-types.mjs           # write generated files
 *   node scripts/generate-ts-types.mjs --check   # fail with exit code 1 on drift
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const GENERATED_DIR = path.join(REPO_ROOT, "packages", "decision-engine", "src", "generated");
const STUDIES_OUT = path.join(GENERATED_DIR, "types-studies.ts");
const PLANNING_OUT = path.join(GENERATED_DIR, "types-planning.ts");

const PLANNING_ONLY_IN_SPIA = new Set([
  "FilingStatus",
  "TaxRegimeMode",
  "StateCode",
  "TaxConfig",
]);

function exportCatalogSchema(target) {
  const stdout = execFileSync(
    "cargo",
    ["run", "-q", "-p", "decision-engine-cli", "--", "export-schema", "--target", target],
    { cwd: REPO_ROOT, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 }
  );
  return JSON.parse(stdout);
}

function refName(refStr) {
  if (typeof refStr !== "string" || !refStr.startsWith("#/$defs/")) {
    throw new Error(`Unsupported JSON Schema $ref: ${String(refStr)}`);
  }
  return refStr.slice("#/$defs/".length);
}

function renderJsDoc(desc, indent = "") {
  if (typeof desc !== "string" || desc.trim().length === 0) return "";
  const lines = desc
    .trim()
    .split(/\r?\n/)
    .map((line) => line.replace(/\*\//g, "*\\/"));
  if (lines.length === 1) {
    return `${indent}/** ${lines[0]} */\n`;
  }
  return `${indent}/**\n${lines.map((l) => `${indent} * ${l}`.trimEnd()).join("\n")}\n${indent} */\n`;
}

function schemaToTsType(schema, ctx) {
  if (!schema || typeof schema !== "object") return "unknown";

  if (typeof schema.$ref === "string") {
    const target = refName(schema.$ref);
    const mapped = ctx.refMap?.get(target) ?? target;
    ctx.referencedTypes.add(mapped);
    return mapped;
  }

  if (Array.isArray(schema.enum)) {
    return schema.enum.map((v) => JSON.stringify(v)).join(" | ");
  }

  if ("const" in schema) {
    return JSON.stringify(schema.const);
  }

  const unionBranches = schema.anyOf ?? schema.oneOf;
  if (Array.isArray(unionBranches)) {
    const parts = unionBranches.map((branch) => schemaToTsType(branch, ctx));
    return [...new Set(parts)].join(" | ");
  }

  if (Array.isArray(schema.type)) {
    const parts = schema.type.map((t) => schemaToTsType({ ...schema, type: t }, ctx));
    return [...new Set(parts)].join(" | ");
  }

  switch (schema.type) {
    case "string":
      return "string";
    case "number":
    case "integer":
      return "number";
    case "boolean":
      return "boolean";
    case "null":
      return "null";
    case "array": {
      const inner = schemaToTsType(schema.items, ctx);
      const wrapped = inner.includes(" | ") || inner.startsWith("readonly ") ? `(${inner})` : inner;
      return `readonly ${wrapped}[]`;
    }
    case "object": {
      if (schema.additionalProperties && typeof schema.additionalProperties === "object") {
        const valType = schemaToTsType(schema.additionalProperties, ctx);
        return `Readonly<Record<string, ${valType}>>`;
      }
      if (schema.properties && typeof schema.properties === "object") {
        const required = new Set(Array.isArray(schema.required) ? schema.required : []);
        const entries = Object.entries(schema.properties)
          .sort(([a], [b]) => a.localeCompare(b))
          .map(([key, prop]) => {
            const opt = required.has(key) ? "" : "?";
            return `${key}${opt}: ${schemaToTsType(prop, ctx)}`;
          });
        return `{ ${entries.join("; ")} }`;
      }
      return "Record<string, unknown>";
    }
    default:
      return "unknown";
  }
}

function renderDefinition(name, def, ctx, omitProps = new Set()) {
  const doc = renderJsDoc(def.description);
  if (def.type === "object" && def.properties && typeof def.properties === "object") {
    const required = new Set(Array.isArray(def.required) ? def.required : []);
    const lines = [];
    for (const [propName, propSchema] of Object.entries(def.properties).sort(([a], [b]) =>
      a.localeCompare(b)
    )) {
      if (omitProps.has(propName)) continue;
      const propDoc = renderJsDoc(propSchema.description, "  ");
      const opt = required.has(propName) ? "" : "?";
      const tsType = schemaToTsType(propSchema, ctx);
      lines.push(`${propDoc}  ${propName}${opt}: ${tsType};`);
    }
    return `${doc}export interface ${name} {\n${lines.join("\n")}\n}\n`;
  }
  const tsType = schemaToTsType(def, ctx);
  return `${doc}export type ${name} = ${tsType};\n`;
}

function generateStudiesFile(studiesSchema) {
  const defs = studiesSchema.$defs ?? {};
  const names = Object.keys(defs)
    .filter((n) => !PLANNING_ONLY_IN_SPIA.has(n))
    .sort((a, b) => a.localeCompare(b));

  const ctx = { referencedTypes: new Set(), refMap: new Map() };
  const blocks = names.map((name) => {
    const omit = name === "SpiaParams" ? new Set(["taxConfig"]) : new Set();
    return renderDefinition(name, defs[name], ctx, omit);
  });

  const header = [
    "// AUTO-GENERATED from Rust (`decision-engine-cli export-schema --target studies-api`).",
    "// DO NOT EDIT BY HAND — run `node scripts/generate-ts-types.mjs` to regenerate.",
    "",
  ].join("\n");

  return {
    content: `${header}\n${blocks.join("\n")}`,
    exportedNames: new Set(names),
  };
}

function generatePlanningFile(planningSchema, studiesExportedNames) {
  const defs = planningSchema.$defs ?? {};
  const planningNames = Object.keys(defs)
    .filter((n) => !studiesExportedNames.has(n))
    .sort((a, b) => a.localeCompare(b));

  const ctx = {
    referencedTypes: new Set(),
    refMap: new Map([["SpiaParams", "PlanningSpiaParams"]]),
  };

  const blocks = [];
  // Emit PlanningSpiaParams extending studies SpiaParams with optional taxConfig.
  if (defs.SpiaParams) {
    ctx.referencedTypes.add("SpiaParams");
    ctx.referencedTypes.add("TaxConfig");
    blocks.push(
      "/** SPIA parameter payload extended with optional progressive federal + 2026 state `TaxConfig`. */\n" +
        "export interface PlanningSpiaParams extends SpiaParams {\n" +
        "  taxConfig?: TaxConfig | null;\n" +
        "}\n"
    );
  }

  for (const name of planningNames) {
    blocks.push(renderDefinition(name, defs[name], ctx));
  }

  const importedFromStudies = [...ctx.referencedTypes]
    .filter((n) => studiesExportedNames.has(n))
    .sort((a, b) => a.localeCompare(b));

  const importBlock =
    importedFromStudies.length > 0
      ? `import type {\n${importedFromStudies.map((n) => `  ${n},`).join("\n")}\n} from "./types-studies.js";\n`
      : "";

  const header = [
    "// AUTO-GENERATED from Rust (`decision-engine-cli export-schema --target planning-api`).",
    "// DO NOT EDIT BY HAND — run `node scripts/generate-ts-types.mjs` to regenerate.",
    "",
  ].join("\n");

  return `${header}\n${importBlock}\n${blocks.join("\n")}`;
}

function main() {
  const checkOnly = process.argv.includes("--check");
  const studiesSchema = exportCatalogSchema("studies-api");
  const planningSchema = exportCatalogSchema("planning-api");

  const { content: studiesContent, exportedNames } = generateStudiesFile(studiesSchema);
  const planningContent = generatePlanningFile(planningSchema, exportedNames);

  const outputs = [
    [STUDIES_OUT, studiesContent],
    [PLANNING_OUT, planningContent],
  ];

  if (checkOnly) {
    let drifted = false;
    for (const [filePath, expected] of outputs) {
      const actual = fs.existsSync(filePath) ? fs.readFileSync(filePath, "utf8") : "";
      if (actual !== expected) {
        console.error(`DRIFT: ${path.relative(REPO_ROOT, filePath)} does not match Rust schema.`);
        drifted = true;
      }
    }
    if (drifted) {
      console.error("Run `node scripts/generate-ts-types.mjs` to regenerate.");
      process.exit(1);
    }
    console.log("OK: generated TypeScript contracts match Rust schemars definitions (zero drift).");
    return;
  }

  fs.mkdirSync(GENERATED_DIR, { recursive: true });
  for (const [filePath, content] of outputs) {
    fs.writeFileSync(filePath, content, "utf8");
    console.log(`Generated ${path.relative(REPO_ROOT, filePath)} (${content.length} bytes)`);
  }
}

main();
