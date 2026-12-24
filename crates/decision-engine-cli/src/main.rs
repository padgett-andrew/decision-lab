//! Native CLI for exporting static Decision Lab study JSON bundles,
//! AJV-strict Draft 2020-12 JSON Schemas, TypeScript API catalogs, and terminal demos.

#![forbid(unsafe_code)]

mod api_catalog;
mod demo;

use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{Parser, Subcommand, ValueEnum};
use decision_engine::spia::{build_spia_bundle, spia_bundle_schema_value, SpiaWebBundle};
use decision_engine::types::{
    AdoptedStrategies, JointSurvivalCurve, MortalityAnchors, SurvivalCurve, TaxConfig,
};
use decision_engine::ENGINE_VERSION;
use schemars::schema_for;
use serde_json::Value;

use crate::api_catalog::{planning_api_schema_value, studies_api_schema_value};
use crate::demo::{print_spia_bundle_summary, run_demo, DemoScope};

#[derive(Debug, Parser)]
#[command(
    name = "decision-engine-cli",
    version = ENGINE_VERSION,
    about = "Export Decision Lab static JSON bundles, Draft 2020-12 schemas, and run terminal demos"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SchemaTarget {
    /// Study 03 (SPIA Annuities) Draft 2020-12 web bundle schema (default).
    SpiaBundle,
    /// Full `@apadgett/decision-engine/studies` wire type catalog for TS codegen.
    StudiesApi,
    /// Full `@apadgett/decision-engine/planning` wire type catalog for TS codegen.
    PlanningApi,
    /// Compact 5-year mortality table anchors schema.
    MortalityAnchors,
    /// Single-life survival curve output schema.
    SurvivalCurve,
    /// Couples Joint-and-Survivor survival curve schema.
    JointSurvivalCurve,
    /// Federal/state progressive retirement tax configuration schema.
    TaxConfig,
    /// Adopted household strategies overlay schema.
    AdoptedStrategies,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Export the compact minified Study 03 (SPIA Annuities) web JSON bundle.
    SpiaExport {
        /// Destination file path for the generated JSON bundle.
        #[arg(long, default_value = "exports/decision-lab-spia.json")]
        out: PathBuf,

        /// Optional fixed UTC timestamp (ISO-8601 `%Y-%m-%dT%H:%M:%SZ`) for deterministic outputs.
        #[arg(long)]
        generated_utc: Option<String>,

        /// Print a human-readable terminal summary table of all exported presets.
        #[arg(long)]
        summary: bool,
    },

    /// Emit a 2-space indented Draft 2020-12 JSON Schema (AJV strict-mode compatible).
    ExportSchema {
        /// Contract schema to emit.
        #[arg(long, value_enum, default_value = "spia-bundle")]
        target: SchemaTarget,

        /// Destination file path (writes to stdout when omitted).
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Run an offline terminal showcase across Studies 01–03 and the Planning engine.
    Demo {
        /// Engine scope to display (`all`, `nfl`, `screening`, `spia`, or `planning`).
        #[arg(long, value_enum, default_value = "all")]
        study: DemoScope,
    },
}

/// Format current wall-clock UTC time as `%Y-%m-%dT%H:%M:%SZ` using pure stdlib arithmetic.
fn current_utc_iso8601() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs()) as i64;
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    let hour = rem / 3_600;
    let minute = (rem % 3_600) / 60;
    let second = rem % 60;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let mut year = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    if month <= 2 {
        year += 1;
    }
    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

fn write_json_output(out: Option<PathBuf>, json: &str) -> Result<(), String> {
    if let Some(path) = out {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
            }
        }
        fs::write(&path, format!("{json}\n"))
            .map_err(|e| format!("failed to write {}: {e}", path.display()))?;
    } else {
        println!("{json}");
    }
    Ok(())
}

fn strip_schema_formats(val: &mut Value) {
    match val {
        Value::Object(map) => {
            map.remove("format");
            for child in map.values_mut() {
                strip_schema_formats(child);
            }
        }
        Value::Array(items) => {
            for item in items {
                strip_schema_formats(item);
            }
        }
        _ => {}
    }
}

fn render_schema(target: SchemaTarget) -> Result<String, String> {
    let mut value = match target {
        SchemaTarget::SpiaBundle => spia_bundle_schema_value()
            .map_err(|e| format!("failed to build spia-bundle schema: {e}"))?,
        SchemaTarget::StudiesApi => studies_api_schema_value()?,
        SchemaTarget::PlanningApi => planning_api_schema_value()?,
        SchemaTarget::MortalityAnchors => serde_json::to_value(schema_for!(MortalityAnchors))
            .map_err(|e| format!("failed to convert schema: {e}"))?,
        SchemaTarget::SurvivalCurve => serde_json::to_value(schema_for!(SurvivalCurve))
            .map_err(|e| format!("failed to convert schema: {e}"))?,
        SchemaTarget::JointSurvivalCurve => {
            serde_json::to_value(schema_for!(JointSurvivalCurve))
                .map_err(|e| format!("failed to convert schema: {e}"))?
        }
        SchemaTarget::TaxConfig => serde_json::to_value(schema_for!(TaxConfig))
            .map_err(|e| format!("failed to convert schema: {e}"))?,
        SchemaTarget::AdoptedStrategies => serde_json::to_value(schema_for!(AdoptedStrategies))
            .map_err(|e| format!("failed to convert schema: {e}"))?,
    };
    strip_schema_formats(&mut value);
    serde_json::to_string_pretty(&value).map_err(|e| format!("failed to serialize schema: {e}"))
}

fn build_and_render_spia_bundle(
    generated_utc: Option<String>,
) -> Result<(SpiaWebBundle, String), String> {
    let timestamp = generated_utc.unwrap_or_else(current_utc_iso8601);
    if timestamp.trim().is_empty() {
        return Err("generated_utc must be a non-empty ISO-8601 UTC string".to_string());
    }
    let bundle = build_spia_bundle(&timestamp)
        .map_err(|e| format!("failed to build SPIA web bundle: {e}"))?;
    let compact = serde_json::to_string(&bundle)
        .map_err(|e| format!("failed to serialize SPIA web bundle: {e}"))?;
    let _: SpiaWebBundle = serde_json::from_str(&compact)
        .map_err(|e| format!("serialized SPIA bundle failed self-validation: {e}"))?;
    Ok((bundle, compact))
}

fn run(cli: Cli) -> Result<(), String> {
    match cli.command {
        Commands::SpiaExport {
            out,
            generated_utc,
            summary,
        } => {
            let (bundle, compact) = build_and_render_spia_bundle(generated_utc)?;
            write_json_output(Some(out), &compact)?;
            if summary {
                print_spia_bundle_summary(&bundle, compact.len());
            }
            Ok(())
        }
        Commands::ExportSchema { target, out } => {
            let json = render_schema(target)?;
            write_json_output(out, &json)
        }
        Commands::Demo { study } => run_demo(study),
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_format_key(val: &Value) -> bool {
        match val {
            Value::Object(map) => map.contains_key("format") || map.values().any(has_format_key),
            Value::Array(items) => items.iter().any(has_format_key),
            _ => false,
        }
    }

    #[test]
    fn export_schema_emits_strict_draft_2020_12_without_format_keywords() {
        for target in [
            SchemaTarget::SpiaBundle,
            SchemaTarget::StudiesApi,
            SchemaTarget::PlanningApi,
            SchemaTarget::MortalityAnchors,
            SchemaTarget::SurvivalCurve,
            SchemaTarget::JointSurvivalCurve,
            SchemaTarget::TaxConfig,
            SchemaTarget::AdoptedStrategies,
        ] {
            let raw = render_schema(target).expect("schema should serialize");
            let val: Value = serde_json::from_str(&raw).expect("valid json");
            assert_eq!(
                val["$schema"].as_str(),
                Some("https://json-schema.org/draft/2020-12/schema"),
                "schemars 1.x must emit Draft 2020-12 JSON Schema"
            );
            assert!(
                !has_format_key(&val),
                "emitted schema must strip schemars format keywords for Ajv2020 strict mode"
            );
        }
    }

    #[test]
    fn demo_runs_cleanly_offline() {
        run_demo(DemoScope::All).expect("demo should execute cleanly offline");
    }

    #[test]
    fn utc_timestamp_is_valid_iso8601_z() {
        let ts = current_utc_iso8601();
        assert_eq!(ts.len(), 20);
        assert!(ts.ends_with('Z'));
        assert_eq!(&ts[4..5], "-");
        assert_eq!(&ts[7..8], "-");
        assert_eq!(&ts[10..11], "T");
        assert_eq!(&ts[13..14], ":");
        assert_eq!(&ts[16..17], ":");
    }
}
