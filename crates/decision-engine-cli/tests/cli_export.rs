//! End-to-end integration tests for `decision-engine-cli` (`spia-export` and `export-schema`).

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use decision_engine::spia::SpiaWebBundle;
use serde_json::Value;

const MAX_BUNDLE_BYTES: usize = 77_824; // 76 KB ceiling matching Study 03 contract

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_decision-engine-cli")
}

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "decision_engine_cli_{label}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn has_format_key(val: &Value) -> bool {
    match val {
        Value::Object(map) => map.contains_key("format") || map.values().any(has_format_key),
        Value::Array(items) => items.iter().any(has_format_key),
        _ => false,
    }
}

fn assert_all_objects_deny_additional_properties(val: &Value, path: &str) {
    if let Value::Object(map) = val {
        // Object schemas with `properties` (not map-typed `by_preset` with object `additionalProperties`)
        // must explicitly set `additionalProperties: false`.
        if map.contains_key("properties") {
            assert_eq!(
                map.get("additionalProperties"),
                Some(&Value::Bool(false)),
                "schema object at {path} missing `additionalProperties: false`"
            );
        }
        for (k, child) in map {
            assert_all_objects_deny_additional_properties(child, &format!("{path}.{k}"));
        }
    } else if let Value::Array(items) = val {
        for (i, item) in items.iter().enumerate() {
            assert_all_objects_deny_additional_properties(item, &format!("{path}[{i}]"));
        }
    }
}

#[test]
fn spia_export_writes_deterministic_compact_utf8_bundle_under_76kb() {
    let dir = temp_dir("spia_export");
    let out1 = dir.join("nested").join("decision-lab-spia-1.json");
    let out2 = dir.join("decision-lab-spia-2.json");

    for out in [&out1, &out2] {
        let status = Command::new(cli_bin())
            .args([
                "spia-export",
                "--out",
                out.to_str().unwrap(),
                "--generated-utc",
                "2026-01-01T00:00:00Z",
            ])
            .status()
            .expect("spawn decision-engine-cli");
        assert!(status.success(), "spia-export failed for {}", out.display());
    }

    let raw1 = fs::read_to_string(&out1).expect("read out1");
    let raw2 = fs::read_to_string(&out2).expect("read out2");
    assert_eq!(
        raw1, raw2,
        "spia-export must be byte-for-byte deterministic"
    );
    assert!(
        raw1.ends_with('\n'),
        "bundle must end with trailing newline"
    );
    assert_eq!(
        raw1.lines().count(),
        1,
        "bundle must be single-line compact minified JSON"
    );
    assert!(
        raw1.len() < MAX_BUNDLE_BYTES,
        "bundle must be < {MAX_BUNDLE_BYTES} bytes, got {}",
        raw1.len()
    );
    assert!(!raw1.contains("NaN") && !raw1.contains("Infinity"));

    let parsed: SpiaWebBundle = serde_json::from_str(&raw1).expect("valid SpiaWebBundle");
    assert_eq!(parsed.presets.len(), 7);
    assert_eq!(parsed.puzzle_waterfall.len(), 7);
    assert_eq!(parsed.social_security_bridge.claiming_options.len(), 3);
    assert_eq!(parsed.asset_location_comparison.accounts.len(), 3);
    assert_eq!(parsed.product_landscape.products.len(), 6);

    // Live UTC timestamp (omitting --generated-utc) also works cleanly
    let out_live = dir.join("decision-lab-spia-live.json");
    let status = Command::new(cli_bin())
        .args(["spia-export", "--out", out_live.to_str().unwrap()])
        .status()
        .expect("spawn live spia-export");
    assert!(status.success());
    let live_val: Value =
        serde_json::from_str(&fs::read_to_string(&out_live).unwrap()).expect("valid json");
    let live_ts = live_val["meta"]["generated_utc"].as_str().unwrap();
    assert!(live_ts.ends_with('Z') && live_ts.len() == 20);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn export_schema_writes_strict_draft_2020_12_spia_schema() {
    let dir = temp_dir("export_schema");
    let out = dir.join("spia-annuities.v1.schema.json");

    let status = Command::new(cli_bin())
        .args(["export-schema", "--out", out.to_str().unwrap()])
        .status()
        .expect("spawn export-schema");
    assert!(status.success(), "export-schema failed");

    let raw = fs::read_to_string(&out).expect("read schema");
    assert!(raw.ends_with('\n'), "schema must end with trailing newline");
    assert!(
        raw.contains("\n  \"$schema\":"),
        "schema must be 2-space indented"
    );

    let schema: Value = serde_json::from_str(&raw).expect("valid schema json");
    assert_eq!(
        schema["$schema"].as_str(),
        Some("https://json-schema.org/draft/2020-12/schema")
    );
    assert_eq!(
        schema["$id"].as_str(),
        Some("https://apadgett.com/schemas/decision-lab/spia-annuities.v1.schema.json")
    );
    assert_eq!(schema["x-schema-version"].as_str(), Some("1.0.0"));
    assert_eq!(schema["x-study-slug"].as_str(), Some("spia_annuities"));
    assert!(
        schema.get("$defs").is_some(),
        "Draft 2020-12 schema must use `$defs`"
    );
    assert!(
        !has_format_key(&schema),
        "emitted schema must strip all `format` keywords for Ajv2020 strict mode"
    );
    assert_all_objects_deny_additional_properties(&schema, "$");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn committed_spia_schema_matches_cli_output_without_drift() {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root")
        .to_path_buf();
    let committed_path = repo_root
        .join("schemas")
        .join("spia-annuities.v1.schema.json");
    let committed = fs::read_to_string(&committed_path).unwrap_or_else(|e| {
        panic!(
            "missing {}: {e}. Run `make export-schemas`.",
            committed_path.display()
        )
    });

    let output = Command::new(cli_bin())
        .args(["export-schema"])
        .output()
        .expect("run decision-engine-cli export-schema");
    assert!(output.status.success(), "export-schema failed");
    let generated = String::from_utf8(output.stdout).expect("utf-8 schema stdout");

    assert_eq!(
        committed, generated,
        "Schema drift in schemas/spia-annuities.v1.schema.json — run `make export-schemas` and commit."
    );
}
