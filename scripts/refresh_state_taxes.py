"""Reproducibly build `crates/decision-engine/data/state_taxes_2026.json`.

Ingests Tax Foundation's 2026 State Individual Income Tax Rates and Brackets dataset
(live `--live` download, local `--xlsx`, or committed `--offline` CSV snapshot), merges
`crates/decision-engine/data/state_retirement_rules.json`, validates all 50 states + DC,
and writes deterministic JSON embedded into `decision-engine` at compile time.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "crates" / "decision-engine" / "data"
SNAPSHOT_CSV = DATA_DIR / "tax_foundation_2026_snapshot.csv"
RETIREMENT_RULES_JSON = DATA_DIR / "state_retirement_rules.json"
OUTPUT_JSON = DATA_DIR / "state_taxes_2026.json"

TAX_FOUNDATION_XLSX_URL = (
    "https://taxfoundation.org/wp-content/uploads/2026/02/2026-State-Individual-Income-Tax-Rates-Brackets.xlsx"
)
TAX_FOUNDATION_PAGE_URL = "https://taxfoundation.org/data/all/state/state-income-tax-rates-2026/"
XLSX_NS = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
EXPECTED_JURISDICTION_COUNT = 51
EXPECTED_NONE_COUNT = 9
EXPECTED_FLAT_COUNT = 15
EXPECTED_PROGRESSIVE_COUNT = 27
EXPECTED_SS_TAXING_STATES = frozenset({"CO", "CT", "MN", "MT", "NM", "RI", "UT", "VT"})
MAX_STATUTORY_RATE = 0.25
XLSX_DATA_FIRST_ROW = 3
XLSX_DATA_LAST_ROW = 219
WA_SURTAX_TIER_COUNT = 2

# Compact mapping of Tax Foundation AP-style row labels -> (USPS code, canonical name)
_TF_STATE_ROWS: tuple[tuple[str, str, str], ...] = (
    ("Ala.", "AL", "Alabama"),
    ("Alaska", "AK", "Alaska"),
    ("Ariz.", "AZ", "Arizona"),
    ("Ark.", "AR", "Arkansas"),
    ("Calif.", "CA", "California"),
    ("Colo.", "CO", "Colorado"),
    ("Conn.", "CT", "Connecticut"),
    ("Del.", "DE", "Delaware"),
    ("D.C.", "DC", "District of Columbia"),
    ("Fla.", "FL", "Florida"),
    ("Ga.", "GA", "Georgia"),
    ("Hawaii", "HI", "Hawaii"),
    ("Idaho", "ID", "Idaho"),
    ("Ill.", "IL", "Illinois"),
    ("Ind.", "IN", "Indiana"),
    ("Iowa", "IA", "Iowa"),
    ("Kans.", "KS", "Kansas"),
    ("Ky.", "KY", "Kentucky"),
    ("La.", "LA", "Louisiana"),
    ("Maine", "ME", "Maine"),
    ("Md.", "MD", "Maryland"),
    ("Mass.", "MA", "Massachusetts"),
    ("Mich.", "MI", "Michigan"),
    ("Minn.", "MN", "Minnesota"),
    ("Miss.", "MS", "Mississippi"),
    ("Mo.", "MO", "Missouri"),
    ("Mont.", "MT", "Montana"),
    ("Nebr.", "NE", "Nebraska"),
    ("Nev.", "NV", "Nevada"),
    ("N.H.", "NH", "New Hampshire"),
    ("N.J.", "NJ", "New Jersey"),
    ("N.M.", "NM", "New Mexico"),
    ("N.Y.", "NY", "New York"),
    ("N.C.", "NC", "North Carolina"),
    ("N.D.", "ND", "North Dakota"),
    ("Ohio", "OH", "Ohio"),
    ("Okla.", "OK", "Oklahoma"),
    ("Ore.", "OR", "Oregon"),
    ("Pa.", "PA", "Pennsylvania"),
    ("R.I.", "RI", "Rhode Island"),
    ("S.C.", "SC", "South Carolina"),
    ("S.D.", "SD", "South Dakota"),
    ("Tenn.", "TN", "Tennessee"),
    ("Tex.", "TX", "Texas"),
    ("Utah", "UT", "Utah"),
    ("Vt.", "VT", "Vermont"),
    ("Va.", "VA", "Virginia"),
    ("Wash.", "WA", "Washington"),
    ("W.Va.", "WV", "West Virginia"),
    ("Wis.", "WI", "Wisconsin"),
    ("Wyo.", "WY", "Wyoming"),
)
TF_LABEL_TO_CODE: dict[str, str] = {lbl: code for lbl, code, _ in _TF_STATE_ROWS}
STATE_ORDER: list[tuple[str, str]] = sorted(((c, n) for _, c, n in _TF_STATE_ROWS), key=lambda p: p[1])
CODE_TO_NAME: dict[str, str] = dict(STATE_ORDER)


def _clean_text(raw: str) -> str:
    return raw.replace("\xa0", " ").strip()


def _parse_xml_safe(data: bytes) -> ET.Element:
    if b"<!DOCTYPE" in data or b"<!ENTITY" in data:
        msg = "Refusing XML payload containing DOCTYPE or ENTITY declarations."
        raise ValueError(msg)
    return ET.fromstring(data)  # noqa: S314 - checked against DOCTYPE/ENTITY above


def _download_xlsx(url: str) -> bytes:
    if urllib.parse.urlparse(url).scheme != "https":
        msg = f"Only https URLs are permitted, got: {url}"
        raise ValueError(msg)
    req = urllib.request.Request(  # noqa: S310 - scheme validated as https above
        url, headers={"User-Agent": "decision-lab-state-tax-refresh/1.0"}
    )
    with urllib.request.urlopen(req, timeout=30) as resp:  # noqa: S310 - scheme validated
        return bytes(resp.read())


def _extract_xlsx_rows(xlsx_bytes: bytes) -> list[dict[str, str]]:
    with zipfile.ZipFile(io.BytesIO(xlsx_bytes)) as zf:
        sst = (
            [
                "".join(t.text or "" for t in si.findall(".//s:t", XLSX_NS))
                for si in _parse_xml_safe(zf.read("xl/sharedStrings.xml")).findall("s:si", XLSX_NS)
            ]
            if "xl/sharedStrings.xml" in zf.namelist()
            else []
        )
        sheet = _parse_xml_safe(zf.read("xl/worksheets/sheet1.xml"))

    rows: list[dict[str, str]] = []
    for row in sheet.findall(".//s:sheetData/s:row", XLSX_NS):
        rnum = int(row.attrib["r"])
        if rnum < XLSX_DATA_FIRST_ROW or rnum > XLSX_DATA_LAST_ROW:
            continue
        vals: dict[str, str] = {}
        for cell in row.findall("s:c", XLSX_NS):
            col_match = re.match(r"[A-Z]+", cell.attrib["r"])
            if col_match is None:
                continue
            ctype = cell.attrib.get("t")
            v_node = cell.find("s:v", XLSX_NS)
            raw = (
                (sst[int(v_node.text)] if ctype == "s" else v_node.text)
                if v_node is not None and v_node.text is not None
                else "".join(t.text or "" for t in cell.findall(".//s:t", XLSX_NS))
                if ctype == "inlineStr"
                else ""
            )
            if cleaned := _clean_text(raw):
                vals[col_match.group(0)] = cleaned
        if vals:
            rows.append(vals)
    return rows


def _parse_dc(raw: str | None) -> dict[str, Any]:
    text = _clean_text(raw or "").lower()
    if text in {"", "n.a.", "n.a", "none", "0"}:
        return {"kind": "none"}
    num_str = re.sub(r"[^0-9.]", "", text)
    amount = round(float(num_str), 2) if num_str else 0.0
    if amount <= 0.0:
        return {"kind": "none"}
    return {"kind": "credit" if "credit" in text else "deduction", "amount": amount}


def _parse_pair(rate_str: str | None, floor_str: str | None) -> dict[str, float] | None:
    if not rate_str or not floor_str or rate_str.lower() in {"none", "capital gains income only"}:
        return None
    return {"floor": round(float(floor_str), 2), "rate": round(float(rate_str), 6)}


def _parse_tf_xlsx_to_raw(xlsx_bytes: bytes) -> dict[str, dict[str, Any]]:
    raw_by_code: dict[str, dict[str, Any]] = {}
    current_code: str | None = None
    for row in _extract_xlsx_rows(xlsx_bytes):
        stripped = re.sub(r"\s*\([^)]*\)\s*$", "", _clean_text(row.get("A", ""))).strip()
        if matched := TF_LABEL_TO_CODE.get(stripped):
            current_code = matched
            raw_by_code[current_code] = {
                "code": current_code,
                "name": CODE_TO_NAME[current_code],
                "single_brackets": [],
                "mfj_brackets": [],
                "standard_deduction_single": _parse_dc(row.get("H")),
                "standard_deduction_mfj": _parse_dc(row.get("I")),
                "personal_exemption_single": _parse_dc(row.get("J")),
                "personal_exemption_mfj": _parse_dc(row.get("K")),
                "capital_gains_only": row.get("B", "").lower().startswith("capital gains"),
            }
        if current_code is None:
            continue
        state = raw_by_code[current_code]
        if state["capital_gains_only"] and row.get("H") and state["standard_deduction_single"]["kind"] == "none":
            state["standard_deduction_single"] = _parse_dc(row.get("H"))
            state["standard_deduction_mfj"] = _parse_dc(row.get("I"))
        if s_pair := _parse_pair(row.get("B"), row.get("D")):
            state["single_brackets"].append(s_pair)
        if m_pair := _parse_pair(row.get("E"), row.get("G")):
            state["mfj_brackets"].append(m_pair)
    return raw_by_code


def _encode_dc(dc: dict[str, Any]) -> str:
    return "none" if dc["kind"] == "none" else f"{dc['kind']}:{dc['amount']:.2f}"


def _decode_dc(raw: str) -> dict[str, Any]:
    if raw == "none":
        return {"kind": "none"}
    kind, amt = raw.split(":", 1)
    return {"kind": kind, "amount": round(float(amt), 2)}


def _encode_brackets(brackets: list[dict[str, float]]) -> str:
    return ";".join(f"{b['floor']:.2f}:{b['rate']:.6f}" for b in brackets)


def _decode_brackets(raw: str) -> list[dict[str, float]]:
    if not raw:
        return []
    return [
        {"floor": round(float(fl), 2), "rate": round(float(rt), 6)}
        for fl, rt in (item.split(":", 1) for item in raw.split(";"))
    ]


def _write_snapshot_csv(raw_by_code: dict[str, dict[str, Any]], path: Path) -> None:
    cols = [
        "code",
        "name",
        "capital_gains_only",
        "single_brackets",
        "mfj_brackets",
        "standard_deduction_single",
        "standard_deduction_mfj",
        "personal_exemption_single",
        "personal_exemption_mfj",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for code, _ in STATE_ORDER:
            rec = raw_by_code[code]
            writer.writerow(
                {
                    "code": code,
                    "name": rec["name"],
                    "capital_gains_only": "true" if rec["capital_gains_only"] else "false",
                    "single_brackets": _encode_brackets(rec["single_brackets"]),
                    "mfj_brackets": _encode_brackets(rec["mfj_brackets"]),
                    "standard_deduction_single": _encode_dc(rec["standard_deduction_single"]),
                    "standard_deduction_mfj": _encode_dc(rec["standard_deduction_mfj"]),
                    "personal_exemption_single": _encode_dc(rec["personal_exemption_single"]),
                    "personal_exemption_mfj": _encode_dc(rec["personal_exemption_mfj"]),
                }
            )


def _read_snapshot_csv(path: Path) -> dict[str, dict[str, Any]]:
    raw_by_code: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            code = row["code"].strip().upper()
            raw_by_code[code] = {
                "code": code,
                "name": row["name"].strip(),
                "capital_gains_only": row["capital_gains_only"].strip().lower() == "true",
                "single_brackets": _decode_brackets(row["single_brackets"].strip()),
                "mfj_brackets": _decode_brackets(row["mfj_brackets"].strip()),
                "standard_deduction_single": _decode_dc(row["standard_deduction_single"].strip()),
                "standard_deduction_mfj": _decode_dc(row["standard_deduction_mfj"].strip()),
                "personal_exemption_single": _decode_dc(row["personal_exemption_single"].strip()),
                "personal_exemption_mfj": _decode_dc(row["personal_exemption_mfj"].strip()),
            }
    return raw_by_code


def _normalize_brackets(brackets: list[dict[str, float]]) -> list[dict[str, float]]:
    if not brackets:
        return []
    ordered = sorted(brackets, key=lambda b: b["floor"])
    if ordered[0]["floor"] > 0.0:
        ordered.insert(0, {"floor": 0.0, "rate": 0.0})
    return ordered


def _classify_regime(single_brackets: list[dict[str, float]]) -> str:
    positive_rates = {b["rate"] for b in single_brackets if b["rate"] > 0.0}
    if not positive_rates:
        return "none"
    return "flat" if len(positive_rates) == 1 else "progressive"


def _merge_state_record(raw: dict[str, Any], rules: dict[str, Any]) -> dict[str, Any]:
    ltcg = dict(rules["ltcg"])
    if raw["capital_gains_only"]:
        single_brackets, mfj_brackets = [], []
        std_s: dict[str, Any] = {"kind": "none"}
        std_m: dict[str, Any] = {"kind": "none"}
        if ltcg.get("type") == "wa_capital_gains_surtax" and len(raw["single_brackets"]) >= WA_SURTAX_TIER_COUNT:
            ltcg["standard_deduction"] = raw["standard_deduction_single"].get("amount", 278000.0)
            ltcg["base_rate"] = raw["single_brackets"][0]["rate"]
            ltcg["high_threshold"] = raw["single_brackets"][1]["floor"]
            ltcg["high_rate"] = raw["single_brackets"][1]["rate"]
    else:
        single_brackets = _normalize_brackets(raw["single_brackets"])
        mfj_brackets = _normalize_brackets(raw["mfj_brackets"])
        std_s = raw["standard_deduction_single"]
        std_m = raw["standard_deduction_mfj"]

    record: dict[str, Any] = {
        "code": raw["code"],
        "name": raw["name"],
        "regime": _classify_regime(single_brackets),
        "topMarginalRate": max((b["rate"] for b in single_brackets), default=0.0),
        "singleBrackets": single_brackets,
        "mfjBrackets": mfj_brackets,
        "standardDeductionSingle": std_s,
        "standardDeductionMfj": std_m,
        "personalExemptionSingle": raw["personal_exemption_single"],
        "personalExemptionMfj": raw["personal_exemption_mfj"],
        "socialSecurityRule": rules["social_security"],
        "retirementIncomeRule": rules["retirement_income"],
        "ltcgRule": ltcg,
        "seniorDeductionPer65Plus": float(rules.get("senior_deduction_per_65_plus", 0.0)),
        "taxesSocialSecurityNote": rules["taxes_social_security_note"],
        "retirementIncomeNote": rules["retirement_income_note"],
    }
    if "standard_deduction_phaseout" in rules:
        record["standardDeductionPhaseout"] = rules["standard_deduction_phaseout"]
    if "personal_exemption_phaseout" in rules:
        record["personalExemptionPhaseout"] = rules["personal_exemption_phaseout"]
    return record


def _validate_brackets(code: str, label: str, brackets: list[dict[str, float]], regime: str) -> None:
    if regime == "none":
        if brackets:
            msg = f"{code} ({label}): regime='none' must have empty brackets"
            raise ValueError(msg)
        return
    if not brackets or brackets[0]["floor"] != 0.0:
        msg = f"{code} ({label}): brackets must start at floor 0.0"
        raise ValueError(msg)
    for idx, br in enumerate(brackets):
        if br["rate"] < 0.0 or br["rate"] > MAX_STATUTORY_RATE:
            msg = f"{code} ({label}): rate out of bounds: {br['rate']}"
            raise ValueError(msg)
        if idx > 0 and (br["floor"] <= brackets[idx - 1]["floor"] or br["rate"] < brackets[idx - 1]["rate"]):
            msg = f"{code} ({label}): non-monotonic bracket at index {idx}"
            raise ValueError(msg)


def _validate_dataset(states: list[dict[str, Any]]) -> None:
    if len(states) != EXPECTED_JURISDICTION_COUNT or {s["code"] for s in states} != set(CODE_TO_NAME):
        msg = f"Expected exact 51 U.S. jurisdictions, got {len(states)}"
        raise ValueError(msg)
    counts = {"none": 0, "flat": 0, "progressive": 0}
    ss_taxing: set[str] = set()
    for s in states:
        counts[s["regime"]] += 1
        _validate_brackets(s["code"], "single", s["singleBrackets"], s["regime"])
        _validate_brackets(s["code"], "mfj", s["mfjBrackets"], s["regime"])
        for field in (
            "standardDeductionSingle",
            "standardDeductionMfj",
            "personalExemptionSingle",
            "personalExemptionMfj",
        ):
            if s[field]["kind"] != "none" and s[field]["amount"] < 0.0:
                msg = f"{s['code']}: negative {field}"
                raise ValueError(msg)
        if s["socialSecurityRule"]["type"] != "exempt":
            ss_taxing.add(s["code"])

    if (counts["none"], counts["flat"], counts["progressive"]) != (
        EXPECTED_NONE_COUNT,
        EXPECTED_FLAT_COUNT,
        EXPECTED_PROGRESSIVE_COUNT,
    ):
        msg = f"Unexpected regime counts: {counts}"
        raise ValueError(msg)
    if ss_taxing != EXPECTED_SS_TAXING_STATES:
        msg = f"Unexpected SS-taxing states: {sorted(ss_taxing)}"
        raise ValueError(msg)


def build_dataset(raw_by_code: dict[str, dict[str, Any]], rules_path: Path) -> dict[str, Any]:
    rules_doc = json.loads(rules_path.read_text(encoding="utf-8"))
    states = [_merge_state_record(raw_by_code[code], rules_doc["states"][code]) for code, _ in STATE_ORDER]
    _validate_dataset(states)
    return {
        "schemaVersion": "1.0.0",
        "taxYear": 2026,
        "sourceUrl": TAX_FOUNDATION_PAGE_URL,
        "sources": rules_doc["sources"],
        "states": states,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build 2026 U.S. state income tax JSON dataset.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Read committed CSV snapshot (default).")
    mode.add_argument("--live", action="store_true", help="Fetch Tax Foundation 2026 XLSX live.")
    mode.add_argument("--xlsx", type=Path, default=None, help="Parse a local Tax Foundation XLSX.")
    parser.add_argument("--check", action="store_true", help="Verify committed JSON matches output.")
    parser.add_argument("--out", type=Path, default=OUTPUT_JSON, help="Output JSON path.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.live:
        raw_by_code = _parse_tf_xlsx_to_raw(_download_xlsx(TAX_FOUNDATION_XLSX_URL))
        if not args.check:
            _write_snapshot_csv(raw_by_code, SNAPSHOT_CSV)
    elif args.xlsx is not None:
        raw_by_code = _parse_tf_xlsx_to_raw(args.xlsx.read_bytes())
        if not args.check:
            _write_snapshot_csv(raw_by_code, SNAPSHOT_CSV)
    else:
        raw_by_code = _read_snapshot_csv(SNAPSHOT_CSV)

    rendered = json.dumps(build_dataset(raw_by_code, RETIREMENT_RULES_JSON), indent=2) + "\n"
    if args.check:
        if not args.out.exists() or args.out.read_text(encoding="utf-8") != rendered:
            print(f"DRIFT: {args.out} does not match regenerated state tax dataset.", file=sys.stderr)
            return 1
        print(f"OK: {args.out} matches regenerated 2026 dataset (51 jurisdictions).")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered, encoding="utf-8")
    print(f"Wrote {args.out} (51 jurisdictions).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
