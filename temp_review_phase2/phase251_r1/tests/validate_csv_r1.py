"""
Strict RFC-4180 CSV Schema Validator for Phase 2.5.1-R1 deliverables.
Validates all CSV files under temp_review_phase2/phase251_r1/ using both
csv.reader and csv.DictReader, and enforces the allowed status enum on
audit_findings_closure.csv.
"""

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

ALLOWED_CLOSURE_STATUSES = frozenset({
    "FIXED_AND_TESTED",
    "FIXED_NOT_FULLY_TESTED",
    "OPEN",
    "NOT_APPLICABLE",
})


def validate_single_csv(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.reader(fh))
    if not rows:
        return {
            "file": path.name,
            "header_cols": 0,
            "data_rows": 0,
            "bad_column_count_rows": 0,
            "dictreader_extra_none_key_rows": 0,
            "dictreader_missing_none_val_rows": 0,
            "duplicate_headers": False,
            "empty_headers": True,
            "pass": False,
        }
    header = rows[0]
    exp_cols = len(header)
    empty_headers = any(h.strip() == "" for h in header)
    duplicate_headers = len(set(header)) != len(header)

    bad_rows: List[Dict[str, int]] = []
    for idx, r in enumerate(rows[1:], start=1):
        if len(r) != exp_cols:
            bad_rows.append({"row_idx_1based": idx, "got_cols": len(r), "expected_cols": exp_cols})

    extra_none_key = 0
    missing_none_val = 0
    with path.open("r", encoding="utf-8", newline="") as fh:
        dr = csv.DictReader(fh)
        for rec in dr:
            if None in rec:
                extra_none_key += 1
            if any(v is None for k, v in rec.items() if k is not None):
                missing_none_val += 1

    ok = (
        exp_cols > 0
        and not empty_headers
        and not duplicate_headers
        and len(bad_rows) == 0
        and extra_none_key == 0
        and missing_none_val == 0
    )
    return {
        "file": path.name,
        "header_cols": exp_cols,
        "data_rows": len(rows) - 1,
        "bad_column_count_rows": len(bad_rows),
        "bad_row_samples": bad_rows[:5],
        "dictreader_extra_none_key_rows": extra_none_key,
        "dictreader_missing_none_val_rows": missing_none_val,
        "duplicate_headers": duplicate_headers,
        "empty_headers": empty_headers,
        "pass": bool(ok),
    }


def validate_all_r1_csvs(out_dir: Path) -> Dict[str, Any]:
    csv_files = sorted(out_dir.glob("*.csv"))
    results = [validate_single_csv(p) for p in csv_files]

    closure_enum_ok = True
    closure_invalid_rows: List[Dict[str, str]] = []
    closure_path = out_dir / "audit_findings_closure.csv"
    if closure_path.exists():
        with closure_path.open("r", encoding="utf-8", newline="") as fh:
            for rec in csv.DictReader(fh):
                st = rec.get("status", "")
                if st not in ALLOWED_CLOSURE_STATUSES:
                    closure_enum_ok = False
                    closure_invalid_rows.append({"finding_id": rec.get("finding_id", ""), "status": st})

    all_pass = bool(results) and all(r["pass"] for r in results) and closure_enum_ok
    payload = {
        "phase251_r1_csv_count": len(results),
        "all_phase251_r1_csvs_pass": all_pass,
        "audit_closure_status_enum_valid": closure_enum_ok,
        "audit_closure_invalid_rows": closure_invalid_rows,
        "allowed_closure_statuses": sorted(ALLOWED_CLOSURE_STATUSES),
        "results": results,
    }
    (out_dir / "csv_schema_validation_r1.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    r1_dir = Path(__file__).resolve().parent.parent
    res = validate_all_r1_csvs(r1_dir)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if not res["all_phase251_r1_csvs_pass"]:
        raise SystemExit(1)
