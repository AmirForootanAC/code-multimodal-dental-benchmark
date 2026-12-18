"""
Round 2 Revision Diagnostic Audit — Phase 1 (Local CPU, ~15–30 seconds).

Covers Phase 1 items from Revision_Round2_Master_Plan_v1.docx:
  - Step 1.1 (R1-1): Compare saved configs/metadata of primary seed 42 runs
                     (train.py) vs Phase 3 ablation/multiseed runs.
  - Step 1.2a (R1-2): Print ALL 15 visits matched by revision_text_audit.py for
                      residual tooth-loss expressions (normalized vs raw text vs
                      pre-sanitization backup) + check gap-tolerant tooth-number
                      regex counts.
  - Step 1.2b (R2-1): Inspect radiograph filenames/metadata to check whether
                      panoramic / periapical / CBCT subtypes can be separated.
  - Step 1.2c (R1-3): Compute EXACT unique patient counts and patient overlap
                      between included (n=4,195) and excluded (n=4,580) visits.
  - Step 1.3 (R1-2): Inventory local Python scripts under src/ (especially
                     dataset/label/sanitization scripts) and check README.md.

Outputs saved to:
    results/revision/round2_audit_v1/
        round2_audit_summary.json
        tooth_loss_15_matches_detailed.csv
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd


# =============================================================================
# Auto-detect Project Root
# =============================================================================

def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "results" / "six_label_patient_level_dataset" / "labeled_dataset.csv").exists():
            return parent
        if (parent / "src" / "baseline" / "final_linear_v4" / "config.py").exists():
            return parent
    return here.parents[2]


PROJECT_ROOT = find_project_root()
DATASET_PATH = PROJECT_ROOT / "results" / "six_label_patient_level_dataset" / "labeled_dataset.csv"
BACKUP_PATH = PROJECT_ROOT / "results" / "six_label_patient_level_dataset" / "labeled_dataset.csv.backup_before_text_cleaning"
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "COde-Dataset"
V4_RESULTS_ROOT = PROJECT_ROOT / "results" / "baseline" / "final_linear_v4"
PHASE3_ROOT = PROJECT_ROOT / "results" / "revision" / "phase3"
OUTPUT_DIR = PROJECT_ROOT / "results" / "revision" / "round2_audit_v1"

TEXT_FIELDS = [
    "chief_complaint",
    "present_illness",
    "past_medical_record",
    "examination",
]

TOOTH_LOSS_DIRECT_TERMS = [
    "tooth loss",
    "tooth lost",
    "missing tooth",
    "missing teeth",
    "tooth missing",
    "teeth missing",
    "edentulous",
    "edentulism",
]

GAP_TOLERANT_TOOTH_LOSS_PATTERNS = {
    "tooth_num_is_was_are_missing": re.compile(
        r"\b(?:tooth|teeth)\s+[0-9,\s/&and-]+?\s+(?:is|was|are|were)\s+missing\b",
        flags=re.IGNORECASE,
    ),
    "missing_intervening_tooth": re.compile(
        r"\bmissing\s+(?:[a-z0-9-]+\s+){1,4}(?:tooth|teeth)\b",
        flags=re.IGNORECASE,
    ),
    "tooth_intervening_missing": re.compile(
        r"\b(?:tooth|teeth)\s+(?:[a-z0-9-]+\s+){1,4}missing\b",
        flags=re.IGNORECASE,
    ),
}


def is_non_empty(value) -> bool:
    if pd.isna(value):
        return False
    text = str(value).strip()
    return text != "" and text.lower() not in {"nan", "none", "null"}


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)
    text = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def contains_term(norm_text: str, term: str) -> bool:
    norm_term = normalize_text(term)
    if not norm_term:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(norm_term) + r"(?![a-z0-9])"
    return re.search(pattern, norm_text) is not None


def extract_context(text: str, pattern: str, window: int = 70) -> list[str]:
    snippets = []
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        s = max(0, m.start() - window)
        e = min(len(text), m.end() + window)
        snippets.append(text[s:e])
    return snippets


def parse_images(value) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


# =============================================================================
# 1. Audit the 15 Tooth-Loss Matches (R1-2)
# =============================================================================

def audit_tooth_loss_15(df_full: pd.DataFrame) -> dict:
    mask_cc = (
        df_full["photographs"].apply(is_non_empty)
        & df_full["radiographs"].apply(is_non_empty)
        & df_full[TEXT_FIELDS].apply(lambda r: any(is_non_empty(v) for v in r), axis=1)
    )
    cc = df_full.loc[mask_cc].copy().reset_index(drop=True)

    backup_by_cid = None
    if BACKUP_PATH.exists():
        raw_df = pd.read_csv(BACKUP_PATH)
        backup_by_cid = raw_df.set_index("checkup_id")

    combined_raw = cc[TEXT_FIELDS].fillna("").astype(str).apply(
        lambda r: " ".join(v.strip() for v in r if is_non_empty(v)), axis=1
    )
    combined_norm = combined_raw.apply(normalize_text)

    matched_rows = []
    term_counter = Counter()
    reason_counter = Counter()

    for idx, norm_txt in combined_norm.items():
        hits = [t for t in TOOTH_LOSS_DIRECT_TERMS if contains_term(norm_txt, t)]
        if not hits:
            continue

        row = cc.loc[idx]
        cid = row["checkup_id"]
        raw_concat = combined_raw.loc[idx]
        for h in hits:
            term_counter[h] += 1

        # Determine WHY each hit matched after normalize_text()
        per_field_hits = {}
        raw_regex_exact_in_field = False
        norm_in_single_field = False

        for col in TEXT_FIELDS:
            val = "" if pd.isna(row[col]) else str(row[col])
            val_norm = normalize_text(val)
            f_hits = [t for t in hits if contains_term(val_norm, t)]
            if f_hits:
                norm_in_single_field = True
                per_field_hits[col] = {
                    "hits": f_hits,
                    "sanitized_text": val,
                    "raw_before_sanitization": (
                        str(backup_by_cid.loc[cid, col])
                        if (backup_by_cid is not None and cid in backup_by_cid.index and pd.notna(backup_by_cid.loc[cid, col]))
                        else None
                    ),
                }
                for h in f_hits:
                    if re.search(r"\b" + re.escape(h).replace(r"\ ", r"\s+") + r"\b", val, flags=re.IGNORECASE):
                        raw_regex_exact_in_field = True

        if raw_regex_exact_in_field:
            mechanism = "exact_contiguous_in_sanitized_field"
        elif norm_in_single_field:
            mechanism = "punctuation_or_hyphen_stripped_within_field"
        else:
            mechanism = "cross_field_concatenation_boundary"
        reason_counter[mechanism] += 1

        norm_snippets = []
        for h in hits:
            pat = r"(?<![a-z0-9])" + re.escape(normalize_text(h)) + r"(?![a-z0-9])"
            norm_snippets.extend(extract_context(norm_txt, pat, window=60))

        matched_rows.append(
            {
                "checkup_id": str(cid),
                "split": str(row["split"]),
                "label_tooth_loss": int(row["label_tooth_loss"]),
                "matched_terms": "; ".join(hits),
                "mechanism": mechanism,
                "matched_fields": "; ".join(per_field_hits.keys()) if per_field_hits else "CROSS_FIELD_BOUNDARY",
                "norm_context": " || ".join(norm_snippets[:3]),
                "raw_concat_sanitized": raw_concat[:500],
                "per_field_detail": per_field_hits,
            }
        )

    # Also evaluate gap-tolerant patterns on raw sanitized concatenated text
    gap_summary = {}
    for pname, pregex in GAP_TOLERANT_TOOTH_LOSS_PATTERNS.items():
        pos_cnt = neg_cnt = 0
        examples = []
        for idx, raw_txt in combined_raw.items():
            m = pregex.search(raw_txt)
            if m:
                y = int(cc.loc[idx, "label_tooth_loss"])
                if y == 1:
                    pos_cnt += 1
                else:
                    neg_cnt += 1
                if len(examples) < 5:
                    examples.append({
                        "checkup_id": str(cc.loc[idx, "checkup_id"]),
                        "label_tooth_loss": y,
                        "matched_span": m.group(0),
                    })
        gap_summary[pname] = {
            "total_visits": pos_cnt + neg_cnt,
            "pos_visits": pos_cnt,
            "neg_visits": neg_cnt,
            "sample_matches": examples,
        }

    # Save CSV of the matched rows
    csv_rows = [{k: v for k, v in r.items() if k != "per_field_detail"} for r in matched_rows]
    pd.DataFrame(csv_rows).to_csv(OUTPUT_DIR / "tooth_loss_15_matches_detailed.csv", index=False)

    return {
        "total_complete_case_visits": int(len(cc)),
        "total_matched_visits": int(len(matched_rows)),
        "pos_matched_visits": int(sum(r["label_tooth_loss"] == 1 for r in matched_rows)),
        "neg_matched_visits": int(sum(r["label_tooth_loss"] == 0 for r in matched_rows)),
        "term_counts": dict(term_counter),
        "mechanism_breakdown": dict(reason_counter),
        "matched_rows": matched_rows,
        "gap_tolerant_check_on_raw_sanitized_text": gap_summary,
    }


# =============================================================================
# 2. Exact Patient Overlap Between Included and Excluded Visits (R1-3)
# =============================================================================

def audit_table_s2_overlap(df_full: pd.DataFrame) -> dict:
    has_p = df_full["photographs"].apply(is_non_empty)
    has_r = df_full["radiographs"].apply(is_non_empty)
    has_t = df_full[TEXT_FIELDS].notna().any(axis=1)
    cc_mask = has_p & has_r & has_t

    inc_df = df_full.loc[cc_mask]
    exc_df = df_full.loc[~cc_mask]

    p_all = set(df_full["patient_id"].astype(str))
    p_inc = set(inc_df["patient_id"].astype(str))
    p_exc = set(exc_df["patient_id"].astype(str))
    p_both = p_inc & p_exc

    per_split = {}
    for sp in ("train", "validation", "test"):
        sp_inc = set(inc_df[inc_df["split"] == sp]["patient_id"].astype(str))
        sp_exc = set(exc_df[exc_df["split"] == sp]["patient_id"].astype(str))
        per_split[sp] = {
            "included_visits": int((inc_df["split"] == sp).sum()),
            "included_patients": len(sp_inc),
            "excluded_visits": int((exc_df["split"] == sp).sum()),
            "excluded_patients": len(sp_exc),
            "overlapping_patients_in_both": len(sp_inc & sp_exc),
        }

    return {
        "total_visits": int(len(df_full)),
        "total_unique_patients": len(p_all),
        "included_visits": int(len(inc_df)),
        "included_unique_patients": len(p_inc),
        "excluded_visits": int(len(exc_df)),
        "excluded_unique_patients": len(p_exc),
        "exact_patients_in_both_included_and_excluded": len(p_both),
        "only_included_patients": len(p_inc - p_exc),
        "only_excluded_patients": len(p_exc - p_inc),
        "per_split_overlap": per_split,
    }


# =============================================================================
# 3. Radiograph Subtype Metadata Inspection (R2-1)
# =============================================================================

def audit_radiograph_metadata(df_full: pd.DataFrame) -> dict:
    has_p = df_full["photographs"].apply(is_non_empty)
    has_r = df_full["radiographs"].apply(is_non_empty)
    has_t = df_full[TEXT_FIELDS].notna().any(axis=1)
    cc_df = df_full.loc[has_p & has_r & has_t]

    all_radio_files = []
    for val in cc_df["radiographs"]:
        all_radio_files.extend(parse_images(val))

    ext_counts = Counter(Path(f).suffix.lower() for f in all_radio_files)
    parent_counts = Counter(str(Path(f).parent) for f in all_radio_files)
    token_counts = Counter()
    for f in all_radio_files:
        stem = Path(f).stem.lower()
        for kw in ("pano", "opg", "peri", "cbct", "ct", "ceph", "xray", "x-ray", "radio", "bitewing"):
            if kw in stem:
                token_counts[kw] += 1

    # Check raw dataset directory for any auxiliary metadata files
    raw_meta_files = []
    if RAW_DATA_DIR.exists():
        for p in sorted(RAW_DATA_DIR.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".csv", ".json", ".jsonl", ".parquet", ".xlsx", ".tsv", ".txt", ".md"}:
                raw_meta_files.append(str(p.relative_to(PROJECT_ROOT)))
                if len(raw_meta_files) >= 30:
                    break

    return {
        "labeled_csv_columns": list(df_full.columns),
        "complete_case_total_radiographs": len(all_radio_files),
        "sample_radiograph_entries": all_radio_files[:15],
        "extension_counts": dict(ext_counts),
        "parent_folder_counts": dict(parent_counts.most_common(10)),
        "subtype_keyword_hits_in_filenames": dict(token_counts),
        "raw_dataset_metadata_files_found": raw_meta_files,
    }


# =============================================================================
# 4. Compare Primary Seed 42 (train.py) vs Phase 3 Ablation/Multiseed (R1-1)
# =============================================================================

def audit_seed42_differences() -> dict:
    info = {}

    for scen in ("text_only", "full_multimodal"):
        p = V4_RESULTS_ROOT / scen / "final_results.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            info[f"primary_{scen}_seed42"] = {
                "best_epoch": d.get("best_epoch"),
                "best_val_macro_f1": d.get("best_validation_macro_f1"),
                "test_macro_f1_05": d.get("test_default", {}).get("macro_f1"),
                "elapsed_seconds": d.get("elapsed_seconds"),
                "config": d.get("config", {}),
            }

    ab_p = PHASE3_ROOT / "part_b_ablation" / "full_gpmb_synergy_seed42" / "final_results.json"
    if ab_p.exists():
        d = json.loads(ab_p.read_text(encoding="utf-8"))
        info["phase3_ablation_full_seed42"] = {
            "best_epoch": d.get("best_epoch"),
            "best_val_macro_f1": d.get("best_validation_macro_f1"),
            "test_macro_f1_05": d.get("test_default", {}).get("macro_f1"),
            "elapsed_seconds": d.get("elapsed_seconds"),
            "seed": d.get("seed"),
            "extra_meta": d.get("extra_meta"),
        }

    return info


# =============================================================================
# 5. Inventory Local src/ Scripts & README.md (R1-2)
# =============================================================================

def audit_repo_inventory() -> dict:
    py_files = []
    src_dir = PROJECT_ROOT / "src"
    if src_dir.exists():
        for p in sorted(src_dir.rglob("*.py")):
            py_files.append(str(p.relative_to(PROJECT_ROOT)))

    data_related = [
        str(p.relative_to(PROJECT_ROOT))
        for p in sorted(PROJECT_ROOT.rglob("*.py"))
        if any(k in p.name.lower() for k in ("sanit", "cohort", "label", "split", "clean", "data"))
        and ".venv" not in p.parts
        and "venv" not in p.parts
    ]

    readme_path = PROJECT_ROOT / "README.md"
    readme_checks = {"exists": readme_path.exists()}
    if readme_path.exists():
        txt = readme_path.read_text(encoding="utf-8", errors="replace")
        readme_checks["mentions_16_patterns"] = bool(re.search(r"\b16\b.*pattern", txt, re.IGNORECASE))
        readme_checks["mentions_17_patterns"] = bool(re.search(r"\b17\b.*pattern", txt, re.IGNORECASE))
        readme_checks["mentions_task_all"] = "--task all" in txt
        readme_checks["mentions_src_data"] = "src/data" in txt

    return {
        "project_root": str(PROJECT_ROOT),
        "src_py_files": py_files,
        "all_data_sanitization_related_py_files": data_related[:40],
        "readme_checks": readme_checks,
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    print(f"DATASET_PATH: {DATASET_PATH} (exists={DATASET_PATH.exists()})")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    df_full = pd.read_csv(DATASET_PATH)

    res_tl15 = audit_tooth_loss_15(df_full)
    res_s2 = audit_table_s2_overlap(df_full)
    res_rad = audit_radiograph_metadata(df_full)
    res_s42 = audit_seed42_differences()
    res_repo = audit_repo_inventory()

    summary = {
        "r1_2_tooth_loss_15_audit": res_tl15,
        "r1_3_table_s2_patient_overlap": res_s2,
        "r2_1_radiograph_metadata": res_rad,
        "r1_1_seed42_config_comparison": res_s42,
        "r1_2_repo_inventory": res_repo,
    }
    out_json = OUTPUT_DIR / "round2_audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print("1. R1-2: TOOTH LOSS RESIDUAL MATCHES (EXACT REVISION_TEXT_AUDIT LOGIC)")
    print("=" * 78)
    print(
        f"Matched visits: {res_tl15['total_matched_visits']} "
        f"(pos={res_tl15['pos_matched_visits']}, neg={res_tl15['neg_matched_visits']})"
    )
    print(f"Term counts:    {res_tl15['term_counts']}")
    print(f"Mechanisms:     {res_tl15['mechanism_breakdown']}")
    print("\nDetailed rows:")
    for i, r in enumerate(res_tl15["matched_rows"], 1):
        print(
            f"  [{i:02d}] cid={r['checkup_id']} | split={r['split']} | y={r['label_tooth_loss']} | "
            f"terms={r['matched_terms']} | mech={r['mechanism']} | fields={r['matched_fields']}"
        )
        print(f"       norm_ctx: {r['norm_context'][:180]}")

    print("\nGap-tolerant regex counts on raw sanitized text:")
    for k, v in res_tl15["gap_tolerant_check_on_raw_sanitized_text"].items():
        print(f"  {k:<32}: total={v['total_visits']} (pos={v['pos_visits']}, neg={v['neg_visits']})")

    print("\n" + "=" * 78)
    print("2. R1-3: EXACT PATIENT OVERLAP IN TABLE S2")
    print("=" * 78)
    print(f"Total patients:    {res_s2['total_unique_patients']} ({res_s2['total_visits']} visits)")
    print(f"Included patients: {res_s2['included_unique_patients']} ({res_s2['included_visits']} visits)")
    print(f"Excluded patients: {res_s2['excluded_unique_patients']} ({res_s2['excluded_visits']} visits)")
    print(f"EXACT OVERLAP (in BOTH included & excluded): {res_s2['exact_patients_in_both_included_and_excluded']}")
    for sp, d in res_s2["per_split_overlap"].items():
        print(f"  {sp:<10}: inc={d['included_patients']} pts, exc={d['excluded_patients']} pts, overlap={d['overlapping_patients_in_both']} pts")

    print("\n" + "=" * 78)
    print("3. R2-1: RADIOGRAPH SUBTYPE METADATA CHECK")
    print("=" * 78)
    print(f"Total complete-case radiographs: {res_rad['complete_case_total_radiographs']}")
    print(f"Sample filenames: {res_rad['sample_radiograph_entries'][:6]}")
    print(f"Subtype keyword hits in filenames: {res_rad['subtype_keyword_hits_in_filenames']}")
    print(f"Raw metadata files found: {res_rad['raw_dataset_metadata_files_found'][:10]}")

    print("\n" + "=" * 78)
    print("4. R1-2: LOCAL REPO & src/data INVENTORY")
    print("=" * 78)
    print(f"README checks: {res_repo['readme_checks']}")
    print("Data/sanitization Python files found locally:")
    for f in res_repo["all_data_sanitization_related_py_files"]:
        print(f"  - {f}")

    print(f"\n[DONE] Full JSON saved to: {out_json}")
    print(f"[DONE] 15-match CSV saved to: {OUTPUT_DIR / 'tooth_loss_15_matches_detailed.csv'}")


if __name__ == "__main__":
    main()
