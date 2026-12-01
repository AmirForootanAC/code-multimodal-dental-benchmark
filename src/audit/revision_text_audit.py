"""
Revision Text Leakage & Sanitization Audit (CPU-only, ~30-60s).

Saves all outputs to:
    results/audit/revision_text_audit/
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.multiclass import OneVsRestClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "results/six_label_patient_level_dataset/labeled_dataset.csv"
BACKUP_PATH = PROJECT_ROOT / "results/six_label_patient_level_dataset/labeled_dataset.csv.backup_before_text_cleaning"
OUTPUT_DIR = PROJECT_ROOT / "results/audit/revision_text_audit"

TEXT_FIELDS = [
    "chief_complaint",
    "present_illness",
    "past_medical_record",
    "examination",
]

LABEL_NAMES = [
    "label_caries",
    "label_gingivitis",
    "label_malocclusion",
    "label_pulpitis",
    "label_tooth_loss",
    "label_tooth_structure_loss",
]

DIRECT_TERMS = {
    "label_caries": ["caries", "dental caries", "tooth caries", "dental decay", "tooth decay", "carious"],
    "label_gingivitis": ["gingivitis", "gingival inflammation"],
    "label_malocclusion": ["malocclusion", "class i malocclusion", "class ii malocclusion", "class iii malocclusion", "malocclusion class i", "malocclusion class ii", "malocclusion class iii"],
    "label_pulpitis": ["pulpitis", "reversible pulpitis", "irreversible pulpitis", "pulpal inflammation"],
    "label_tooth_loss": ["tooth loss", "tooth lost", "missing tooth", "missing teeth", "tooth missing", "teeth missing", "edentulous", "edentulism"],
    "label_tooth_structure_loss": ["tooth structure loss", "loss of tooth structure", "tooth structural loss", "loss of dental structure"],
}

PROXY_TERMS = {
    "label_caries": ["cavity", "cavities", "decayed tooth", "decayed teeth", "decay", "decayed"],
    "label_gingivitis": ["gingival bleeding", "bleeding gums", "gum bleeding", "gingival swelling", "swollen gums", "gingival redness", "red gums", "bleeding on probing"],
    "label_malocclusion": ["crossbite", "overbite", "underbite", "open bite", "deep bite", "crowding", "spacing", "malaligned", "malalignment", "class i", "class ii", "class iii", "angle class"],
    "label_pulpitis": ["pulpal pain", "pulp pain", "pulp exposure", "spontaneous toothache", "spontaneous pain", "thermal sensitivity"],
    "label_tooth_loss": ["missing", "absent tooth", "absent teeth", "edentulous area", "extracted"],
    "label_tooth_structure_loss": ["attrition", "abrasion", "erosion", "fracture", "fractured tooth", "enamel loss", "dentin loss", "wear", "tooth wear", "chipped tooth", "defect"],
}

NEGATION_REGEX = re.compile(
    r"\b(?:no|not|without|denies|denied|absence of|free of|negative for)\s+(?:obvious\s+|significant\s+)?\b",
    flags=re.IGNORECASE,
)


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


def load_complete_case(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    mask = (
        df["photographs"].apply(is_non_empty)
        & df["radiographs"].apply(is_non_empty)
        & df[TEXT_FIELDS].apply(lambda r: any(is_non_empty(v) for v in r), axis=1)
    )
    return df.loc[mask].reset_index(drop=True)


def build_text(df: pd.DataFrame, fields: list[str]) -> pd.Series:
    return (
        df[fields]
        .fillna("")
        .astype(str)
        .apply(lambda r: " ".join(v.strip() for v in r if is_non_empty(v)), axis=1)
    )


def audit_residual_terms(df: pd.DataFrame) -> dict:
    combined = build_text(df, TEXT_FIELDS).apply(normalize_text)
    report = {}

    for label in LABEL_NAMES:
        direct_counter = Counter()
        proxy_counter = Counter()
        direct_pos = direct_neg = 0
        proxy_pos = proxy_neg = 0

        for idx, text in combined.items():
            y = int(df.loc[idx, label])
            d_hits = [t for t in DIRECT_TERMS[label] if contains_term(text, t)]
            p_hits = [t for t in PROXY_TERMS[label] if contains_term(text, t)]

            for t in d_hits:
                direct_counter[t] += 1
            for t in p_hits:
                proxy_counter[t] += 1

            if d_hits:
                if y == 1:
                    direct_pos += 1
                else:
                    direct_neg += 1
            if p_hits:
                if y == 1:
                    proxy_pos += 1
                else:
                    proxy_neg += 1

        report[label] = {
            "total_positives": int(df[label].sum()),
            "direct_rows_total": direct_pos + direct_neg,
            "direct_rows_pos": direct_pos,
            "direct_rows_neg": direct_neg,
            "direct_term_counts": dict(direct_counter.most_common()),
            "proxy_rows_total": proxy_pos + proxy_neg,
            "proxy_rows_pos": proxy_pos,
            "proxy_rows_neg": proxy_neg,
            "proxy_term_counts": dict(proxy_counter.most_common()),
        }
    return report


def run_tfidf_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    experiments = {
        "all_four_fields": TEXT_FIELDS,
        "without_examination": ["chief_complaint", "present_illness", "past_medical_record"],
        "only_examination": ["examination"],
        "only_chief_complaint": ["chief_complaint"],
        "only_present_illness": ["present_illness"],
        "only_past_medical_record": ["past_medical_record"],
    }

    train_df = df[df["split"] == "train"]
    test_df = df[df["split"] == "test"]
    y_train = train_df[LABEL_NAMES].astype(int).to_numpy()
    y_test = test_df[LABEL_NAMES].astype(int).to_numpy()

    summary_rows = []
    top_features_all = {}

    for exp_name, fields in experiments.items():
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True,
            max_features=50000,
        )
        x_tr = vec.fit_transform(build_text(train_df, fields))
        x_te = vec.transform(build_text(test_df, fields))

        clf = OneVsRestClassifier(
            LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", solver="liblinear", random_state=42)
        )
        clf.fit(x_tr, y_train)
        scores = clf.predict_proba(x_te)
        preds = (scores >= 0.5).astype(int)

        aucs = [roc_auc_score(y_test[:, i], scores[:, i]) for i in range(len(LABEL_NAMES))]
        pr_aucs = [average_precision_score(y_test[:, i], scores[:, i]) for i in range(len(LABEL_NAMES))]

        row = {
            "experiment": exp_name,
            "fields": " + ".join(fields),
            "test_macro_f1": float(f1_score(y_test, preds, average="macro", zero_division=0)),
            "test_micro_f1": float(f1_score(y_test, preds, average="micro", zero_division=0)),
            "test_macro_auroc": float(np.mean(aucs)),
            "test_macro_prauc": float(np.mean(pr_aucs)),
        }
        for i, lbl in enumerate(LABEL_NAMES):
            row[f"f1_{lbl.replace('label_', '')}"] = float(f1_score(y_test[:, i], preds[:, i], zero_division=0))
        summary_rows.append(row)

        if exp_name in {"all_four_fields", "without_examination", "only_examination"}:
            feat_names = np.array(vec.get_feature_names_out())
            exp_top = {}
            for i, lbl in enumerate(LABEL_NAMES):
                coefs = clf.estimators_[i].coef_[0]
                top_idx = np.argsort(coefs)[::-1][:15]
                exp_top[lbl] = [
                    {"term": str(feat_names[j]), "weight": round(float(coefs[j]), 4)}
                    for j in top_idx
                ]
            top_features_all[exp_name] = exp_top

    return pd.DataFrame(summary_rows), top_features_all


def audit_before_after_examples(clean_df: pd.DataFrame) -> dict:
    if not BACKUP_PATH.exists():
        return {"backup_found": False}

    raw_full = pd.read_csv(BACKUP_PATH)
    clean_full = pd.read_csv(DATASET_PATH)

    # Check rows that became empty after sanitization in the complete-case cohort
    clean_ids = set(clean_df["checkup_id"])
    raw_cc = raw_full[raw_full["checkup_id"].isin(clean_ids)].set_index("checkup_id")
    clean_cc = clean_full[clean_full["checkup_id"].isin(clean_ids)].set_index("checkup_id").loc[raw_cc.index]

    examples = []
    negation_affected = 0
    changed_rows = 0

    for cid in raw_cc.index:
        row_changed = False
        for col in TEXT_FIELDS:
            before = "" if pd.isna(raw_cc.loc[cid, col]) else str(raw_cc.loc[cid, col])
            after = "" if pd.isna(clean_cc.loc[cid, col]) else str(clean_cc.loc[cid, col])
            if before.strip() != after.strip():
                row_changed = True
                if NEGATION_REGEX.search(before):
                    negation_affected += 1
                if len(examples) < 10:
                    examples.append({
                        "field": col,
                        "labels": [l.replace("label_", "") for l in LABEL_NAMES if int(clean_cc.loc[cid, l]) == 1],
                        "before": before[:400],
                        "after": after[:400],
                    })
        if row_changed:
            changed_rows += 1

    # Check how many visits in the full dataset became empty in ALL 4 text fields after sanitization
    raw_has_text = raw_full[TEXT_FIELDS].apply(lambda r: any(is_non_empty(v) for v in r), axis=1)
    clean_has_text = clean_full[TEXT_FIELDS].apply(lambda r: any(is_non_empty(v) for v in r), axis=1)
    became_empty_all = int((raw_has_text & ~clean_has_text).sum())

    return {
        "backup_found": True,
        "complete_case_rows_modified_by_sanitization": changed_rows,
        "modified_fields_containing_negation_cue": negation_affected,
        "full_dataset_visits_emptied_by_sanitization": became_empty_all,
        "examples": examples,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_complete_case(DATASET_PATH)
    print(f"Loaded complete-case cohort: {len(df)} visits")

    residual_report = audit_residual_terms(df)
    summary_df, top_features = run_tfidf_audit(df)
    before_after = audit_before_after_examples(df)

    summary_df.to_csv(OUTPUT_DIR / "tfidf_field_ablation.csv", index=False)
    with open(OUTPUT_DIR / "residual_terms_audit.json", "w", encoding="utf-8") as f:
        json.dump(residual_report, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "top_tfidf_features.json", "w", encoding="utf-8") as f:
        json.dump(top_features, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "sanitization_before_after.json", "w", encoding="utf-8") as f:
        json.dump(before_after, f, indent=2, ensure_ascii=False)

    print("\n=== 1. RESIDUAL DIRECT TERMS IN CURRENT SANITIZED DATASET ===")
    for lbl, info in residual_report.items():
        print(f"{lbl:<28} | direct_rows={info['direct_rows_total']:>4} (pos={info['direct_rows_pos']}, neg={info['direct_rows_neg']}) | terms={info['direct_term_counts']}")

    print("\n=== 2. TF-IDF FIELD ABLATION (TEST SET) ===")
    cols = ["experiment", "test_macro_f1", "test_micro_f1", "test_macro_auroc", "test_macro_prauc"]
    print(summary_df[cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== 3. TOP 8 TF-IDF FEATURES (ALL 4 FIELDS) ===")
    for lbl, feats in top_features["all_four_fields"].items():
        top_str = ", ".join(f"{x['term']}({x['weight']})" for x in feats[:8])
        print(f"{lbl:<28}: {top_str}")

    print(f"\nAll outputs saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()