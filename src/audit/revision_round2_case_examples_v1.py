"""
Round 2 Revision — Phase 3, Step 3.1 (R2-6):
Extract De-identified Representative Success & Failure Test Cases (n=633)
for Supplementary Table S11 (CPU-only, no retraining).

Uses primary Table 7 No-TTA cached logits:
  - results/revision/phase2_evaluation/logits_cache/text_only_none.npz
  - results/revision/phase2_evaluation/logits_cache/full_multimodal_none.npz
  - results/revision/phase2_evaluation/logits_cache/image_xray_none.npz (diagnostic visual-only reference)

Cross-checks stability against homogeneous 3-seed phase3_v2 runs (seeds 42, 123, 2026)
if available in results/revision/phase3_v2/part_c_multiseed/.

Outputs saved to:
  results/revision/round2_case_examples_v1/
    - case_examples_candidates.json
    - case_examples_candidates.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for parent in [here.parent, *here.parents]:
        if (parent / "results" / "six_label_patient_level_dataset" / "labeled_dataset.csv").exists():
            return parent
    return here.parents[2]


PROJECT_ROOT = find_project_root()
DATASET_PATH = PROJECT_ROOT / "results" / "six_label_patient_level_dataset" / "labeled_dataset.csv"
CACHE_DIR = PROJECT_ROOT / "results" / "revision" / "phase2_evaluation" / "logits_cache"
PHASE3_V2_MS = PROJECT_ROOT / "results" / "revision" / "phase3_v2" / "part_c_multiseed"
OUTPUT_DIR = PROJECT_ROOT / "results" / "revision" / "round2_case_examples_v1"

TEXT_FIELDS = [
    "chief_complaint",
    "present_illness",
    "past_medical_record",
    "examination",
]

LABEL_COLS = [
    "label_caries",
    "label_gingivitis",
    "label_malocclusion",
    "label_pulpitis",
    "label_tooth_loss",
    "label_tooth_structure_loss",
]

LABEL_SHORT = [
    "Caries",
    "Gingivitis",
    "Malocclusion",
    "Pulpitis",
    "Tooth Loss",
    "Tooth Struct. Loss",
]


def is_non_empty(value) -> bool:
    if pd.isna(value):
        return False
    text = str(value).strip()
    return text != "" and text.lower() not in {"nan", "none", "null"}


def parse_images(value) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))


def active_labels(vec: np.ndarray) -> list[str]:
    return [LABEL_SHORT[i] for i in range(len(LABEL_SHORT)) if int(vec[i]) == 1]


def fmt_probs(prob_vec: np.ndarray, y_vec: np.ndarray, pred_vec: np.ndarray) -> str:
    parts = []
    for i, name in enumerate(LABEL_SHORT):
        if y_vec[i] == 1 or pred_vec[i] == 1 or prob_vec[i] >= 0.35:
            mark = ""
            if y_vec[i] == 1 and pred_vec[i] == 1:
                mark = "[TP]"
            elif y_vec[i] == 1 and pred_vec[i] == 0:
                mark = "[FN]"
            elif y_vec[i] == 0 and pred_vec[i] == 1:
                mark = "[FP]"
            parts.append(f"{name}={prob_vec[i]:.3f}{mark}")
    return "; ".join(parts) if parts else "all < 0.35"


def build_sanitized_summary(row: pd.Series, max_chars: int = 380) -> str:
    field_tags = [
        ("chief_complaint", "CC"),
        ("present_illness", "PI"),
        ("past_medical_record", "PMR"),
        ("examination", "Exam"),
    ]
    parts = []
    for col, tag in field_tags:
        if is_non_empty(row[col]):
            txt = " ".join(str(row[col]).split())
            parts.append(f"{tag}: {txt}")
    full = " | ".join(parts)
    if len(full) > max_chars:
        return full[: max_chars - 3].rstrip() + "..."
    return full


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load complete-case test split
    df = pd.read_csv(DATASET_PATH)
    cc_mask = (
        df["photographs"].apply(is_non_empty)
        & df["radiographs"].apply(is_non_empty)
        & df[TEXT_FIELDS].apply(lambda r: any(is_non_empty(v) for v in r), axis=1)
    )
    test_df = df.loc[cc_mask & (df["split"] == "test")].reset_index(drop=True)
    y_true = test_df[LABEL_COLS].astype(np.int8).to_numpy()
    assert len(test_df) == 633, f"Expected 633 test visits, got {len(test_df)}"

    # 2. Load primary Table 7 No-TTA cached logits
    z_to = np.load(CACHE_DIR / "text_only_none.npz")
    z_fm = np.load(CACHE_DIR / "full_multimodal_none.npz")
    assert np.array_equal(z_to["test_labels"].astype(np.int8), y_true), "text_only_none label mismatch!"
    assert np.array_equal(z_fm["test_labels"].astype(np.int8), y_true), "full_multimodal_none label mismatch!"

    p_to = sigmoid(z_to["test_logits"].astype(np.float64))
    p_fm = sigmoid(z_fm["test_logits"].astype(np.float64))
    pred_to = (p_to >= 0.5).astype(np.int8)
    pred_fm = (p_fm >= 0.5).astype(np.int8)

    p_pr = None
    pr_path = CACHE_DIR / "image_xray_none.npz"
    if pr_path.exists():
        z_pr = np.load(pr_path)
        if np.array_equal(z_pr["test_labels"].astype(np.int8), y_true):
            p_pr = sigmoid(z_pr["test_logits"].astype(np.float64))

    em_to = (pred_to == y_true).all(axis=1)
    em_fm = (pred_fm == y_true).all(axis=1)

    print("=== PRIMARY TABLE 7 (No-TTA) VERIFICATION ON TEST SET (n=633) ===")
    for name, probs, preds, em in [
        ("text_only_none", p_to, pred_to, em_to),
        ("full_multimodal_none", p_fm, pred_fm, em_fm),
    ]:
        mf1 = f1_score(y_true, preds, average="macro", zero_division=0)
        auroc = roc_auc_score(y_true, probs, average="macro")
        print(f"  {name:<22}: Macro-F1={mf1:.4f} | AUROC={auroc:.4f} | Exact-Match={em.mean():.4f} ({int(em.sum())}/633)")

    # 3. Cross-check with 3 homogeneous phase3_v2 seeds (42, 123, 2026)
    p3_fm_em_count = np.zeros(len(test_df), dtype=int)
    p3_to_em_count = np.zeros(len(test_df), dtype=int)
    p3_rescue_count = np.zeros(len(test_df), dtype=int)
    p3_seeds_loaded = []
    for sd in (42, 123, 2026):
        f_fm = PHASE3_V2_MS / f"full_multimodal_seed{sd}" / "test_logits.npy"
        f_to = PHASE3_V2_MS / f"text_only_seed{sd}" / "test_logits.npy"
        if f_fm.exists() and f_to.exists():
            pf = (sigmoid(np.load(f_fm)) >= 0.5).astype(np.int8)
            pt = (sigmoid(np.load(f_to)) >= 0.5).astype(np.int8)
            ef = (pf == y_true).all(axis=1)
            et = (pt == y_true).all(axis=1)
            p3_fm_em_count += ef.astype(int)
            p3_to_em_count += et.astype(int)
            p3_rescue_count += (ef & (~et)).astype(int)
            p3_seeds_loaded.append(sd)

    print(f"Loaded phase3_v2 multi-seed cross-check: seeds={p3_seeds_loaded}")
    print(
        f"Primary Table 7 exact-match breakdown: "
        f"both_right={int((em_fm & em_to).sum())}, "
        f"fm_rescues_to={int((em_fm & ~em_to).sum())}, "
        f"to_beats_fm={int((~em_fm & em_to).sum())}, "
        f"both_wrong={int((~em_fm & ~em_to).sum())}"
    )

    def build_record(idx: int, category: str, score: float) -> dict:
        row = test_df.iloc[idx]
        y = y_true[idx]
        pt = pred_to[idx]
        pf = pred_fm[idx]
        diff_labels = [LABEL_SHORT[i] for i in range(6) if pt[i] != pf[i]]
        text_full = build_sanitized_summary(row, max_chars=900)
        text_short = build_sanitized_summary(row, max_chars=300)
        return {
            "category": category,
            "rank_score": round(float(score), 4),
            "test_idx": int(idx),
            "checkup_id_local_only": str(row["checkup_id"]),
            "age": None if pd.isna(row.get("age")) else float(row["age"]),
            "gender": None if pd.isna(row.get("gender")) else str(row["gender"]),
            "n_photos": len(parse_images(row["photographs"])),
            "n_radiographs": len(parse_images(row["radiographs"])),
            "n_true_labels": int(y.sum()),
            "ground_truth": active_labels(y) or ["None (all negative)"],
            "text_only_pred": active_labels(pt) or ["None"],
            "full_mm_pred": active_labels(pf) or ["None"],
            "disagreement_labels": diff_labels,
            "text_only_probs": {LABEL_SHORT[i]: round(float(p_to[idx, i]), 4) for i in range(6)},
            "full_mm_probs": {LABEL_SHORT[i]: round(float(p_fm[idx, i]), 4) for i in range(6)},
            "visual_only_pr_probs": (
                {LABEL_SHORT[i]: round(float(p_pr[idx, i]), 4) for i in range(6)} if p_pr is not None else None
            ),
            "text_only_prob_str": fmt_probs(p_to[idx], y, pt),
            "full_mm_prob_str": fmt_probs(p_fm[idx], y, pf),
            "p3_v2_fm_em_seeds": f"{int(p3_fm_em_count[idx])}/{len(p3_seeds_loaded)}",
            "p3_v2_to_em_seeds": f"{int(p3_to_em_count[idx])}/{len(p3_seeds_loaded)}",
            "p3_v2_rescue_seeds": f"{int(p3_rescue_count[idx])}/{len(p3_seeds_loaded)}",
            "sanitized_text_short": text_short,
            "sanitized_text_full": text_full,
        }

    # 4. Select candidate pools for each category
    candidates = []

    # Category A: Multimodal rescues Text-Only (em_fm=True, em_to=False)
    idx_a = np.where(em_fm & (~em_to))[0]
    scored_a = []
    for i in idx_a:
        err_mask = pred_to[i] != y_true[i]
        gain = float(np.mean(np.abs(p_fm[i, err_mask] - p_to[i, err_mask])))
        text_len = len(build_sanitized_summary(test_df.iloc[i], max_chars=2000))
        len_bonus = 0.25 if 80 <= text_len <= 450 else 0.0
        rare_bonus = 0.2 if any(err_mask[j] for j in (0, 3, 4, 5)) else 0.0
        score = 2.0 * p3_rescue_count[i] + 1.5 * gain + len_bonus + rare_bonus
        scored_a.append((score, i))
    scored_a.sort(reverse=True)
    for sc, i in scored_a[:10]:
        candidates.append(build_record(int(i), "A_multimodal_rescues_text_only", sc))

    # Category B: Concurrent multi-label success (n_true >= 2, em_fm=True)
    idx_b = np.where(em_fm & (y_true.sum(axis=1) >= 2))[0]
    scored_b = []
    for i in idx_b:
        pos_min_p = float(p_fm[i, y_true[i] == 1].min())
        neg_max_p = float(p_fm[i, y_true[i] == 0].max()) if (y_true[i] == 0).any() else 0.0
        margin = pos_min_p - neg_max_p
        n_lbl = int(y_true[i].sum())
        text_len = len(build_sanitized_summary(test_df.iloc[i], max_chars=2000))
        len_bonus = 0.25 if 80 <= text_len <= 450 else 0.0
        score = 1.5 * n_lbl + 1.0 * p3_fm_em_count[i] + margin + len_bonus
        scored_b.append((score, i))
    scored_b.sort(reverse=True)
    for sc, i in scored_b[:6]:
        candidates.append(build_record(int(i), "B_multilabel_success", sc))

    # Category C1: Shared failure (both wrong)
    idx_c1 = np.where((~em_fm) & (~em_to))[0]
    scored_c1 = []
    for i in idx_c1:
        tsl_err = int((pred_fm[i, 5] != y_true[i, 5]))
        any_fn = int(((y_true[i] == 1) & (pred_fm[i] == 0)).any())
        p3_both_wrong = len(p3_seeds_loaded) - int(p3_fm_em_count[i])
        text_len = len(build_sanitized_summary(test_df.iloc[i], max_chars=2000))
        len_bonus = 0.25 if 80 <= text_len <= 450 else 0.0
        score = 2.0 * tsl_err + 1.0 * any_fn + 0.8 * p3_both_wrong + len_bonus
        scored_c1.append((score, i))
    scored_c1.sort(reverse=True)
    for sc, i in scored_c1[:8]:
        candidates.append(build_record(int(i), "C1_shared_failure_both_wrong", sc))

    # Category C2: Multimodal fails where Text-Only succeeds
    idx_c2 = np.where((~em_fm) & em_to)[0]
    scored_c2 = []
    for i in idx_c2:
        err_mask = pred_fm[i] != y_true[i]
        gap = float(np.mean(np.abs(p_fm[i, err_mask] - p_to[i, err_mask])))
        p3_fm_wrong = len(p3_seeds_loaded) - int(p3_fm_em_count[i])
        text_len = len(build_sanitized_summary(test_df.iloc[i], max_chars=2000))
        len_bonus = 0.25 if 80 <= text_len <= 450 else 0.0
        score = 1.2 * p3_fm_wrong + 1.5 * gap + len_bonus
        scored_c2.append((score, i))
    scored_c2.sort(reverse=True)
    for sc, i in scored_c2[:6]:
        candidates.append(build_record(int(i), "C2_multimodal_failure_text_correct", sc))

    # 5. Save full JSON & summary CSV
    out_json = OUTPUT_DIR / "case_examples_candidates.json"
    out_csv = OUTPUT_DIR / "case_examples_candidates.csv"
    out_json.write_text(json.dumps(candidates, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_rows = []
    for c in candidates:
        csv_rows.append({
            "category": c["category"],
            "test_idx": c["test_idx"],
            "n_photos": c["n_photos"],
            "n_radiographs": c["n_radiographs"],
            "ground_truth": ", ".join(c["ground_truth"]),
            "text_only_pred": ", ".join(c["text_only_pred"]),
            "full_mm_pred": ", ".join(c["full_mm_pred"]),
            "text_only_probs": c["text_only_prob_str"],
            "full_mm_probs": c["full_mm_prob_str"],
            "p3_fm_em": c["p3_v2_fm_em_seeds"],
            "p3_to_em": c["p3_v2_to_em_seeds"],
            "sanitized_text_short": c["sanitized_text_short"],
        })
    pd.DataFrame(csv_rows).to_csv(out_csv, index=False)

    # 6. Print readable summary
    for cat in [
        "A_multimodal_rescues_text_only",
        "B_multilabel_success",
        "C1_shared_failure_both_wrong",
        "C2_multimodal_failure_text_correct",
    ]:
        print("\n" + "=" * 88)
        print(f"CATEGORY: {cat}")
        print("=" * 88)
        sub = [c for c in candidates if c["category"] == cat]
        for k, c in enumerate(sub, 1):
            pr_hint = ""
            if c["visual_only_pr_probs"] is not None:
                hi_pr = [f"{lbl}={val:.2f}" for lbl, val in c["visual_only_pr_probs"].items() if val >= 0.35]
                pr_hint = f" | P+R_only: {', '.join(hi_pr) if hi_pr else 'all<0.35'}"
            print(
                f"  [{k:02d}] test_idx={c['test_idx']:3d} | P={c['n_photos']}, R={c['n_radiographs']} | "
                f"3-seed EM(FM/T)={c['p3_v2_fm_em_seeds']} vs {c['p3_v2_to_em_seeds']}"
            )
            print(f"       GT   : {', '.join(c['ground_truth'])}")
            print(f"       T    : {c['text_only_prob_str']}")
            print(f"       P+R+T: {c['full_mm_prob_str']}{pr_hint}")
            print(f"       Text : {c['sanitized_text_short']}")

    print(f"\n[DONE] Saved {len(candidates)} candidate cases to:")
    print(f"  - {out_json}")
    print(f"  - {out_csv}")


if __name__ == "__main__":
    main()
