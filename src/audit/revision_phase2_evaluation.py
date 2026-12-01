"""
Phase 2 Comprehensive Revision Evaluation — ALL 7 SCENARIOS (No Retraining).

Covers:
  - R1-M3, R2-11, R2-32: Patient-level paired bootstrap (B=2000) for ALL 7
                         scenarios (No-TTA & Matched Image-TTA; default 0.5 &
                         validation-optimized thresholds), ALL 21 pairwise
                         comparisons (overall + per-label) with Holm-Bonferroni
                         adjustment, plus paired TTA-vs-NoTTA & Opt-vs-0.5 tests
  - R1-M5, R2-15, R2-16: Uniform No-TTA, Original V4 mode, Matched Image-TTA,
                         and full 7-model threshold optimization table
  - R1-M6, R2-13, R2-14, R2-27, R2-28: Per-label TP/FP/FN/TN, Sensitivity,
                         Specificity, Precision, F1, AUROC, PR-AUC (with 95% CIs)
                         and 7-model Precision-Recall Curves figure
  - R1-M3, R2-4, R2-5:   Cohort flow (8,775 -> 4,195), unique patients per split,
                         60 excluded records breakdown, Included vs Excluded stats
  - R2-17, R2-23, R2-25, R2-34: Multi-view counts, exact parameter breakdown,
                         Malocclusion Class I/II/III analysis (all 7 scenarios),
                         and software/hardware environment audit

Outputs saved to:
    results/revision/phase2_evaluation/
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import transformers
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline.final_linear_v4 import config
from src.baseline.final_linear_v4.dataset import CompleteCaseDataset
from src.baseline.final_linear_v4.metrics import optimize_thresholds, sigmoid
from src.baseline.final_linear_v4.model import FinalLinearV4
from src.baseline.final_linear_v4.train import (
    get_device,
    horizontally_flip_image_lists,
    make_loader,
    model_forward,
    move_batch_to_device,
    probabilities_to_logits,
)
from src.baseline.final_linear_v4.transforms import get_eval_transform


# =============================================================================
# Paths & Constants
# =============================================================================

V4_RESULTS_ROOT = PROJECT_ROOT / "results" / "baseline" / "final_linear_v4"
SIX_LABEL_CSV = PROJECT_ROOT / "results" / "six_label_patient_level_dataset" / "labeled_dataset.csv"
THIRTEEN_LABEL_CSV = PROJECT_ROOT / "results" / "labeled_patient_level_dataset" / "labeled_dataset.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "revision" / "phase2_evaluation"
CACHE_DIR = OUTPUT_DIR / "logits_cache"

SCENARIO_ORDER = [
    "image_only",
    "xray_only",
    "image_xray",
    "text_only",
    "image_text",
    "text_xray",
    "full_multimodal",
]

SCENARIO_DISPLAY = {
    "image_only": "Photograph Only (P)",
    "xray_only": "Radiograph Only (R)",
    "image_xray": "Photograph + Radiograph (P+R)",
    "text_only": "Clinical Text Only (T)",
    "image_text": "Photograph + Text (P+T)",
    "text_xray": "Radiograph + Text (R+T)",
    "full_multimodal": "Full Multimodal (P+R+T)",
}

SCENARIO_SHORT = {
    "image_only": "P",
    "xray_only": "R",
    "image_xray": "P+R",
    "text_only": "T",
    "image_text": "P+T",
    "text_xray": "R+T",
    "full_multimodal": "P+R+T",
}

LABEL_DISPLAY = {
    "label_caries": "Caries",
    "label_gingivitis": "Gingivitis",
    "label_malocclusion": "Malocclusion",
    "label_pulpitis": "Pulpitis",
    "label_tooth_loss": "Tooth Loss",
    "label_tooth_structure_loss": "Tooth Structure Loss",
}

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 42


# =============================================================================
# Helpers
# =============================================================================

def is_non_empty(value) -> bool:
    return pd.notna(value) and str(value).strip() != ""


def parse_image_list(value) -> list[str]:
    if pd.isna(value):
        return []
    return [x.strip() for x in str(value).split(",") if x.strip()]


def holm_bonferroni(p_values: list[float] | np.ndarray) -> np.ndarray:
    """Compute Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    sorted_p = p[order]
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, val in enumerate(sorted_p):
        adj = min(1.0, val * (m - rank))
        running_max = max(running_max, adj)
        adj_sorted[rank] = running_max
    adj_out = np.empty(m, dtype=np.float64)
    adj_out[order] = adj_sorted
    return adj_out


def resolve_best_checkpoint(scenario_dir: Path, res: dict) -> Path:
    ckpt_dir = scenario_dir / "checkpoints"
    best_epoch = res.get("best_epoch")

    candidates = []
    if best_epoch is not None:
        candidates.append(ckpt_dir / f"epoch_{int(best_epoch):03d}.pt")
    for item in res.get("top_k_checkpoints", []):
        name = Path(item["path"]).name
        candidates.append(ckpt_dir / name)
    candidates.append(ckpt_dir / "best_model.pt")

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Could not find best checkpoint for {scenario_dir.name}. "
        f"Checked: {[str(c) for c in candidates]}"
    )


def build_v4_model_from_results(res: dict) -> FinalLinearV4:
    cfg = res.get("config", {})
    return FinalLinearV4(
        modalities=tuple(res["modalities"]),
        text_model_name=cfg.get("text_model_name", config.TEXT_MODEL_NAME),
        num_labels=len(res["labels"]),
        pretrained_image=False,
        freeze_image_encoder=cfg.get("freeze_image_encoder", config.FREEZE_IMAGE_ENCODER),
        freeze_text_layers=cfg.get("freeze_text_layers", config.FREEZE_TEXT_LAYERS),
        text_internal_dropout=cfg.get("text_internal_dropout", config.TEXT_INTERNAL_DROPOUT),
        dropout=cfg.get("dropout", config.DROPOUT),
        modality_dropout=cfg.get("modality_dropout", config.MODALITY_DROPOUT),
    )


@torch.no_grad()
def predict_with_mode(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    tta_mode: str = "none",
    desc: str = "[Eval]",
) -> tuple[np.ndarray, np.ndarray]:
    """
    tta_mode:
      - 'none':          No TTA for any model.
      - 'matched_image': Horizontal flip for ANY model with images/radiographs (text fixed).
    """
    model.eval()
    all_logits = []
    all_labels = []

    for raw_batch in tqdm(loader, total=len(loader), desc=desc, leave=False, dynamic_ncols=True):
        batch = move_batch_to_device(raw_batch, device)
        labels = batch["labels"]
        logits = model_forward(model, batch)

        has_visual = ("images" in batch) or ("radiographs" in batch)
        apply_flip = (tta_mode == "matched_image") and has_visual

        if not apply_flip:
            final_logits = logits
        else:
            flipped_batch = dict(batch)
            if "images" in batch:
                flipped_batch["images"] = horizontally_flip_image_lists(batch["images"])
            if "radiographs" in batch:
                flipped_batch["radiographs"] = horizontally_flip_image_lists(batch["radiographs"])

            flipped_logits = model_forward(model, flipped_batch)
            mean_probs = 0.5 * (torch.sigmoid(logits) + torch.sigmoid(flipped_logits))
            final_logits = torch.from_numpy(
                probabilities_to_logits(mean_probs.detach().cpu().numpy())
            ).to(device=device, dtype=torch.float32)

        all_logits.append(final_logits.detach().float().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    return np.concatenate(all_logits, axis=0), np.concatenate(all_labels, axis=0)


def compute_detailed_per_label(
    logits: np.ndarray,
    labels: np.ndarray,
    threshold=0.5,
) -> list[dict]:
    probs = sigmoid(logits)
    thresholds = np.asarray(threshold, dtype=np.float64)
    if thresholds.ndim == 0:
        thresholds = np.full(labels.shape[1], float(thresholds))

    rows = []
    for j, lbl in enumerate(config.LABEL_NAMES):
        y_true = labels[:, j].astype(int)
        y_prob = probs[:, j]
        y_pred = (y_prob >= thresholds[j]).astype(int)

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())

        pos = tp + fn
        neg = tn + fp
        sens = tp / pos if pos > 0 else 0.0
        spec = tn / neg if neg > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        auroc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
        prauc = float(average_precision_score(y_true, y_prob)) if pos > 0 else float("nan")

        rows.append(
            {
                "label": lbl,
                "label_display": LABEL_DISPLAY[lbl],
                "threshold": float(thresholds[j]),
                "pos_count": pos,
                "neg_count": neg,
                "prevalence": pos / (pos + neg),
                "TP": tp,
                "FP": fp,
                "FN": fn,
                "TN": tn,
                "f1": f1,
                "precision": prec,
                "recall_sensitivity": sens,
                "specificity": spec,
                "auroc": auroc,
                "pr_auc": prauc,
            }
        )
    return rows


def compute_overall_summary(logits: np.ndarray, labels: np.ndarray, threshold=0.5) -> dict:
    probs = sigmoid(logits)
    pred = (probs >= np.asarray(threshold)).astype(int)
    per_lbl = compute_detailed_per_label(logits, labels, threshold=threshold)
    return {
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(labels, pred, average="micro", zero_division=0)),
        "macro_auroc": float(np.nanmean([r["auroc"] for r in per_lbl])),
        "macro_pr_auc": float(np.nanmean([r["pr_auc"] for r in per_lbl])),
        "exact_match_accuracy": float(accuracy_score(labels, pred)),
    }


# =============================================================================
# Part 1: Inference, No-TTA vs TTA, Thresholds & Parameter Audit (All 7)
# =============================================================================

def audit_model_parameters(scenario: str, model: FinalLinearV4, res: dict) -> dict:
    def count_sub(mod):
        if mod is None:
            return 0, 0
        tot = sum(p.numel() for p in mod.parameters())
        trn = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        return int(tot), int(trn)

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable

    photo_bb_t = photo_bb_tr = photo_cbam_t = photo_proj_t = 0
    if hasattr(model, "photograph_aggregator"):
        ag = model.photograph_aggregator
        for m in (ag.layer0, ag.layer1, ag.layer2, ag.layer3, ag.layer4):
            t, tr = count_sub(m)
            photo_bb_t += t
            photo_bb_tr += tr
        photo_cbam_t, _ = count_sub(ag.cbam)
        photo_proj_t, _ = count_sub(ag.projection)

    radio_bb_t = radio_bb_tr = radio_cbam_t = radio_proj_t = 0
    if hasattr(model, "radiograph_aggregator"):
        ag = model.radiograph_aggregator
        for m in (ag.layer0, ag.layer1, ag.layer2, ag.layer3, ag.layer4):
            t, tr = count_sub(m)
            radio_bb_t += t
            radio_bb_tr += tr
        radio_cbam_t, _ = count_sub(ag.cbam)
        radio_proj_t, _ = count_sub(ag.projection)

    text_t, text_tr = count_sub(getattr(model, "text_encoder", None))
    tnorm_t, _ = count_sub(getattr(model, "text_norm", None))
    cls_t, _ = count_sub(model.classifier)
    gpmb_t = 0
    if hasattr(model, "photo_scale"):
        gpmb_t += model.photo_scale.numel()
    if hasattr(model, "radio_scale"):
        gpmb_t += model.radio_scale.numel()

    saved_counts = res.get("parameter_counts", {})
    return {
        "scenario": scenario,
        "display_name": SCENARIO_DISPLAY[scenario],
        "fusion_dim": int(model.classifier.in_features),
        "total_params": int(total),
        "trainable_params": int(trainable),
        "frozen_params": int(frozen),
        "matches_saved_total": int(total) == int(saved_counts.get("total", -1)),
        "matches_saved_trainable": int(trainable) == int(saved_counts.get("trainable", -1)),
        "photo_backbone_total": photo_bb_t,
        "photo_backbone_trainable": photo_bb_tr,
        "photo_cbam_params": photo_cbam_t,
        "photo_projection_params": photo_proj_t,
        "radio_backbone_total": radio_bb_t,
        "radio_backbone_trainable": radio_bb_tr,
        "radio_cbam_params": radio_cbam_t,
        "radio_projection_params": radio_proj_t,
        "text_encoder_total": text_t,
        "text_encoder_trainable": text_tr,
        "text_norm_params": tnorm_t,
        "gpmb_scale_params": int(gpmb_t),
        "classifier_params": cls_t,
    }


def run_all_scenarios_inference(device: torch.device) -> tuple[dict, dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    preds_store = {}
    opt_thresholds_store = {}
    tta_comparison_rows = []
    threshold_rows = []
    per_label_all_rows = []
    param_breakdown_rows = []

    print("\n" + "=" * 78)
    print("PART 1: CHECKPOINT INFERENCE, NO-TTA vs TTA, THRESHOLDS & PARAMETER AUDIT")
    print("=" * 78)

    for scenario in SCENARIO_ORDER:
        scenario_dir = V4_RESULTS_ROOT / scenario
        res_path = scenario_dir / "final_results.json"
        if not res_path.exists():
            raise FileNotFoundError(f"Missing final_results.json for {scenario}: {res_path}")

        res = json.loads(res_path.read_text(encoding="utf-8"))
        modalities = tuple(res["modalities"])
        has_visual = ("photograph" in modalities) or ("radiograph" in modalities)
        has_text = "text" in modalities

        model = build_v4_model_from_results(res)
        param_breakdown_rows.append(audit_model_parameters(scenario, model, res))

        needed_modes = ["none"]
        if has_visual:
            needed_modes.append("matched_image")

        all_cached = all((CACHE_DIR / f"{scenario}_{m}.npz").exists() for m in needed_modes)

        if not all_cached:
            ckpt_path = resolve_best_checkpoint(scenario_dir, res)
            print(f"\n[{scenario}] Loading checkpoint: {ckpt_path.name}")
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            model.to(device)
            model.eval()

            eval_tf = get_eval_transform(image_size=res.get("config", {}).get("image_size", config.IMAGE_SIZE))
            val_ds = CompleteCaseDataset(
                csv_path=config.DATASET_PATH,
                split="validation",
                image_root=config.IMAGE_ROOT,
                modalities=modalities,
                tokenizer_name=res.get("config", {}).get("text_model_name", config.TEXT_MODEL_NAME),
                max_length=res.get("config", {}).get("text_max_length", config.TEXT_MAX_LENGTH),
                photograph_transform=eval_tf if "photograph" in modalities else None,
                radiograph_transform=eval_tf if "radiograph" in modalities else None,
            )
            test_ds = CompleteCaseDataset(
                csv_path=config.DATASET_PATH,
                split="test",
                image_root=config.IMAGE_ROOT,
                modalities=modalities,
                tokenizer_name=res.get("config", {}).get("text_model_name", config.TEXT_MODEL_NAME),
                max_length=res.get("config", {}).get("text_max_length", config.TEXT_MAX_LENGTH),
                photograph_transform=eval_tf if "photograph" in modalities else None,
                radiograph_transform=eval_tf if "radiograph" in modalities else None,
            )
            val_loader = make_loader(val_ds, shuffle=False)
            test_loader = make_loader(test_ds, shuffle=False)

            for mode in needed_modes:
                val_logits, val_labels = predict_with_mode(
                    model, val_loader, device, tta_mode=mode, desc=f"{scenario} Val ({mode})"
                )
                test_logits, test_labels = predict_with_mode(
                    model, test_loader, device, tta_mode=mode, desc=f"{scenario} Test ({mode})"
                )
                np.savez_compressed(
                    CACHE_DIR / f"{scenario}_{mode}.npz",
                    val_logits=val_logits,
                    val_labels=val_labels,
                    test_logits=test_logits,
                    test_labels=test_labels,
                )

            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[{scenario}] Loaded cached logits from {CACHE_DIR}")

        preds_store[scenario] = {}
        opt_thresholds_store[scenario] = {}
        for mode in needed_modes:
            data = np.load(CACHE_DIR / f"{scenario}_{mode}.npz")
            preds_store[scenario][mode] = {
                "val_logits": data["val_logits"],
                "val_labels": data["val_labels"],
                "test_logits": data["test_logits"],
                "test_labels": data["test_labels"],
            }

        # Sanity check against saved final_results.json
        orig_mode = "matched_image" if (has_visual and not has_text) else "none"
        orig_test = compute_overall_summary(
            preds_store[scenario][orig_mode]["test_logits"],
            preds_store[scenario][orig_mode]["test_labels"],
            threshold=0.5,
        )
        saved_f1 = res["test_default"]["macro_f1"]
        diff_f1 = abs(orig_test["macro_f1"] - saved_f1)
        status = "MATCH" if diff_f1 < 1e-4 else f"DIFF={diff_f1:.6f}"
        print(
            f"  Sanity check ({orig_mode}): recomputed Macro-F1={orig_test['macro_f1']:.4f} "
            f"vs saved={saved_f1:.4f} [{status}]"
        )

        for mode in needed_modes:
            d = preds_store[scenario][mode]
            val_def = compute_overall_summary(d["val_logits"], d["val_labels"], threshold=0.5)
            test_def = compute_overall_summary(d["test_logits"], d["test_labels"], threshold=0.5)

            opt_th = optimize_thresholds(
                d["val_logits"],
                d["val_labels"],
                minimum=config.THRESHOLD_MIN,
                maximum=config.THRESHOLD_MAX,
                step=config.THRESHOLD_STEP,
            )
            opt_thresholds_store[scenario][mode] = opt_th
            val_opt = compute_overall_summary(d["val_logits"], d["val_labels"], threshold=opt_th)
            test_opt = compute_overall_summary(d["test_logits"], d["test_labels"], threshold=opt_th)

            tta_comparison_rows.append(
                {
                    "scenario": scenario,
                    "display_name": SCENARIO_DISPLAY[scenario],
                    "inference_mode": mode,
                    "is_original_v4_mode": (mode == orig_mode),
                    "best_epoch": res["best_epoch"],
                    "test_macro_f1_05": test_def["macro_f1"],
                    "test_micro_f1_05": test_def["micro_f1"],
                    "test_macro_auroc": test_def["macro_auroc"],
                    "test_macro_prauc": test_def["macro_pr_auc"],
                    "test_exact_match_05": test_def["exact_match_accuracy"],
                    "test_macro_f1_opt": test_opt["macro_f1"],
                    "test_micro_f1_opt": test_opt["micro_f1"],
                    "test_exact_match_opt": test_opt["exact_match_accuracy"],
                }
            )

            th_row = {
                "scenario": scenario,
                "display_name": SCENARIO_DISPLAY[scenario],
                "inference_mode": mode,
                "is_original_v4_mode": (mode == orig_mode),
                "val_macro_f1_05": val_def["macro_f1"],
                "val_macro_f1_opt": val_opt["macro_f1"],
                "test_macro_f1_05": test_def["macro_f1"],
                "test_macro_f1_opt": test_opt["macro_f1"],
                "test_micro_f1_05": test_def["micro_f1"],
                "test_micro_f1_opt": test_opt["micro_f1"],
                "test_exact_match_05": test_def["exact_match_accuracy"],
                "test_exact_match_opt": test_opt["exact_match_accuracy"],
            }
            for j, lbl in enumerate(config.LABEL_NAMES):
                th_row[f"th_{lbl.replace('label_', '')}"] = round(float(opt_th[j]), 2)
            threshold_rows.append(th_row)

            # Detailed per-label rows for BOTH default 0.5 and optimized thresholds
            for th_label, th_val in (("default_0.5", 0.5), ("val_optimized", opt_th)):
                for row in compute_detailed_per_label(d["test_logits"], d["test_labels"], threshold=th_val):
                    per_label_all_rows.append(
                        {
                            "scenario": scenario,
                            "display_name": SCENARIO_DISPLAY[scenario],
                            "inference_mode": mode,
                            "threshold_setting": th_label,
                            "is_original_v4_mode": (mode == orig_mode),
                            **row,
                        }
                    )

    tta_df = pd.DataFrame(tta_comparison_rows)
    th_df = pd.DataFrame(threshold_rows)
    per_lbl_df = pd.DataFrame(per_label_all_rows)
    param_df = pd.DataFrame(param_breakdown_rows)

    tta_df.to_csv(OUTPUT_DIR / "tta_and_no_tta_comparison.csv", index=False)
    th_df.to_csv(OUTPUT_DIR / "threshold_optimization_all7.csv", index=False)
    per_lbl_df.to_csv(OUTPUT_DIR / "per_label_detailed_metrics.csv", index=False)
    param_df.to_csv(OUTPUT_DIR / "parameter_count_breakdown.csv", index=False)

    return preds_store, opt_thresholds_store, tta_df, th_df, per_lbl_df


# =============================================================================
# Part 2: Complete Patient-Level Paired Bootstrap (ALL 7 Scenarios & 21 Pairs)
# =============================================================================

def eval_thresholded_fast(y_true: np.ndarray, probs: np.ndarray, threshold) -> dict:
    """Fast exact vectorized computation of threshold-dependent metrics."""
    preds = (probs >= np.asarray(threshold)).astype(np.int8)
    yt = y_true.astype(np.int8)

    tp = np.sum((yt == 1) & (preds == 1), axis=0).astype(np.float64)
    fp = np.sum((yt == 0) & (preds == 1), axis=0).astype(np.float64)
    fn = np.sum((yt == 1) & (preds == 0), axis=0).astype(np.float64)
    tn = np.sum((yt == 0) & (preds == 0), axis=0).astype(np.float64)

    pos = tp + fn
    neg = tn + fp
    zero_pos = (pos == 0)

    # Per-label F1, Precision, Recall (Sensitivity), Specificity
    denom_f1 = 2.0 * tp + fp + fn
    f1 = np.where(zero_pos, np.nan, np.where(denom_f1 > 0, (2.0 * tp) / denom_f1, 0.0))
    prec = np.where(zero_pos, np.nan, np.where((tp + fp) > 0, tp / (tp + fp), 0.0))
    sens = np.where(zero_pos, np.nan, np.where(pos > 0, tp / pos, 0.0))
    spec = np.where(neg == 0, np.nan, np.where(neg > 0, tn / neg, 0.0))

    tp_tot = tp.sum()
    fp_tot = fp.sum()
    fn_tot = fn.sum()
    micro_denom = 2.0 * tp_tot + fp_tot + fn_tot
    micro_f1 = float((2.0 * tp_tot) / micro_denom) if micro_denom > 0 else 0.0
    exact_match = float(np.mean(np.all(yt == preds, axis=1)))

    return {
        "macro_f1": float(np.nanmean(f1)),
        "micro_f1": micro_f1,
        "exact_match": exact_match,
        "per_label_f1": f1,
        "per_label_precision": prec,
        "per_label_sensitivity": sens,
        "per_label_specificity": spec,
        "zero_pos_flags": zero_pos.astype(int),
    }


def eval_rank_metrics(y_true: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-label AUROC and PR-AUC (NaN if a label has 0 positives or 0 negatives)."""
    n_labels = y_true.shape[1]
    aurocs = np.full(n_labels, np.nan, dtype=np.float64)
    praucs = np.full(n_labels, np.nan, dtype=np.float64)
    for j in range(n_labels):
        yt = y_true[:, j]
        ps = probs[:, j]
        pos_cnt = int(yt.sum())
        if pos_cnt == 0:
            continue
        praucs[j] = average_precision_score(yt, ps)
        if pos_cnt < len(yt):
            aurocs[j] = roc_auc_score(yt, ps)
    return aurocs, praucs


def compute_bootstrap_bundle(
    y_true_ref: np.ndarray,
    probs: np.ndarray,
    opt_th: np.ndarray,
    resample_indices: list[np.ndarray],
) -> tuple[dict, dict, np.ndarray]:
    """Compute full point estimates + B bootstrap arrays for both th=0.5 and th=opt."""
    n_l = y_true_ref.shape[1]
    B = len(resample_indices)

    # Point estimates
    pt_05 = eval_thresholded_fast(y_true_ref, probs, 0.5)
    pt_opt = eval_thresholded_fast(y_true_ref, probs, opt_th)
    pt_auroc, pt_prauc = eval_rank_metrics(y_true_ref, probs)
    point = {
        "macro_f1_05": pt_05["macro_f1"],
        "micro_f1_05": pt_05["micro_f1"],
        "exact_match_05": pt_05["exact_match"],
        "macro_f1_opt": pt_opt["macro_f1"],
        "micro_f1_opt": pt_opt["micro_f1"],
        "exact_match_opt": pt_opt["exact_match"],
        "macro_auroc": float(np.nanmean(pt_auroc)),
        "macro_pr_auc": float(np.nanmean(pt_prauc)),
        "per_label_f1_05": pt_05["per_label_f1"],
        "per_label_precision_05": pt_05["per_label_precision"],
        "per_label_sensitivity_05": pt_05["per_label_sensitivity"],
        "per_label_specificity_05": pt_05["per_label_specificity"],
        "per_label_f1_opt": pt_opt["per_label_f1"],
        "per_label_auroc": pt_auroc,
        "per_label_prauc": pt_prauc,
    }

    # Bootstrap arrays
    boot = {
        "macro_f1_05": np.empty(B),
        "micro_f1_05": np.empty(B),
        "exact_match_05": np.empty(B),
        "macro_f1_opt": np.empty(B),
        "micro_f1_opt": np.empty(B),
        "exact_match_opt": np.empty(B),
        "macro_auroc": np.empty(B),
        "macro_pr_auc": np.empty(B),
        "per_label_f1_05": np.empty((B, n_l)),
        "per_label_precision_05": np.empty((B, n_l)),
        "per_label_sensitivity_05": np.empty((B, n_l)),
        "per_label_specificity_05": np.empty((B, n_l)),
        "per_label_f1_opt": np.empty((B, n_l)),
        "per_label_auroc": np.empty((B, n_l)),
        "per_label_prauc": np.empty((B, n_l)),
    }
    zero_pos_counts = np.zeros(n_l, dtype=int)

    for b, idx in enumerate(resample_indices):
        yt_b = y_true_ref[idx]
        pr_b = probs[idx]

        r05 = eval_thresholded_fast(yt_b, pr_b, 0.5)
        ropt = eval_thresholded_fast(yt_b, pr_b, opt_th)
        aucs, praucs = eval_rank_metrics(yt_b, pr_b)

        boot["macro_f1_05"][b] = r05["macro_f1"]
        boot["micro_f1_05"][b] = r05["micro_f1"]
        boot["exact_match_05"][b] = r05["exact_match"]
        boot["macro_f1_opt"][b] = ropt["macro_f1"]
        boot["micro_f1_opt"][b] = ropt["micro_f1"]
        boot["exact_match_opt"][b] = ropt["exact_match"]
        boot["macro_auroc"][b] = float(np.nanmean(aucs))
        boot["macro_pr_auc"][b] = float(np.nanmean(praucs))

        boot["per_label_f1_05"][b] = r05["per_label_f1"]
        boot["per_label_precision_05"][b] = r05["per_label_precision"]
        boot["per_label_sensitivity_05"][b] = r05["per_label_sensitivity"]
        boot["per_label_specificity_05"][b] = r05["per_label_specificity"]
        boot["per_label_f1_opt"][b] = ropt["per_label_f1"]
        boot["per_label_auroc"][b] = aucs
        boot["per_label_prauc"][b] = praucs
        zero_pos_counts += r05["zero_pos_flags"]

    return point, boot, zero_pos_counts


def paired_stats(pt_a: float, pt_b: float, arr_a: np.ndarray, arr_b: np.ndarray) -> dict:
    delta_pt = float(pt_a - pt_b)
    diffs = arr_a - arr_b
    valid = diffs[~np.isnan(diffs)]
    lo, hi = np.percentile(valid, [2.5, 97.5])
    prob_a_gt_b = float(np.mean(valid > 0.0))
    p_two = float(min(1.0, 2.0 * min(np.mean(valid <= 0.0), np.mean(valid >= 0.0))))
    return {
        "model_a_point": float(pt_a),
        "model_b_point": float(pt_b),
        "delta_point": delta_pt,
        "delta_ci_low": float(lo),
        "delta_ci_high": float(hi),
        "ci_excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
        "prob_a_gt_b": prob_a_gt_b,
        "p_value_two_sided": p_two,
        "valid_resamples": int(len(valid)),
        "formatted": f"{delta_pt:+.4f} ({lo:+.4f} to {hi:+.4f}), p={p_two:.4f}",
    }


def run_patient_level_bootstrap(
    preds_store: dict,
    opt_thresholds_store: dict,
    test_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("\n" + "=" * 78)
    print(f"PART 2: FULL 7-SCENARIO PATIENT-LEVEL PAIRED BOOTSTRAP (B={BOOTSTRAP_B}, seed={BOOTSTRAP_SEED})")
    print("=" * 78)

    patient_ids = test_df["patient_id"].astype(str).to_numpy()
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)
    patient_to_indices = [np.where(patient_ids == pid)[0] for pid in unique_patients]
    print(f"Test set: {len(test_df)} visits across {n_patients} unique patients.")

    y_true_df = test_df[config.LABEL_NAMES].astype(int).to_numpy()
    y_true_ref = preds_store["full_multimodal"]["none"]["test_labels"].astype(int)
    if not np.array_equal(y_true_df, y_true_ref):
        raise RuntimeError("Label ordering mismatch between test_df and cached predictions!")

    # Identical patient-level cluster resamples shared across ALL models
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resample_indices = []
    for _ in range(BOOTSTRAP_B):
        sampled_p = rng.integers(0, n_patients, size=n_patients)
        visit_idx = np.concatenate([patient_to_indices[p] for p in sampled_p])
        resample_indices.append(visit_idx)

    # Run bootstrap for ALL 7 scenarios in 'none' AND ALL 6 visual scenarios in 'matched_image'
    eval_keys = []
    for s in SCENARIO_ORDER:
        for mode in preds_store[s].keys():
            eval_keys.append((s, mode))

    points_map = {}
    boots_map = {}
    zero_pos_counts = None

    for scenario, mode in tqdm(eval_keys, desc="Bootstrap (All 7 Scenarios x Modes)"):
        probs = sigmoid(preds_store[scenario][mode]["test_logits"])
        opt_th = opt_thresholds_store[scenario][mode]
        pt, bt, zc = compute_bootstrap_bundle(y_true_ref, probs, opt_th, resample_indices)
        points_map[(scenario, mode)] = pt
        boots_map[(scenario, mode)] = bt
        if zero_pos_counts is None:
            zero_pos_counts = zc

    # 1. Per-model overall 95% CIs (all 7 in No-TTA + all 6 visual in Matched Image-TTA)
    overall_metrics = (
        "macro_f1_05",
        "micro_f1_05",
        "macro_auroc",
        "macro_pr_auc",
        "exact_match_05",
        "macro_f1_opt",
        "micro_f1_opt",
        "exact_match_opt",
    )
    model_ci_rows = []
    for scenario, mode in eval_keys:
        pt = points_map[(scenario, mode)]
        bt = boots_map[(scenario, mode)]
        row = {
            "scenario": scenario,
            "display_name": SCENARIO_DISPLAY[scenario],
            "inference_mode": mode,
            "n_test_visits": len(test_df),
            "n_test_patients": n_patients,
        }
        for m in overall_metrics:
            lo, hi = np.nanpercentile(bt[m], [2.5, 97.5])
            row[f"{m}_point"] = pt[m]
            row[f"{m}_ci_low"] = float(lo)
            row[f"{m}_ci_high"] = float(hi)
            row[f"{m}_formatted"] = f"{pt[m]:.4f} ({lo:.4f}–{hi:.4f})"
        model_ci_rows.append(row)

    # 2. Per-label 95% CIs (ALL 7 scenarios x ALL modes x ALL 6 labels x 6 metrics!)
    per_label_ci_rows = []
    for scenario, mode in eval_keys:
        pt = points_map[(scenario, mode)]
        bt = boots_map[(scenario, mode)]
        for j, lbl in enumerate(config.LABEL_NAMES):
            row = {
                "scenario": scenario,
                "display_name": SCENARIO_DISPLAY[scenario],
                "inference_mode": mode,
                "label": lbl,
                "label_display": LABEL_DISPLAY[lbl],
                "test_positives": int(y_true_ref[:, j].sum()),
                "resamples_with_zero_positives": int(zero_pos_counts[j]),
            }
            for key, short in (
                ("per_label_f1_05", "f1_05"),
                ("per_label_precision_05", "precision_05"),
                ("per_label_sensitivity_05", "sensitivity_05"),
                ("per_label_specificity_05", "specificity_05"),
                ("per_label_auroc", "auroc"),
                ("per_label_prauc", "pr_auc"),
                ("per_label_f1_opt", "f1_opt"),
            ):
                lo, hi = np.nanpercentile(bt[key][:, j], [2.5, 97.5])
                val = float(pt[key][j])
                row[f"{short}_point"] = val
                row[f"{short}_ci_low"] = float(lo)
                row[f"{short}_ci_high"] = float(hi)
                row[f"{short}_formatted"] = f"{val:.4f} ({lo:.4f}–{hi:.4f})"
            per_label_ci_rows.append(row)

    # 3. ALL 21 Pairwise Comparisons among the 7 scenarios (Uniform No-TTA, overall metrics)
    paired_all21_rows = []
    for idx_b in range(len(SCENARIO_ORDER)):
        for idx_a in range(idx_b + 1, len(SCENARIO_ORDER)):
            s_b = SCENARIO_ORDER[idx_b]
            s_a = SCENARIO_ORDER[idx_a]
            comp_name = f"{SCENARIO_SHORT[s_a]} vs {SCENARIO_SHORT[s_b]}"
            pt_a, bt_a = points_map[(s_a, "none")], boots_map[(s_a, "none")]
            pt_b, bt_b = points_map[(s_b, "none")], boots_map[(s_b, "none")]

            for m in ("macro_f1_05", "micro_f1_05", "macro_auroc", "macro_pr_auc", "exact_match_05", "macro_f1_opt"):
                st = paired_stats(pt_a[m], pt_b[m], bt_a[m], bt_b[m])
                paired_all21_rows.append(
                    {
                        "comparison": comp_name,
                        "model_a": s_a,
                        "model_b": s_b,
                        "model_a_display": SCENARIO_DISPLAY[s_a],
                        "model_b_display": SCENARIO_DISPLAY[s_b],
                        "inference_mode": "none",
                        "metric": m,
                        **st,
                    }
                )

    paired_all21_df = pd.DataFrame(paired_all21_rows)
    # Apply Holm-Bonferroni correction across the 21 pairs per metric
    paired_all21_df["p_value_holm_21pairs"] = np.nan
    for m in paired_all21_df["metric"].unique():
        mask = paired_all21_df["metric"] == m
        paired_all21_df.loc[mask, "p_value_holm_21pairs"] = holm_bonferroni(
            paired_all21_df.loc[mask, "p_value_two_sided"].to_numpy()
        )

    # Also build 7x7 pairwise matrices for Macro-F1 and Macro-AUROC (No-TTA)
    for m_key, fname in (
        ("macro_f1_05", "pairwise_matrix_7x7_macro_f1.csv"),
        ("macro_auroc", "pairwise_matrix_7x7_macro_auroc.csv"),
        ("macro_pr_auc", "pairwise_matrix_7x7_macro_prauc.csv"),
    ):
        mat = pd.DataFrame(index=SCENARIO_ORDER, columns=SCENARIO_ORDER, dtype=object)
        for s_r in SCENARIO_ORDER:
            for s_c in SCENARIO_ORDER:
                if s_r == s_c:
                    mat.loc[s_r, s_c] = "—"
                else:
                    st = paired_stats(
                        points_map[(s_r, "none")][m_key],
                        points_map[(s_c, "none")][m_key],
                        boots_map[(s_r, "none")][m_key],
                        boots_map[(s_c, "none")][m_key],
                    )
                    star = "*" if st["ci_excludes_zero"] else ""
                    mat.loc[s_r, s_c] = f"{st['delta_point']:+.4f} [{st['delta_ci_low']:+.4f}, {st['delta_ci_high']:+.4f}]{star}"
        mat.to_csv(OUTPUT_DIR / fname)

    # 4. ALL 21 Pairwise Comparisons PER-LABEL (Uniform No-TTA)
    per_label_paired_all21_rows = []
    for idx_b in range(len(SCENARIO_ORDER)):
        for idx_a in range(idx_b + 1, len(SCENARIO_ORDER)):
            s_b = SCENARIO_ORDER[idx_b]
            s_a = SCENARIO_ORDER[idx_a]
            comp_name = f"{SCENARIO_SHORT[s_a]} vs {SCENARIO_SHORT[s_b]}"
            pt_a, bt_a = points_map[(s_a, "none")], boots_map[(s_a, "none")]
            pt_b, bt_b = points_map[(s_b, "none")], boots_map[(s_b, "none")]

            for j, lbl in enumerate(config.LABEL_NAMES):
                for key, short in (
                    ("per_label_f1_05", "f1_05"),
                    ("per_label_auroc", "auroc"),
                    ("per_label_prauc", "pr_auc"),
                ):
                    st = paired_stats(
                        pt_a[key][j],
                        pt_b[key][j],
                        bt_a[key][:, j],
                        bt_b[key][:, j],
                    )
                    per_label_paired_all21_rows.append(
                        {
                            "comparison": comp_name,
                            "model_a": s_a,
                            "model_b": s_b,
                            "label": lbl,
                            "label_display": LABEL_DISPLAY[lbl],
                            "metric": short,
                            **st,
                        }
                    )

    # 5. Paired TTA (matched_image) vs No-TTA (none) for all 6 visual scenarios
    tta_paired_rows = []
    for s in SCENARIO_ORDER:
        if "matched_image" not in preds_store[s]:
            continue
        pt_tta, bt_tta = points_map[(s, "matched_image")], boots_map[(s, "matched_image")]
        pt_no, bt_no = points_map[(s, "none")], boots_map[(s, "none")]
        for m in ("macro_f1_05", "micro_f1_05", "macro_auroc", "macro_pr_auc", "exact_match_05"):
            st = paired_stats(pt_tta[m], pt_no[m], bt_tta[m], bt_no[m])
            tta_paired_rows.append(
                {
                    "scenario": s,
                    "display_name": SCENARIO_DISPLAY[s],
                    "comparison": "Matched Image-TTA minus No-TTA",
                    "metric": m,
                    **st,
                }
            )

    # 6. Paired Optimized-Threshold vs Default-0.5 for all 7 scenarios (No-TTA)
    th_paired_rows = []
    for s in SCENARIO_ORDER:
        pt, bt = points_map[(s, "none")], boots_map[(s, "none")]
        for m_opt, m_def, short in (
            ("macro_f1_opt", "macro_f1_05", "macro_f1"),
            ("micro_f1_opt", "micro_f1_05", "micro_f1"),
            ("exact_match_opt", "exact_match_05", "exact_match"),
        ):
            st = paired_stats(pt[m_opt], pt[m_def], bt[m_opt], bt[m_def])
            th_paired_rows.append(
                {
                    "scenario": s,
                    "display_name": SCENARIO_DISPLAY[s],
                    "comparison": "Val-Optimized Threshold minus Default 0.5",
                    "metric": short,
                    **st,
                }
            )

    model_ci_df = pd.DataFrame(model_ci_rows)
    per_label_ci_df = pd.DataFrame(per_label_ci_rows)
    per_label_paired_all21_df = pd.DataFrame(per_label_paired_all21_rows)
    tta_paired_df = pd.DataFrame(tta_paired_rows)
    th_paired_df = pd.DataFrame(th_paired_rows)

    model_ci_df.to_csv(OUTPUT_DIR / "bootstrap_model_cis_all7.csv", index=False)
    per_label_ci_df.to_csv(OUTPUT_DIR / "bootstrap_per_label_cis_all7.csv", index=False)
    paired_all21_df.to_csv(OUTPUT_DIR / "bootstrap_paired_all21_overall.csv", index=False)
    per_label_paired_all21_df.to_csv(OUTPUT_DIR / "bootstrap_paired_all21_per_label.csv", index=False)
    tta_paired_df.to_csv(OUTPUT_DIR / "bootstrap_paired_tta_vs_notta.csv", index=False)
    th_paired_df.to_csv(OUTPUT_DIR / "bootstrap_paired_opt_vs_default_th.csv", index=False)

    # Convenience subset for Full vs Text per-label
    ft_per_lbl = per_label_paired_all21_df[
        (per_label_paired_all21_df["model_a"] == "full_multimodal")
        & (per_label_paired_all21_df["model_b"] == "text_only")
    ]
    ft_per_lbl.to_csv(OUTPUT_DIR / "bootstrap_paired_per_label_full_vs_text.csv", index=False)

    meta = {
        "B": BOOTSTRAP_B,
        "seed": BOOTSTRAP_SEED,
        "resampling_unit": "patient_id (cluster bootstrap preserving all visits per patient)",
        "n_test_visits": int(len(test_df)),
        "n_test_patients": int(n_patients),
        "n_scenarios_evaluated": len(SCENARIO_ORDER),
        "n_pairwise_comparisons": 21,
        "multiplicity_adjustment": "Holm-Bonferroni across all 21 scenario pairs per metric",
        "zero_positive_resamples_by_label": {
            lbl: int(zero_pos_counts[j]) for j, lbl in enumerate(config.LABEL_NAMES)
        },
        "rare_label_handling": (
            "If a patient-level bootstrap resample contains 0 positive visits for a label, "
            "that label's F1, precision, sensitivity, AUROC, and PR-AUC are treated as undefined (NaN) "
            "for that resample and excluded from that label's CI and that resample's macro average."
        ),
    }
    (OUTPUT_DIR / "bootstrap_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return model_ci_df, paired_all21_df, tta_paired_df


# =============================================================================
# Part 3: Precision-Recall Curves Plot — ALL 7 SCENARIOS (R2-14)
# =============================================================================

def plot_pr_curves(preds_store: dict) -> None:
    print("\nGenerating Precision-Recall curves figure for ALL 7 scenarios (R2-14)...")
    y_true = preds_store["full_multimodal"]["none"]["test_labels"].astype(int)

    plot_models = [
        ("full_multimodal", "none", "Full Multimodal (P+R+T)", "#1B365D", "-", 2.3),
        ("text_only", "none", "Clinical Text Only (T)", "#059669", "--", 2.0),
        ("image_text", "none", "Photo + Text (P+T)", "#0284C7", "-.", 1.6),
        ("text_xray", "none", "Radio + Text (R+T)", "#EA580C", "-.", 1.6),
        ("image_xray", "none", "Photo + Radio (P+R)", "#D97706", ":", 1.8),
        ("image_only", "none", "Photo Only (P)", "#DC2626", ":", 1.5),
        ("xray_only", "none", "Radio Only (R)", "#7C3AED", ":", 1.5),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), dpi=300)
    axes = axes.flatten()

    for j, lbl in enumerate(config.LABEL_NAMES):
        ax = axes[j]
        yt = y_true[:, j]
        prev = yt.mean()

        for scen, mode, disp, col, ls, lw in plot_models:
            probs = sigmoid(preds_store[scen][mode]["test_logits"])[:, j]
            prec, rec, _ = precision_recall_curve(yt, probs)
            ap = average_precision_score(yt, probs)
            ax.plot(rec, prec, label=f"{disp} (AP={ap:.3f})", color=col, linestyle=ls, linewidth=lw)

        ax.axhline(prev, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.8, label=f"Prevalence ({prev:.3f})")
        ax.set_title(f"{LABEL_DISPLAY[lbl]} (n+ = {int(yt.sum())}, {prev*100:.2f}%)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Recall (Sensitivity)", fontsize=9.5)
        ax.set_ylabel("Precision (PPV)", fontsize=9.5)
        ax.set_xlim(0.0, 1.02)
        ax.set_ylim(0.0, 1.04)
        ax.grid(alpha=0.25)
        ax.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92)

    fig.suptitle(
        "Per-Label Precision–Recall Curves Across All Seven Modality Configurations (Uniform No-TTA, Test n = 633 Visits)",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUTPUT_DIR / "precision_recall_curves_all7_test.png", dpi=300)
    fig.savefig(OUTPUT_DIR / "precision_recall_curves_all7_test.pdf")
    plt.close(fig)


# =============================================================================
# Part 4: Cohort Flow, Included vs Excluded, Multi-view, Malocclusion, Env
# =============================================================================

def run_cohort_and_metadata_audits(preds_store: dict) -> dict:
    print("\n" + "=" * 78)
    print("PART 4: COHORT FLOW, INCLUDED VS EXCLUDED, MULTI-VIEW & MALOCCLUSION (ALL 7)")
    print("=" * 78)

    df6 = pd.read_csv(SIX_LABEL_CSV)
    has_p = df6["photographs"].apply(is_non_empty)
    has_r = df6["radiographs"].apply(is_non_empty)
    has_t = df6[config.TEXT_COLUMNS].notna().any(axis=1)
    has_t_nonempty = df6[config.TEXT_COLUMNS].apply(lambda r: any(is_non_empty(v) for v in r), axis=1)

    cc_mask = has_p & has_r & has_t
    cc_df = df6.loc[cc_mask].copy().reset_index(drop=True)
    excl_df = df6.loc[~cc_mask].copy().reset_index(drop=True)

    # 1. Step-by-step cohort flow (R1-M3)
    flow_steps = [
        ("0. Full patient-level cohort", df6),
        ("1. Has >=1 intraoral photograph", df6[has_p]),
        ("2. Has photograph AND >=1 radiograph", df6[has_p & has_r]),
        ("3. Complete-case (+ usable clinical text)", df6[has_p & has_r & has_t]),
        ("Excluded: missing photographs", df6[~has_p]),
        ("Excluded: has photo, missing radiograph", df6[has_p & ~has_r]),
        ("Excluded: has photo+radio, missing clinical text (60-record step)", df6[has_p & has_r & ~has_t]),
        ("Check: non-null but whitespace-only text among complete-case", df6[has_p & has_r & has_t & ~has_t_nonempty]),
    ]
    flow_rows = []
    for name, sub in flow_steps:
        row = {
            "step": name,
            "total_visits": int(len(sub)),
            "total_patients": int(sub["patient_id"].nunique()),
        }
        for sp in ("train", "validation", "test"):
            sp_sub = sub[sub["split"] == sp]
            row[f"{sp}_visits"] = int(len(sp_sub))
            row[f"{sp}_patients"] = int(sp_sub["patient_id"].nunique())
        flow_rows.append(row)

    flow_df = pd.DataFrame(flow_rows)
    flow_df.to_csv(OUTPUT_DIR / "cohort_flow_patient_and_visit.csv", index=False)

    # 2. Unique patients & visits per patient in complete-case splits (R1-M3, R2-5)
    split_patient_rows = []
    for sp in ("train", "validation", "test", "ALL"):
        sub = cc_df if sp == "ALL" else cc_df[cc_df["split"] == sp]
        vpp = sub.groupby("patient_id").size()
        split_patient_rows.append(
            {
                "split": sp,
                "visits": int(len(sub)),
                "unique_patients": int(len(vpp)),
                "visits_per_patient_mean": float(vpp.mean()),
                "visits_per_patient_sd": float(vpp.std(ddof=1)) if len(vpp) > 1 else 0.0,
                "visits_per_patient_median": float(vpp.median()),
                "visits_per_patient_iqr": f"{vpp.quantile(0.25):.1f}–{vpp.quantile(0.75):.1f}",
                "visits_per_patient_min": int(vpp.min()),
                "visits_per_patient_max": int(vpp.max()),
                "patients_with_1_visit": int((vpp == 1).sum()),
                "patients_with_multi_visits": int((vpp > 1).sum()),
                "pct_patients_multi_visit": float((vpp > 1).mean() * 100.0),
                "visits_from_multi_visit_patients": int(vpp[vpp > 1].sum()),
            }
        )
    split_patient_df = pd.DataFrame(split_patient_rows)
    split_patient_df.to_csv(OUTPUT_DIR / "complete_case_patient_visit_stats.csv", index=False)

    # 3. Included (4,195) vs Excluded (4,580) comparison (R1-M3, R2-4)
    comp_rows = []
    candidate_num_cols = [c for c in ("age", "patient_age", "six_label_count") if c in df6.columns]
    candidate_cat_cols = [c for c in ("gender", "sex", "patient_gender", "split") if c in df6.columns]

    for frame in (cc_df, excl_df):
        frame["n_photos"] = frame["photographs"].apply(lambda x: len(parse_image_list(x)))
        frame["n_radiographs"] = frame["radiographs"].apply(lambda x: len(parse_image_list(x)))
        frame["n_text_fields_present"] = frame[config.TEXT_COLUMNS].apply(
            lambda r: sum(is_non_empty(v) for v in r), axis=1
        )
        frame["text_word_count"] = frame[config.TEXT_COLUMNS].fillna("").astype(str).apply(
            lambda r: len(" ".join(r).split()), axis=1
        )

    for col in candidate_num_cols + ["six_label_count", "n_photos", "n_radiographs", "n_text_fields_present", "text_word_count"]:
        if col not in cc_df.columns or any(r["feature"] == col for r in comp_rows):
            continue
        a = pd.to_numeric(cc_df[col], errors="coerce").dropna()
        b = pd.to_numeric(excl_df[col], errors="coerce").dropna()
        if len(a) == 0 or len(b) == 0:
            continue
        _, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        comp_rows.append(
            {
                "category": "continuous",
                "feature": col,
                "included_n": int(len(a)),
                "included_summary": f"mean={a.mean():.2f} (SD={a.std():.2f}), median={a.median():.1f} [IQR {a.quantile(0.25):.1f}–{a.quantile(0.75):.1f}]",
                "excluded_n": int(len(b)),
                "excluded_summary": f"mean={b.mean():.2f} (SD={b.std():.2f}), median={b.median():.1f} [IQR {b.quantile(0.25):.1f}–{b.quantile(0.75):.1f}]",
                "p_value": float(p_val),
            }
        )

    for lbl in config.LABEL_NAMES + ["has_six_label"]:
        if lbl not in cc_df.columns:
            continue
        inc_pos = int(cc_df[lbl].sum())
        inc_neg = int(len(cc_df) - inc_pos)
        exc_pos = int(excl_df[lbl].sum())
        exc_neg = int(len(excl_df) - exc_pos)
        _, p_val, _, _ = stats.chi2_contingency([[inc_pos, inc_neg], [exc_pos, exc_neg]])
        comp_rows.append(
            {
                "category": "diagnosis_prevalence",
                "feature": LABEL_DISPLAY.get(lbl, lbl),
                "included_n": int(len(cc_df)),
                "included_summary": f"{inc_pos:,} ({inc_pos/len(cc_df)*100:.2f}%)",
                "excluded_n": int(len(excl_df)),
                "excluded_summary": f"{exc_pos:,} ({exc_pos/len(excl_df)*100:.2f}%)",
                "p_value": float(p_val),
            }
        )

    for col in candidate_cat_cols:
        vc_inc = cc_df[col].fillna("Missing").astype(str).value_counts()
        vc_exc = excl_df[col].fillna("Missing").astype(str).value_counts()
        cats = sorted(set(vc_inc.index) | set(vc_exc.index))
        table = [[int(vc_inc.get(c, 0)), int(vc_exc.get(c, 0))] for c in cats]
        try:
            _, p_val, _, _ = stats.chi2_contingency(table)
        except ValueError:
            p_val = float("nan")
        inc_str = "; ".join(f"{c}: {vc_inc.get(c,0)} ({vc_inc.get(c,0)/len(cc_df)*100:.1f}%)" for c in cats)
        exc_str = "; ".join(f"{c}: {vc_exc.get(c,0)} ({vc_exc.get(c,0)/len(excl_df)*100:.1f}%)" for c in cats)
        comp_rows.append(
            {
                "category": "categorical",
                "feature": col,
                "included_n": int(len(cc_df)),
                "included_summary": inc_str,
                "excluded_n": int(len(excl_df)),
                "excluded_summary": exc_str,
                "p_value": float(p_val),
            }
        )

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUTPUT_DIR / "included_vs_excluded_comparison.csv", index=False)

    # 4. Multi-view image statistics per visit (R2-17)
    mv_rows = []
    for sp in ("train", "validation", "test", "ALL"):
        sub = cc_df if sp == "ALL" else cc_df[cc_df["split"] == sp]
        for mod_col, mod_name in (("n_photos", "Photographs"), ("n_radiographs", "Radiographs")):
            s = sub[mod_col]
            mv_rows.append(
                {
                    "split": sp,
                    "modality": mod_name,
                    "total_images": int(s.sum()),
                    "visits": int(len(s)),
                    "mean": float(s.mean()),
                    "sd": float(s.std(ddof=1)),
                    "median": float(s.median()),
                    "q25": float(s.quantile(0.25)),
                    "q75": float(s.quantile(0.75)),
                    "min": int(s.min()),
                    "max": int(s.max()),
                    "visits_single_view": int((s == 1).sum()),
                    "visits_multi_view": int((s > 1).sum()),
                    "pct_multi_view": float((s > 1).mean() * 100.0),
                }
            )
    mv_df = pd.DataFrame(mv_rows)
    mv_df.to_csv(OUTPUT_DIR / "multiview_image_statistics.csv", index=False)

    # 5. Malocclusion Subclass Breakdown (Class I / II / III) + Test Recall for ALL 7 scenarios (R2-25)
    if THIRTEEN_LABEL_CSV.exists():
        df13 = pd.read_csv(THIRTEEN_LABEL_CSV)
        maloc_cols = [
            "label_class_i_malocclusion",
            "label_class_ii_malocclusion",
            "label_class_iii_malocclusion",
        ]
        if all(c in df13.columns for c in maloc_cols):
            merged = cc_df[["checkup_id", "patient_id", "split", "label_malocclusion"]].merge(
                df13[["checkup_id", *maloc_cols]], on="checkup_id", how="left"
            )
            maloc_rows = []
            for sp in ("train", "validation", "test", "ALL"):
                sub = merged if sp == "ALL" else merged[merged["split"] == sp]
                c1 = sub["label_class_i_malocclusion"].astype(int)
                c2 = sub["label_class_ii_malocclusion"].astype(int)
                c3 = sub["label_class_iii_malocclusion"].astype(int)
                any_m = sub["label_malocclusion"].astype(int)
                overlap = ((c1 + c2 + c3) > 1).sum()
                maloc_rows.append(
                    {
                        "split": sp,
                        "total_visits": int(len(sub)),
                        "malocclusion_any": int(any_m.sum()),
                        "class_i": int(c1.sum()),
                        "class_ii": int(c2.sum()),
                        "class_iii": int(c3.sum()),
                        "multi_class_overlap_visits": int(overlap),
                    }
                )
            pd.DataFrame(maloc_rows).to_csv(OUTPUT_DIR / "malocclusion_subclass_distribution.csv", index=False)

            test_merged = merged[merged["split"] == "test"].reset_index(drop=True)
            maloc_idx = config.LABEL_NAMES.index("label_malocclusion")
            recall_rows = []
            for scen in SCENARIO_ORDER:
                probs = sigmoid(preds_store[scen]["none"]["test_logits"])[:, maloc_idx]
                preds = (probs >= 0.5).astype(int)
                for col, cname in zip(maloc_cols, ("Class I", "Class II", "Class III")):
                    mask = test_merged[col].astype(int).to_numpy() == 1
                    n_sub = int(mask.sum())
                    tp_sub = int(preds[mask].sum()) if n_sub > 0 else 0
                    recall_rows.append(
                        {
                            "scenario": scen,
                            "display_name": SCENARIO_DISPLAY[scen],
                            "subclass": cname,
                            "n_test_visits": n_sub,
                            "detected_tp": tp_sub,
                            "recall_sensitivity": tp_sub / n_sub if n_sub > 0 else float("nan"),
                        }
                    )
            pd.DataFrame(recall_rows).to_csv(OUTPUT_DIR / "malocclusion_subclass_test_recall_all7.csv", index=False)

    # 6. Software & Hardware Environment Audit (R2-34)
    env_info = {
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "pytorch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "transformers_version": transformers.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "gpu_vram_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if torch.cuda.is_available()
        else 0.0,
        "available_columns_in_labeled_csv": list(df6.columns),
    }
    (OUTPUT_DIR / "environment_audit.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    return {
        "flow_df": flow_df,
        "split_patient_df": split_patient_df,
        "comp_df": comp_df,
        "mv_df": mv_df,
        "env_info": env_info,
    }


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    preds_store, opt_thresholds_store, tta_df, th_df, per_lbl_df = run_all_scenarios_inference(device)

    df6 = pd.read_csv(SIX_LABEL_CSV)
    test_cc = df6[
        (df6["split"] == "test")
        & df6["photographs"].apply(is_non_empty)
        & df6["radiographs"].apply(is_non_empty)
        & df6[config.TEXT_COLUMNS].notna().any(axis=1)
    ].reset_index(drop=True)

    model_ci_df, paired_all21_df, tta_paired_df = run_patient_level_bootstrap(
        preds_store, opt_thresholds_store, test_cc
    )
    plot_pr_curves(preds_store)
    audits = run_cohort_and_metadata_audits(preds_store)

    print("\n" + "=" * 78)
    print("KEY SUMMARY TABLES")
    print("=" * 78)

    print("\n--- 1. ALL 7 SCENARIOS (UNIFORM NO-TTA) WITH 95% PATIENT-LEVEL BOOTSTRAP CIs ---")
    no_tta_ci = model_ci_df[model_ci_df["inference_mode"] == "none"][
        ["scenario", "macro_f1_05_formatted", "micro_f1_05_formatted", "macro_auroc_formatted", "macro_pr_auc_formatted", "exact_match_05_formatted"]
    ]
    print(no_tta_ci.to_string(index=False))

    print("\n--- 2. PAIRED BOOTSTRAP: FULL MULTIMODAL vs ALL OTHER 6 SCENARIOS (NO-TTA, MACRO-F1) ---")
    vs_full = paired_all21_df[
        (paired_all21_df["model_a"] == "full_multimodal")
        & (paired_all21_df["metric"] == "macro_f1_05")
    ][["comparison", "model_a_point", "model_b_point", "formatted", "p_value_holm_21pairs"]]
    print(vs_full.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- 3. PAIRED BOOTSTRAP: FULL MULTIMODAL vs TEXT ONLY (ALL 5 METRICS) ---")
    ft = paired_all21_df[
        (paired_all21_df["model_a"] == "full_multimodal")
        & (paired_all21_df["model_b"] == "text_only")
    ][["metric", "model_a_point", "model_b_point", "formatted", "p_value_holm_21pairs"]]
    print(ft.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- 4. PAIRED BOOTSTRAP: MATCHED IMAGE-TTA vs NO-TTA (MACRO-F1) ---")
    tta_f1 = tta_paired_df[tta_paired_df["metric"] == "macro_f1_05"][
        ["scenario", "model_a_point", "model_b_point", "formatted"]
    ]
    print(tta_f1.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- 5. COHORT FLOW (VISITS & UNIQUE PATIENTS) ---")
    print(audits["flow_df"].to_string(index=False))

    print("\n--- 6. COMPLETE-CASE UNIQUE PATIENTS PER SPLIT ---")
    print(
        audits["split_patient_df"][
            ["split", "visits", "unique_patients", "visits_per_patient_mean", "visits_per_patient_max", "pct_patients_multi_visit"]
        ].to_string(index=False, float_format=lambda x: f"{x:.2f}")
    )

    print("\n--- 7. ACTUAL SOFTWARE ENVIRONMENT (LOCAL .venv) ---")
    for k in ("python_version", "pytorch_version", "cuda_runtime_version", "transformers_version", "gpu_name", "gpu_vram_gb"):
        print(f"  {k:<24}: {audits['env_info'][k]}")

    print(f"\nAll Phase 2 artifacts saved to:\n  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()