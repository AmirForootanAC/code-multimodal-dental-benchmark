"""
Phase 3 - Part A: Missing Modality Sensitivity Evaluation (Local Laptop, No Retraining).

Directly addresses Reviewer 2 Comment #31 (R2-31) without retraining:
  1. Part A1 (Simulated Test-Time Missingness on Complete-Case Test Set, n=633 / 424 patients):
     Evaluates the trained V4 Full Multimodal checkpoint (epoch_037.pt) across all 7
     non-empty modality subsets using strict zero-imputation (and also reports the
     built-in routed visual fallback for single-visual-drop cases P+T and R+T).
     Computes patient-level cluster bootstrap 95% CIs (B=2000) and paired drops vs P+R+T.

  2. Part A2 (Natural Missingness on Naturally Radiograph-Missing Test Visits):
     Selects held-out test visits that naturally possess intraoral photographs and
     clinical text but lack radiographs. Evaluates:
       - Full Multimodal (P+R+T, epoch_037.pt) under zero-imputation & visual routing
       - Dedicated Photo+Text (P+T, epoch_033.pt)
       - Dedicated Clinical Text Only (T, epoch_025.pt)
     with patient-level cluster bootstrap 95% CIs (B=2000) and paired comparisons.

Outputs saved to:
    results/revision/phase3_missing_modality/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline.final_linear_v4 import config
from src.baseline.final_linear_v4.collate import complete_case_collate
from src.baseline.final_linear_v4.dataset import CompleteCaseDataset
from src.baseline.final_linear_v4.metrics import sigmoid
from src.baseline.final_linear_v4.model import FinalLinearV4, scale_with_full_gradient
from src.baseline.final_linear_v4.train import (
    get_device,
    make_loader,
    model_forward,
    move_batch_to_device,
)
from src.baseline.final_linear_v4.transforms import get_eval_transform
from src.baseline.image_loader import COdeImageLoader


# =============================================================================
# Configuration
# =============================================================================

V4_RESULTS_ROOT = PROJECT_ROOT / "results" / "baseline" / "final_linear_v4"
SIX_LABEL_CSV = config.DATASET_PATH
OUTPUT_DIR = PROJECT_ROOT / "results" / "revision" / "phase3_missing_modality"

BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 42

LABEL_DISPLAY = {
    "label_caries": "Caries",
    "label_gingivitis": "Gingivitis",
    "label_malocclusion": "Malocclusion",
    "label_pulpitis": "Pulpitis",
    "label_tooth_loss": "Tooth Loss",
    "label_tooth_structure_loss": "Tooth Structure Loss",
}


# =============================================================================
# Helpers
# =============================================================================

def is_non_empty(value) -> bool:
    return pd.notna(value) and str(value).strip() != ""


def parse_images(value) -> list[str]:
    if pd.isna(value):
        return []
    return [item.strip() for item in str(value).split(",") if item.strip()]


def load_v4_scenario_model(scenario: str, device: torch.device) -> tuple[FinalLinearV4, dict]:
    scenario_dir = V4_RESULTS_ROOT / scenario
    res_path = scenario_dir / "final_results.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Missing final_results.json: {res_path}")

    res = json.loads(res_path.read_text(encoding="utf-8"))
    cfg = res.get("config", {})
    model = FinalLinearV4(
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

    ckpt_dir = scenario_dir / "checkpoints"
    candidates = [ckpt_dir / f"epoch_{int(res['best_epoch']):03d}.pt"]
    for item in res.get("top_k_checkpoints", []):
        candidates.append(ckpt_dir / Path(item["path"]).name)
    candidates.append(ckpt_dir / "best_model.pt")

    ckpt_path = next((p for p in candidates if p.exists()), None)
    if ckpt_path is None:
        raise FileNotFoundError(f"Checkpoint not found for {scenario}. Checked: {candidates}")

    print(f"[{scenario}] Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, res


def eval_fast(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict:
    preds = (probs >= threshold).astype(np.int8)
    yt = y_true.astype(np.int8)

    tp = np.sum((yt == 1) & (preds == 1), axis=0).astype(np.float64)
    fp = np.sum((yt == 0) & (preds == 1), axis=0).astype(np.float64)
    fn = np.sum((yt == 1) & (preds == 0), axis=0).astype(np.float64)
    pos = tp + fn
    zero_pos = (pos == 0)

    denom_f1 = 2.0 * tp + fp + fn
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(zero_pos, np.nan, np.where(denom_f1 > 0, (2.0 * tp) / denom_f1, 0.0))

    tp_tot, fp_tot, fn_tot = tp.sum(), fp.sum(), fn.sum()
    micro_denom = 2.0 * tp_tot + fp_tot + fn_tot
    micro_f1 = float((2.0 * tp_tot) / micro_denom) if micro_denom > 0 else 0.0
    exact_match = float(np.mean(np.all(yt == preds, axis=1)))

    aurocs = np.full(yt.shape[1], np.nan, dtype=np.float64)
    praucs = np.full(yt.shape[1], np.nan, dtype=np.float64)
    for j in range(yt.shape[1]):
        p_cnt = int(yt[:, j].sum())
        if p_cnt == 0:
            continue
        praucs[j] = average_precision_score(yt[:, j], probs[:, j])
        if p_cnt < len(yt):
            aurocs[j] = roc_auc_score(yt[:, j], probs[:, j])

    return {
        "macro_f1": float(np.nanmean(f1)),
        "micro_f1": micro_f1,
        "macro_auroc": float(np.nanmean(aurocs)),
        "macro_pr_auc": float(np.nanmean(praucs)),
        "exact_match": exact_match,
        "per_label_f1": f1,
        "per_label_auroc": aurocs,
        "per_label_prauc": praucs,
    }


def run_patient_bootstrap_table(
    logits_map: dict[str, np.ndarray],
    y_true: np.ndarray,
    patient_ids: np.ndarray,
    ref_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)
    p_to_idx = [np.where(patient_ids == pid)[0] for pid in unique_patients]

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    resamples = [
        np.concatenate([p_to_idx[p] for p in rng.integers(0, n_patients, size=n_patients)])
        for _ in range(BOOTSTRAP_B)
    ]

    metrics_list = ("macro_f1", "micro_f1", "macro_auroc", "macro_pr_auc", "exact_match")
    points = {}
    boots = {}

    for key, logits in tqdm(logits_map.items(), desc="Patient-level Bootstrap"):
        probs = sigmoid(logits)
        points[key] = eval_fast(y_true, probs)
        bt = {m: np.empty(BOOTSTRAP_B) for m in metrics_list}
        bt["per_label_f1"] = np.empty((BOOTSTRAP_B, y_true.shape[1]))
        for b, idx in enumerate(resamples):
            r = eval_fast(y_true[idx], probs[idx])
            for m in metrics_list:
                bt[m][b] = r[m]
            bt["per_label_f1"][b] = r["per_label_f1"]
        boots[key] = bt

    # 1. Summary table with 95% CIs
    summary_rows = []
    for key in logits_map.keys():
        pt = points[key]
        bt = boots[key]
        row = {
            "condition": key,
            "n_visits": int(len(y_true)),
            "n_patients": int(n_patients),
        }
        for m in metrics_list:
            lo, hi = np.nanpercentile(bt[m], [2.5, 97.5])
            row[f"{m}_point"] = pt[m]
            row[f"{m}_ci_low"] = float(lo)
            row[f"{m}_ci_high"] = float(hi)
            row[f"{m}_formatted"] = f"{pt[m]:.4f} ({lo:.4f}–{hi:.4f})"
        summary_rows.append(row)

    # 2. Paired delta vs ref_key
    paired_rows = []
    for key in logits_map.keys():
        if key == ref_key:
            continue
        for m in metrics_list:
            delta_pt = float(points[key][m] - points[ref_key][m])
            diffs = boots[key][m] - boots[ref_key][m]
            valid = diffs[~np.isnan(diffs)]
            lo, hi = np.percentile(valid, [2.5, 97.5])
            p_two = float(min(1.0, 2.0 * min(np.mean(valid <= 0.0), np.mean(valid >= 0.0))))
            paired_rows.append(
                {
                    "condition": key,
                    "reference": ref_key,
                    "metric": m,
                    "condition_point": float(points[key][m]),
                    "reference_point": float(points[ref_key][m]),
                    "delta_point": delta_pt,
                    "delta_ci_low": float(lo),
                    "delta_ci_high": float(hi),
                    "p_value_two_sided": p_two,
                    "formatted": f"{delta_pt:+.4f} ({lo:+.4f} to {hi:+.4f}), p={p_two:.4f}",
                }
            )

    # 3. Per-label F1/AUROC/PR-AUC table
    per_label_rows = []
    for key in logits_map.keys():
        pt = points[key]
        bt = boots[key]
        for j, lbl in enumerate(config.LABEL_NAMES):
            lo, hi = np.nanpercentile(bt["per_label_f1"][:, j], [2.5, 97.5])
            per_label_rows.append(
                {
                    "condition": key,
                    "label": lbl,
                    "label_display": LABEL_DISPLAY[lbl],
                    "pos_count": int(y_true[:, j].sum()),
                    "f1_point": float(pt["per_label_f1"][j]),
                    "f1_ci_low": float(lo),
                    "f1_ci_high": float(hi),
                    "auroc": float(pt["per_label_auroc"][j]),
                    "pr_auc": float(pt["per_label_prauc"][j]),
                }
            )

    return pd.DataFrame(summary_rows), pd.DataFrame(paired_rows), pd.DataFrame(per_label_rows)


# =============================================================================
# Part A1: Simulated Missingness on Complete-Case Test Set (n=633)
# =============================================================================

@torch.no_grad()
def extract_full_branch_features(
    model: FinalLinearV4,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Single forward pass to cache branch outputs + exact reference logits."""
    model.eval()
    raw_photos, raw_radios, text_feats, ref_logits, labels_list = [], [], [], [], []

    for raw_batch in tqdm(loader, total=len(loader), desc="Extracting Full Model Test Features"):
        batch = move_batch_to_device(raw_batch, device)
        rp = model.photograph_aggregator(batch["images"])
        rr = model.radiograph_aggregator(batch["radiographs"])
        out_t = model.text_encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
        )
        tf = model.fusion_dropout(model.text_norm(out_t.last_hidden_state[:, 0]))
        full_logits = model_forward(model, batch)

        raw_photos.append(rp.cpu())
        raw_radios.append(rr.cpu())
        text_feats.append(tf.cpu())
        ref_logits.append(full_logits.cpu())
        labels_list.append(batch["labels"].cpu())

    return {
        "raw_photo": torch.cat(raw_photos, dim=0),
        "raw_radio": torch.cat(raw_radios, dim=0),
        "text_feat": torch.cat(text_feats, dim=0),
        "ref_logits": torch.cat(ref_logits, dim=0),
        "labels": torch.cat(labels_list, dim=0),
    }


@torch.no_grad()
def fuse_full_model_with_mask(
    model: FinalLinearV4,
    raw_photo: torch.Tensor | None,
    raw_radio: torch.Tensor | None,
    text_feat: torch.Tensor | None,
    device: torch.device,
    visual_fallback: str = "zero",
) -> np.ndarray:
    """
    Simulate missing modalities at inference time on the frozen Full Multimodal checkpoint.

    visual_fallback:
      - 'zero':   Strict zero-imputation for any absent branch; cross-modal synergy
                  is set to zero whenever either visual stream is missing.
      - 'routed': Uses FinalLinearV4's built-in single-visual-drop routing when
                  exactly one of (photograph, radiograph) is absent.
    """
    model.eval()
    ref_tensor = next(t for t in (raw_photo, raw_radio, text_feat) if t is not None)
    B = ref_tensor.size(0)

    rp = raw_photo.to(device) if raw_photo is not None else None
    rr = raw_radio.to(device) if raw_radio is not None else None
    tf = text_feat.to(device) if text_feat is not None else torch.zeros((B, 768), device=device)

    zero_v = torch.zeros((B, 128), device=device)
    synergy_scale = 0.5 * (model.photo_scale + model.radio_scale)

    if rp is not None and rr is not None:
        raw_syn = F.layer_norm(torch.max(rp, rr) + 0.5 * (rp + rr), (128,))
        p_f = scale_with_full_gradient(rp, model.photo_scale)
        r_f = scale_with_full_gradient(rr, model.radio_scale)
        s_f = scale_with_full_gradient(raw_syn, synergy_scale)
    elif rp is not None and rr is None:
        p_f = scale_with_full_gradient(rp, model.photo_scale)
        if visual_fallback == "routed":
            r_f = 0.5 * p_f
            s_f = p_f
        else:
            r_f = zero_v
            s_f = zero_v
    elif rp is None and rr is not None:
        r_f = scale_with_full_gradient(rr, model.radio_scale)
        if visual_fallback == "routed":
            p_f = 0.5 * r_f
            s_f = r_f
        else:
            p_f = zero_v
            s_f = zero_v
    else:
        p_f = zero_v
        r_f = zero_v
        s_f = zero_v

    norm_factor = 1.0 / math.sqrt(3.0)
    fused = torch.cat([p_f * norm_factor, r_f * norm_factor, s_f * norm_factor, tf], dim=1)
    logits = model.classifier(fused)
    return logits.detach().cpu().numpy()


def run_part_a1_simulated(full_model: FinalLinearV4, full_res: dict, device: torch.device) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print("PART A1: SIMULATED TEST-TIME MISSING MODALITY (COMPLETE-CASE TEST, n=633)")
    print("=" * 78)

    eval_tf = get_eval_transform(image_size=full_res.get("config", {}).get("image_size", config.IMAGE_SIZE))
    test_ds = CompleteCaseDataset(
        csv_path=SIX_LABEL_CSV,
        split="test",
        image_root=config.IMAGE_ROOT,
        modalities=("photograph", "radiograph", "text"),
        tokenizer_name=full_res.get("config", {}).get("text_model_name", config.TEXT_MODEL_NAME),
        max_length=full_res.get("config", {}).get("text_max_length", config.TEXT_MAX_LENGTH),
        photograph_transform=eval_tf,
        radiograph_transform=eval_tf,
    )
    test_loader = make_loader(test_ds, shuffle=False)
    feats = extract_full_branch_features(full_model, test_loader, device)

    rp, rr, tf = feats["raw_photo"], feats["raw_radio"], feats["text_feat"]
    y_true = feats["labels"].numpy().astype(int)
    patient_ids = test_ds.df["patient_id"].astype(str).to_numpy()

    recon_full = fuse_full_model_with_mask(full_model, rp, rr, tf, device, visual_fallback="zero")
    max_diff = float(np.max(np.abs(recon_full - feats["ref_logits"].numpy())))
    ref_m = eval_fast(y_true, sigmoid(recon_full))
    print(f"Sanity check: max|reconstructed - forward| = {max_diff:.2e} | Macro-F1 = {ref_m['macro_f1']:.4f}")
    if max_diff > 1e-4:
        raise RuntimeError(f"Feature reconstruction mismatch: {max_diff}")

    logits_map = {
        "Full_PRT (Reference)": recon_full,
        "Drop_Radio_PT (Zero-Impute)": fuse_full_model_with_mask(full_model, rp, None, tf, device, "zero"),
        "Drop_Radio_PT (Routed-Fallback)": fuse_full_model_with_mask(full_model, rp, None, tf, device, "routed"),
        "Drop_Photo_RT (Zero-Impute)": fuse_full_model_with_mask(full_model, None, rr, tf, device, "zero"),
        "Drop_Photo_RT (Routed-Fallback)": fuse_full_model_with_mask(full_model, None, rr, tf, device, "routed"),
        "Drop_BothVisual_T (Zero-Impute)": fuse_full_model_with_mask(full_model, None, None, tf, device, "zero"),
        "Drop_Text_PR (Zero-Impute)": fuse_full_model_with_mask(full_model, rp, rr, None, device, "zero"),
        "Drop_RadioText_P (Zero-Impute)": fuse_full_model_with_mask(full_model, rp, None, None, device, "zero"),
        "Drop_PhotoText_R (Zero-Impute)": fuse_full_model_with_mask(full_model, None, rr, None, device, "zero"),
    }

    summary_df, paired_df, per_lbl_df = run_patient_bootstrap_table(
        logits_map=logits_map,
        y_true=y_true,
        patient_ids=patient_ids,
        ref_key="Full_PRT (Reference)",
    )

    summary_df.to_csv(OUTPUT_DIR / "simulated_missingness_summary.csv", index=False)
    paired_df.to_csv(OUTPUT_DIR / "simulated_missingness_paired_vs_full.csv", index=False)
    per_lbl_df.to_csv(OUTPUT_DIR / "simulated_missingness_per_label.csv", index=False)

    print("\n--- SIMULATED MISSINGNESS SUMMARY (Complete-Case Test n=633 / 424 patients) ---")
    cols = ["condition", "macro_f1_formatted", "micro_f1_formatted", "macro_auroc_formatted", "macro_pr_auc_formatted", "exact_match_formatted"]
    print(summary_df[cols].to_string(index=False))
    return summary_df


# =============================================================================
# Part A2: Natural Missingness (Test Visits With Photo + Text, Missing Radio)
# =============================================================================

class NaturalPhotoTextTestDataset(Dataset):
    """Held-out test visits naturally possessing photographs + text but lacking radiographs."""

    def __init__(self, df: pd.DataFrame, image_root: Path, transform, tokenizer_name: str, max_length: int):
        self.df = df.reset_index(drop=True)
        self.photo_loader = COdeImageLoader(Path(image_root), transform)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

    def build_text(self, row) -> str:
        parts = []
        for col in config.TEXT_COLUMNS:
            if pd.notna(row[col]) and str(row[col]).strip():
                parts.append(str(row[col]).strip())
        return " ".join(parts)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        encoded = self.tokenizer(
            self.build_text(row),
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "checkup_id": row["checkup_id"],
            "patient_id": row["patient_id"],
            "labels": torch.tensor(row[config.LABEL_NAMES].astype(float).values, dtype=torch.float32),
            "images": [self.photo_loader.load(fn, "photograph") for fn in parse_images(row["photographs"])],
            "input_ids": encoded["input_ids"].squeeze(0),
            "attention_mask": encoded["attention_mask"].squeeze(0),
        }


@torch.no_grad()
def run_part_a2_natural(full_model: FinalLinearV4, full_res: dict, device: torch.device) -> pd.DataFrame:
    print("\n" + "=" * 78)
    print("PART A2: NATURAL MISSINGNESS TEST COHORT (PHOTO + TEXT PRESENT, RADIOGRAPH ABSENT)")
    print("=" * 78)

    df6 = pd.read_csv(SIX_LABEL_CSV)
    nat_mask = (
        (df6["split"] == "test")
        & df6["photographs"].apply(is_non_empty)
        & (~df6["radiographs"].apply(is_non_empty))
        & df6[config.TEXT_COLUMNS].notna().any(axis=1)
    )
    nat_df = df6.loc[nat_mask].copy().reset_index(drop=True)
    n_visits = len(nat_df)
    n_patients = int(nat_df["patient_id"].nunique())
    print(f"Naturally radiograph-missing test cohort: {n_visits} visits across {n_patients} unique patients.")

    prev_info = {
        "n_visits": n_visits,
        "n_unique_patients": n_patients,
        "label_positives": {lbl: int(nat_df[lbl].sum()) for lbl in config.LABEL_NAMES},
        "label_prevalence_pct": {lbl: round(float(nat_df[lbl].mean() * 100.0), 2) for lbl in config.LABEL_NAMES},
    }
    (OUTPUT_DIR / "natural_missingness_cohort_info.json").write_text(json.dumps(prev_info, indent=2), encoding="utf-8")

    eval_tf = get_eval_transform(image_size=full_res.get("config", {}).get("image_size", config.IMAGE_SIZE))
    nat_ds = NaturalPhotoTextTestDataset(
        df=nat_df,
        image_root=config.IMAGE_ROOT,
        transform=eval_tf,
        tokenizer_name=full_res.get("config", {}).get("text_model_name", config.TEXT_MODEL_NAME),
        max_length=full_res.get("config", {}).get("text_max_length", config.TEXT_MAX_LENGTH),
    )
    nat_loader = DataLoader(
        nat_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        collate_fn=complete_case_collate,
    )

    # 1. Extract photo + text features from Full Multimodal checkpoint
    raw_photos, text_feats, labels_list = [], [], []
    for raw_batch in tqdm(nat_loader, total=len(nat_loader), desc="Full Model on Natural Missingness"):
        batch = move_batch_to_device(raw_batch, device)
        rp = full_model.photograph_aggregator(batch["images"])
        out_t = full_model.text_encoder(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
        tf = full_model.fusion_dropout(full_model.text_norm(out_t.last_hidden_state[:, 0]))
        raw_photos.append(rp.cpu())
        text_feats.append(tf.cpu())
        labels_list.append(batch["labels"].cpu())

    rp_nat = torch.cat(raw_photos, dim=0)
    tf_nat = torch.cat(text_feats, dim=0)
    y_true_nat = torch.cat(labels_list, dim=0).numpy().astype(int)
    patient_ids_nat = nat_df["patient_id"].astype(str).to_numpy()

    logits_full_zero = fuse_full_model_with_mask(full_model, rp_nat, None, tf_nat, device, "zero")
    logits_full_routed = fuse_full_model_with_mask(full_model, rp_nat, None, tf_nat, device, "routed")

    # 2. Dedicated Photo+Text (P+T) model on the exact same naturally incomplete visits
    pt_model, _ = load_v4_scenario_model("image_text", device)
    pt_logits_list = []
    for raw_batch in tqdm(nat_loader, total=len(nat_loader), desc="Dedicated P+T on Natural Missingness"):
        batch = move_batch_to_device(raw_batch, device)
        pt_logits_list.append(model_forward(pt_model, batch).detach().cpu().numpy())
    logits_pt_dedicated = np.concatenate(pt_logits_list, axis=0)
    del pt_model

    # 3. Dedicated Clinical Text Only (T) model on the exact same naturally incomplete visits
    t_model, _ = load_v4_scenario_model("text_only", device)
    t_logits_list = []
    for raw_batch in tqdm(nat_loader, total=len(nat_loader), desc="Dedicated Text-Only on Natural Missingness"):
        batch = move_batch_to_device(raw_batch, device)
        t_logits_list.append(
            t_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).detach().cpu().numpy()
        )
    logits_t_dedicated = np.concatenate(t_logits_list, axis=0)
    del t_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logits_map = {
        "Dedicated_TextOnly_T": logits_t_dedicated,
        "Dedicated_PhotoText_PT": logits_pt_dedicated,
        "FullModel_ZeroImpute_Radio": logits_full_zero,
        "FullModel_RoutedFallback_Radio": logits_full_routed,
    }

    summary_df, paired_df, per_lbl_df = run_patient_bootstrap_table(
        logits_map=logits_map,
        y_true=y_true_nat,
        patient_ids=patient_ids_nat,
        ref_key="Dedicated_PhotoText_PT",
    )

    summary_df.to_csv(OUTPUT_DIR / "natural_missingness_summary.csv", index=False)
    paired_df.to_csv(OUTPUT_DIR / "natural_missingness_paired_vs_dedicated_pt.csv", index=False)
    per_lbl_df.to_csv(OUTPUT_DIR / "natural_missingness_per_label.csv", index=False)

    print(f"\n--- NATURAL MISSINGNESS SUMMARY (Test Visits Without Radiograph: n={n_visits} / {n_patients} patients) ---")
    cols = ["condition", "macro_f1_formatted", "micro_f1_formatted", "macro_auroc_formatted", "macro_pr_auc_formatted", "exact_match_formatted"]
    print(summary_df[cols].to_string(index=False))
    return summary_df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Device: {device}")

    full_model, full_res = load_v4_scenario_model("full_multimodal", device)
    run_part_a1_simulated(full_model, full_res, device)
    run_part_a2_natural(full_model, full_res, device)
    print(f"\nAll Phase 3 Part A artifacts saved to:\n  {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
