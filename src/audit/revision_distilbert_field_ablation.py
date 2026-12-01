"""
DistilBERT Field-Level Text Ablation (Revision Experiment for R1 #2 & R2 #10).

Trains the exact V4 text-only DistilBERT architecture on restricted subsets
of clinical text fields while preserving the canonical complete-case cohort
(2,935 train / 627 val / 633 test).

Outputs:
    results/revision/text_field_ablation/
        <experiment_name>/final_results.json
        <experiment_name>/test_logits.npy
        <experiment_name>/test_labels.npy
        summary.csv
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.optim.lr_scheduler import CosineAnnealingLR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline.final_linear_v4 import config
from src.baseline.final_linear_v4.dataset import CompleteCaseDataset
from src.baseline.final_linear_v4.metrics import compute_metrics, optimize_thresholds
from src.baseline.final_linear_v4.model import FinalLinearV4
from src.baseline.final_linear_v4.train import (
    build_criterion,
    build_optimizer,
    create_grad_scaler,
    get_device,
    make_loader,
    predict,
    set_seed,
    set_warmup_learning_rate,
    train_one_epoch,
)


OUTPUT_ROOT = PROJECT_ROOT / "results" / "revision" / "text_field_ablation"

EXPERIMENTS = {
    "without_examination": [
        "chief_complaint",
        "present_illness",
        "past_medical_record",
    ],
    "only_examination": ["examination"],
    "only_chief_complaint": ["chief_complaint"],
    "only_present_illness": ["present_illness"],
    "only_past_medical_record": ["past_medical_record"],
}


class FieldAblationTextDataset(CompleteCaseDataset):
    """Keeps the exact canonical complete-case cohort but restricts build_text()."""

    def __init__(self, active_text_columns: list[str], **kwargs):
        self.active_text_columns = list(active_text_columns)
        super().__init__(**kwargs)

    def build_text(self, row):
        parts = []
        for column in self.active_text_columns:
            if pd.notna(row[column]) and str(row[column]).strip():
                parts.append(str(row[column]).strip())
        return " ".join(parts)


def compute_macro_prauc(logits: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    per_label = {}
    vals = []
    for i, name in enumerate(config.LABEL_NAMES):
        ap = float(average_precision_score(labels[:, i], probs[:, i]))
        per_label[name] = ap
        vals.append(ap)
    return float(np.mean(vals)), per_label


def run_one_experiment(exp_name: str, fields: list[str], device: torch.device) -> dict:
    out_dir = OUTPUT_ROOT / exp_name
    results_path = out_dir / "final_results.json"

    if results_path.exists():
        print(f"[SKIP] {exp_name} already completed: {results_path}")
        return json.loads(results_path.read_text(encoding="utf-8"))

    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config.SEED)

    print("\n" + "=" * 72)
    print(f"DISTILBERT FIELD ABLATION: {exp_name}")
    print(f"Fields: {fields}")
    print("=" * 72)

    datasets = {}
    for split in ("train", "validation", "test"):
        datasets[split] = FieldAblationTextDataset(
            active_text_columns=fields,
            csv_path=config.DATASET_PATH,
            split=split,
            image_root=config.IMAGE_ROOT,
            modalities=("text",),
            tokenizer_name=config.TEXT_MODEL_NAME,
            max_length=config.TEXT_MAX_LENGTH,
        )

    train_loader = make_loader(datasets["train"], shuffle=True)
    val_loader = make_loader(datasets["validation"], shuffle=False)
    test_loader = make_loader(datasets["test"], shuffle=False)

    criterion = build_criterion(datasets["train"], device)

    model = FinalLinearV4(
        modalities=("text",),
        text_model_name=config.TEXT_MODEL_NAME,
        num_labels=config.NUM_LABELS,
        pretrained_image=False,
        freeze_image_encoder=True,
        freeze_text_layers=config.FREEZE_TEXT_LAYERS,
        text_internal_dropout=config.TEXT_INTERNAL_DROPOUT,
        dropout=config.DROPOUT,
        modality_dropout=config.MODALITY_DROPOUT,
    ).to(device)

    optimizer = build_optimizer(model)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(config.NUM_EPOCHS - config.WARMUP_EPOCHS, 1),
        eta_min=1e-7,
    )
    scaler = create_grad_scaler(device)

    best_val_f1 = -math.inf
    best_epoch = None
    best_state = None
    patience = 0
    history = []
    start_time = time.time()

    for epoch in range(1, config.NUM_EPOCHS + 1):
        if epoch <= config.WARMUP_EPOCHS:
            set_warmup_learning_rate(optimizer, epoch - 1)

        train_loss, train_metrics, _, _ = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, epoch
        )

        val_logits, val_labels = predict(
            model, val_loader, device, use_tta=False, description=f"Epoch {epoch:02d} [Val]"
        )
        val_metrics = compute_metrics(
            val_logits,
            val_labels,
            threshold=config.DEFAULT_THRESHOLD,
            label_names=config.LABEL_NAMES,
        )

        if epoch > config.WARMUP_EPOCHS:
            scheduler.step()

        cur_f1 = float(val_metrics["macro_f1"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "train_macro_f1": float(train_metrics["macro_f1"]),
                "val_macro_f1": cur_f1,
                "val_auroc": float(val_metrics["auroc"]),
            }
        )

        if cur_f1 > best_val_f1:
            best_val_f1 = cur_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        print(
            f"Epoch {epoch:02d} | Train Loss {train_loss:.4f} | "
            f"Val Macro-F1 {cur_f1:.4f} | Val AUROC {val_metrics['auroc']:.4f} | "
            f"Patience {patience}/{config.EARLY_STOPPING_PATIENCE}"
        )

        if patience >= config.EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    model.load_state_dict(best_state)
    val_logits, val_labels = predict(model, val_loader, device, use_tta=False, description="[Best Val]")
    test_logits, test_labels = predict(model, test_loader, device, use_tta=False, description="[Best Test]")

    opt_thresholds = optimize_thresholds(
        val_logits,
        val_labels,
        minimum=config.THRESHOLD_MIN,
        maximum=config.THRESHOLD_MAX,
        step=config.THRESHOLD_STEP,
    )

    test_default = compute_metrics(
        test_logits, test_labels, threshold=config.DEFAULT_THRESHOLD, label_names=config.LABEL_NAMES
    )
    test_opt = compute_metrics(
        test_logits, test_labels, threshold=opt_thresholds, label_names=config.LABEL_NAMES
    )
    macro_prauc, per_label_prauc = compute_macro_prauc(test_logits, test_labels)

    # Save raw logits/labels for downstream paired bootstrap CIs
    np.save(out_dir / "val_logits.npy", val_logits)
    np.save(out_dir / "val_labels.npy", val_labels)
    np.save(out_dir / "test_logits.npy", test_logits)
    np.save(out_dir / "test_labels.npy", test_labels)

    results = {
        "experiment": exp_name,
        "fields": fields,
        "seed": config.SEED,
        "best_epoch": int(best_epoch),
        "best_val_macro_f1": float(best_val_f1),
        "optimized_thresholds": np.asarray(opt_thresholds).tolist(),
        "test_default": test_default,
        "test_optimized": test_opt,
        "test_macro_prauc": macro_prauc,
        "test_per_label_prauc": per_label_prauc,
        "elapsed_seconds": float(time.time() - start_time),
        "history": history,
    }

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(
        f"[DONE] {exp_name} | Best Ep {best_epoch} | "
        f"Test Macro-F1={test_default['macro_f1']:.4f} | "
        f"Micro-F1={test_default['micro_f1']:.4f} | "
        f"AUROC={test_default['auroc']:.4f} | "
        f"PR-AUC={macro_prauc:.4f}"
    )
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiments",
        nargs="+",
        default=list(EXPERIMENTS.keys()),
        choices=list(EXPERIMENTS.keys()),
    )
    args = parser.parse_args()

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = get_device()
    print(f"Using device: {device}")

    rows = []
    for exp_name in args.experiments:
        res = run_one_experiment(exp_name, EXPERIMENTS[exp_name], device)
        td = res["test_default"]
        to = res["test_optimized"]
        rows.append(
            {
                "experiment": exp_name,
                "fields": " + ".join(res["fields"]),
                "best_epoch": res["best_epoch"],
                "test_macro_f1_05": td["macro_f1"],
                "test_micro_f1_05": td["micro_f1"],
                "test_auroc": td["auroc"],
                "test_macro_prauc": res["test_macro_prauc"],
                "test_exact_match_05": td["accuracy"],
                "test_macro_f1_opt": to["macro_f1"],
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(OUTPUT_ROOT / "summary.csv", index=False)
    print("\n=== DISTILBERT FIELD ABLATION SUMMARY ===")
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()