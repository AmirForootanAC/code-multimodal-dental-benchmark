"""
Phase 3 (v2) - Parts B & C: Modular Kaggle Training Suite (Seed-Controlled Init + --task all).

Revision Round 2 Update (addresses Reviewer 1 Comment 1 & Comment 2):
  - Fixes initialization RNG ordering: `set_seed(seed)` is now called INSIDE
    `execute_training_run()` strictly BEFORE dataset construction, DataLoader
    creation, and `model_builder()` instantiation (matching `train.py`).
  - Adds `--task all` to the CLI (runs `ablation` -> `multiseed` -> `summarize`)
    so the script matches README reproduction instructions.
  - Saves outputs to a versioned directory (`results/revision/phase3_v2` by default)
    and logs `num_workers`, `seed_before_model_init`, and full training config in
    every `final_results.json`.

Covers:
  - Part B (`--task ablation`, Table 12; seed=42):
      Controlled factorial ablation of GPMB & Tri-Stream Visual Synergy plus simple
      fusion baselines under identical P+R+T inputs and per-epoch branch-level L2
      gradient norm logging:
        1. plain_concat       (1024-D: [Photo, Radio, Text], no GPMB, no Synergy)
        2. elem_mean          ( 896-D: [0.5*(Photo+Radio), Text], no GPMB)
        3. elem_max           ( 896-D: [max(Photo, Radio), Text], no GPMB)
        4. gpmb_only          (1024-D: [GPMB(Photo), GPMB(Radio), Text])
        5. synergy_only       (1152-D: [Photo, Radio, Synergy]/sqrt(3) + Text, no GPMB)
        6. full_gpmb_synergy  (1152-D: Exact V4 GPMB + Tri-Stream Synergy + grad logging)

  - Part C (`--task multiseed`, Table 14; seeds 123 and 2026):
      Multi-seed reproducibility benchmark for `text_only` and `full_multimodal`
      paired with existing primary seed 42 runs from `train.py`.

  - Full pipeline (`--task all`):
      Runs Part B (`ablation`), then Part C (`multiseed`), then `summarize`.

  - Summary (`--task summarize`):
      Aggregates all completed Part B and Part C runs into publication-ready CSV tables.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from sklearn.metrics import average_precision_score
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoConfig, AutoModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baseline.final_linear_v4 import config
from src.baseline.final_linear_v4.collate import complete_case_collate
from src.baseline.final_linear_v4.dataset import CompleteCaseDataset
from src.baseline.final_linear_v4.metrics import compute_metrics, optimize_thresholds, sigmoid
from src.baseline.final_linear_v4.model import (
    FinalLinearV4,
    StrongImageAggregator,
    scale_with_full_gradient,
)
from src.baseline.final_linear_v4.train import (
    amp_enabled,
    atomic_torch_save,
    build_criterion,
    collect_parameters,
    create_grad_scaler,
    current_learning_rates,
    freeze_batchnorm_statistics,
    get_device,
    get_rng_state,
    model_forward,
    move_batch_to_device,
    parameter_counts,
    predict,
    restore_rng_state,
    set_seed,
    set_warmup_learning_rate,
)
from src.baseline.final_linear_v4.transforms import get_eval_transform, get_train_transform


# =============================================================================
# Constants
# =============================================================================

ABLATION_VARIANTS = (
    "plain_concat",
    "elem_mean",
    "elem_max",
    "gpmb_only",
    "synergy_only",
    "full_gpmb_synergy",
)

MULTISEED_SCENARIOS = ("text_only", "full_multimodal")

LIGHTWEIGHT_EXTENSIONS = {".json", ".csv", ".npy", ".npz", ".png", ".pdf", ".txt", ".md"}


# =============================================================================
# Ablation Architecture (Exact V4 Encoders, Configurable Fusion Head)
# =============================================================================

class AblationMultimodalV4(nn.Module):
    """
    Controlled P+R+T architecture sharing the exact ResNet-50+CBAM+Projection
    and DistilBERT encoders of FinalLinearV4 while varying only the fusion mechanism.
    """

    def __init__(
        self,
        fusion_mode: str,
        text_model_name: str = config.TEXT_MODEL_NAME,
        num_labels: int = config.NUM_LABELS,
        pretrained_image: bool = config.PRETRAINED_IMAGE_ENCODER,
        freeze_image_encoder: bool = config.FREEZE_IMAGE_ENCODER,
        freeze_text_layers: int = config.FREEZE_TEXT_LAYERS,
        text_internal_dropout: float = config.TEXT_INTERNAL_DROPOUT,
        dropout: float = config.DROPOUT,
    ):
        super().__init__()
        if fusion_mode not in ABLATION_VARIANTS:
            raise ValueError(f"Unknown fusion_mode: {fusion_mode}")

        self.fusion_mode = fusion_mode
        self.modalities = ("photograph", "radiograph", "text")
        self.num_labels = num_labels
        self.use_gpmb = fusion_mode in ("gpmb_only", "full_gpmb_synergy")

        # Identical image encoders
        self.photograph_aggregator = StrongImageAggregator(
            pretrained=pretrained_image,
            freeze_encoder=freeze_image_encoder,
            dropout=dropout,
        )
        self.radiograph_aggregator = StrongImageAggregator(
            pretrained=pretrained_image,
            freeze_encoder=freeze_image_encoder,
            dropout=dropout,
        )

        if self.use_gpmb:
            self.photo_scale = nn.Parameter(torch.full((1, 128), -0.85))
            self.radio_scale = nn.Parameter(torch.full((1, 128), -0.85))

        # Identical text encoder
        text_config = AutoConfig.from_pretrained(text_model_name)
        if hasattr(text_config, "dropout"):
            text_config.dropout = float(text_internal_dropout)
        if hasattr(text_config, "attention_dropout"):
            text_config.attention_dropout = float(text_internal_dropout)

        self.text_encoder = AutoModel.from_pretrained(text_model_name, config=text_config)
        if hasattr(self.text_encoder, "embeddings"):
            for param in self.text_encoder.embeddings.parameters():
                param.requires_grad = False
        if hasattr(self.text_encoder, "transformer") and freeze_text_layers > 0:
            for layer in self.text_encoder.transformer.layer[:freeze_text_layers]:
                for param in layer.parameters():
                    param.requires_grad = False

        self.text_norm = nn.LayerNorm(768)
        self.fusion_dropout = nn.Dropout(dropout)

        if fusion_mode in ("elem_mean", "elem_max"):
            visual_dim = 128
        elif fusion_mode in ("plain_concat", "gpmb_only"):
            visual_dim = 256
        else:  # synergy_only, full_gpmb_synergy
            visual_dim = 384

        self.classifier = nn.Linear(visual_dim + 768, num_labels)

    def forward(self, images=None, radiographs=None, input_ids=None, attention_mask=None):
        raw_photo = self.photograph_aggregator(images)
        raw_radio = self.radiograph_aggregator(radiographs)

        outputs = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_features = self.fusion_dropout(self.text_norm(outputs.last_hidden_state[:, 0]))

        if self.fusion_mode == "plain_concat":
            fused = torch.cat([raw_photo, raw_radio, text_features], dim=1)

        elif self.fusion_mode == "elem_mean":
            vis = 0.5 * (raw_photo + raw_radio)
            fused = torch.cat([vis, text_features], dim=1)

        elif self.fusion_mode == "elem_max":
            vis = torch.max(raw_photo, raw_radio)
            fused = torch.cat([vis, text_features], dim=1)

        elif self.fusion_mode == "gpmb_only":
            p_f = scale_with_full_gradient(raw_photo, self.photo_scale)
            r_f = scale_with_full_gradient(raw_radio, self.radio_scale)
            fused = torch.cat([p_f, r_f, text_features], dim=1)

        elif self.fusion_mode == "synergy_only":
            raw_syn = F.layer_norm(
                torch.max(raw_photo, raw_radio) + 0.5 * (raw_photo + raw_radio),
                (128,),
            )
            nf = 1.0 / math.sqrt(3.0)
            fused = torch.cat([raw_photo * nf, raw_radio * nf, raw_syn * nf, text_features], dim=1)

        elif self.fusion_mode == "full_gpmb_synergy":
            raw_syn = F.layer_norm(
                torch.max(raw_photo, raw_radio) + 0.5 * (raw_photo + raw_radio),
                (128,),
            )
            p_f = scale_with_full_gradient(raw_photo, self.photo_scale)
            r_f = scale_with_full_gradient(raw_radio, self.radio_scale)
            s_scale = 0.5 * (self.photo_scale + self.radio_scale)
            s_f = scale_with_full_gradient(raw_syn, s_scale)
            nf = 1.0 / math.sqrt(3.0)
            fused = torch.cat([p_f * nf, r_f * nf, s_f * nf, text_features], dim=1)

        else:
            raise ValueError(f"Unhandled fusion_mode: {self.fusion_mode}")

        return self.classifier(fused)


# =============================================================================
# Optimizer, Gradient Norms & Metrics Helpers
# =============================================================================

def build_v4_optimizer(model: nn.Module) -> AdamW:
    """Exact differential LR & weight-decay grouping matching final_linear_v4/train.py."""
    backbone_params, image_head_params, text_params, head_params = [], [], [], []

    for name in ("photograph_aggregator", "radiograph_aggregator"):
        if hasattr(model, name):
            mod = getattr(model, name)
            for sub in (mod.layer0, mod.layer1, mod.layer2, mod.layer3, mod.layer4):
                backbone_params.extend(collect_parameters(sub))
            for sub in (mod.cbam, mod.projection):
                image_head_params.extend(collect_parameters(sub))

    if hasattr(model, "text_encoder"):
        text_params.extend(collect_parameters(model.text_encoder))
    if hasattr(model, "text_norm"):
        head_params.extend(collect_parameters(model.text_norm))
    if hasattr(model, "photo_scale"):
        head_params.append(model.photo_scale)
    if hasattr(model, "radio_scale"):
        head_params.append(model.radio_scale)
    head_params.extend(collect_parameters(model.classifier))

    groups = []
    if backbone_params:
        groups.append({"name": "backbone", "params": backbone_params, "lr": config.BACKBONE_LR, "base_lr": config.BACKBONE_LR, "weight_decay": 0.03})
    if image_head_params:
        groups.append({"name": "image_head", "params": image_head_params, "lr": config.IMAGE_HEAD_LR, "base_lr": config.IMAGE_HEAD_LR, "weight_decay": 0.03})
    if text_params:
        groups.append({"name": "text", "params": text_params, "lr": config.TEXT_LR, "base_lr": config.TEXT_LR, "weight_decay": config.WEIGHT_DECAY})
    if head_params:
        groups.append({"name": "head", "params": head_params, "lr": config.CLASSIFIER_LR, "base_lr": config.CLASSIFIER_LR, "weight_decay": config.WEIGHT_DECAY})

    return AdamW(groups, weight_decay=config.WEIGHT_DECAY)


def _l2_grad_norm(modules: list[nn.Module]) -> tuple[float, bool]:
    sq_sum = 0.0
    for mod in modules:
        for p in mod.parameters():
            if p.requires_grad and p.grad is not None:
                if not torch.isfinite(p.grad).all():
                    return float("nan"), False
                sq_sum += float(p.grad.detach().float().pow(2).sum().item())
    return math.sqrt(sq_sum), True


def compute_branch_grad_norms(model: nn.Module) -> dict[str, float] | None:
    """Measure unclipped L2 gradient norms per modality branch after scaler.unscale_()."""
    stats = {}

    if hasattr(model, "photograph_aggregator"):
        ag = model.photograph_aggregator
        bb_n, ok1 = _l2_grad_norm([ag.layer0, ag.layer1, ag.layer2, ag.layer3, ag.layer4])
        hd_n, ok2 = _l2_grad_norm([ag.cbam, ag.projection])
        if not (ok1 and ok2):
            return None
        stats["photo_backbone"] = bb_n
        stats["photo_head"] = hd_n
        stats["photo_total"] = math.sqrt(bb_n**2 + hd_n**2)

    if hasattr(model, "radiograph_aggregator"):
        ag = model.radiograph_aggregator
        bb_n, ok1 = _l2_grad_norm([ag.layer0, ag.layer1, ag.layer2, ag.layer3, ag.layer4])
        hd_n, ok2 = _l2_grad_norm([ag.cbam, ag.projection])
        if not (ok1 and ok2):
            return None
        stats["radio_backbone"] = bb_n
        stats["radio_head"] = hd_n
        stats["radio_total"] = math.sqrt(bb_n**2 + hd_n**2)

    if hasattr(model, "text_encoder"):
        tx_n, ok = _l2_grad_norm([model.text_encoder])
        if not ok:
            return None
        stats["text_encoder"] = tx_n

    cls_n, ok = _l2_grad_norm([model.classifier])
    if not ok:
        return None
    stats["classifier"] = cls_n

    if "photo_total" in stats and "radio_total" in stats and "text_encoder" in stats:
        stats["visual_mean_to_text_ratio"] = (
            0.5 * (stats["photo_total"] + stats["radio_total"])
            / max(stats["text_encoder"], 1e-12)
        )
    return stats


def compute_macro_prauc(logits: np.ndarray, labels: np.ndarray) -> tuple[float, dict]:
    probs = sigmoid(logits)
    per_lbl = {}
    vals = []
    for j, name in enumerate(config.LABEL_NAMES):
        ap = float(average_precision_score(labels[:, j], probs[:, j]))
        per_lbl[name] = ap
        vals.append(ap)
    return float(np.mean(vals)), per_lbl


def capture_environment_audit(output_root: Path) -> dict:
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
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "environment_audit.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")
    return env_info


# =============================================================================
# Automatic Kaggle Dataset Export Helper
# =============================================================================

def sync_to_kaggle_dataset(
    output_root: Path,
    dataset_slug: str | None,
    message: str,
) -> None:
    """
    Mirrors lightweight result artifacts (JSON/CSV/NPY/PNG, excluding bulky .pt checkpoints)
    into a staging directory and pushes a new version to the target Kaggle Dataset.
    Never raises on network/API failure so training cannot be interrupted.
    """
    if not dataset_slug:
        return

    staging_dir = output_root.parent / "_kaggle_dataset_staging_v2"
    try:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        staging_dir.mkdir(parents=True, exist_ok=True)

        copied = 0
        for src in output_root.rglob("*"):
            if src.is_file() and src.suffix.lower() in LIGHTWEIGHT_EXTENSIONS:
                rel = src.relative_to(output_root)
                if "checkpoints" in rel.parts:
                    continue
                dst = staging_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                copied += 1

        title = dataset_slug.split("/")[-1].replace("-", " ").replace("_", " ").title()
        meta = {
            "title": title,
            "id": dataset_slug,
            "licenses": [{"name": "CC0-1.0"}],
        }
        (staging_dir / "dataset-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        print(f"\n[KAGGLE SYNC] Pushing {copied} lightweight files to dataset '{dataset_slug}'...")
        ver_cmd = [
            "kaggle", "datasets", "version",
            "-p", str(staging_dir),
            "-m", message,
            "--dir-mode", "zip",
        ]
        res = subprocess.run(ver_cmd, capture_output=True, text=True)
        if res.returncode == 0:
            print(f"[KAGGLE SYNC] Version pushed successfully: {res.stdout.strip()}")
            return

        print(f"[KAGGLE SYNC] Version push returned {res.returncode}; attempting initial create...")
        crt_cmd = [
            "kaggle", "datasets", "create",
            "-p", str(staging_dir),
            "--dir-mode", "zip",
        ]
        res2 = subprocess.run(crt_cmd, capture_output=True, text=True)
        if res2.returncode == 0:
            print(f"[KAGGLE SYNC] Dataset created successfully: {res2.stdout.strip()}")
        else:
            print("[KAGGLE SYNC][WARN] Sync failed (outputs are still safe locally).")
            print(f"  version stderr: {res.stderr.strip()}")
            print(f"  create  stderr: {res2.stderr.strip()}")
    except Exception as exc:
        print(f"[KAGGLE SYNC][WARN] Exception during sync (outputs are safe locally): {exc}")


# =============================================================================
# Core Crash-Safe Training Engine (Seed-Controlled Before Model Construction)
# =============================================================================

def build_datasets_custom(
    modalities: tuple[str, ...],
    dataset_csv: Path,
    image_root: Path,
) -> tuple[CompleteCaseDataset, CompleteCaseDataset, CompleteCaseDataset]:
    p_tr = get_train_transform(config.IMAGE_SIZE, "photograph") if "photograph" in modalities else None
    p_ev = get_eval_transform(config.IMAGE_SIZE) if "photograph" in modalities else None
    r_tr = get_train_transform(config.IMAGE_SIZE, "radiograph") if "radiograph" in modalities else None
    r_ev = get_eval_transform(config.IMAGE_SIZE) if "radiograph" in modalities else None

    train_ds = CompleteCaseDataset(
        csv_path=dataset_csv, split="train", image_root=image_root,
        modalities=modalities, tokenizer_name=config.TEXT_MODEL_NAME,
        max_length=config.TEXT_MAX_LENGTH, photograph_transform=p_tr, radiograph_transform=r_tr,
    )
    val_ds = CompleteCaseDataset(
        csv_path=dataset_csv, split="validation", image_root=image_root,
        modalities=modalities, tokenizer_name=config.TEXT_MODEL_NAME,
        max_length=config.TEXT_MAX_LENGTH, photograph_transform=p_ev, radiograph_transform=r_ev,
    )
    test_ds = CompleteCaseDataset(
        csv_path=dataset_csv, split="test", image_root=image_root,
        modalities=modalities, tokenizer_name=config.TEXT_MODEL_NAME,
        max_length=config.TEXT_MAX_LENGTH, photograph_transform=p_ev, radiograph_transform=r_ev,
    )
    return train_ds, val_ds, test_ds


def build_loader(dataset, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=config.PIN_MEMORY,
        collate_fn=complete_case_collate,
    )


def train_one_epoch_logged(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: AdamW,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    log_gradients: bool = False,
) -> tuple[float, dict, dict]:
    model.train()
    freeze_batchnorm_statistics(model)
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    sample_count = 0
    all_logits, all_labels = [], []

    grad_accum: dict[str, list[float]] = {}
    nonfinite_steps = 0
    num_batches = len(loader)

    pbar = tqdm(loader, total=num_batches, desc=f"Epoch {epoch:02d} [Train]", leave=False, dynamic_ncols=True)
    for batch_idx, raw_batch in enumerate(pbar):
        batch = move_batch_to_device(raw_batch, device)
        labels = batch["labels"]

        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled(device)):
            logits = model_forward(model, batch)
            loss = criterion(logits, labels)
            scaled_loss = loss / config.GRADIENT_ACCUMULATION_STEPS

        scaler.scale(scaled_loss).backward()

        should_step = (
            ((batch_idx + 1) % config.GRADIENT_ACCUMULATION_STEPS == 0)
            or ((batch_idx + 1) == num_batches)
        )
        if should_step:
            scaler.unscale_(optimizer)

            if log_gradients:
                gstats = compute_branch_grad_norms(model)
                if gstats is None:
                    nonfinite_steps += 1
                else:
                    for k, v in gstats.items():
                        grad_accum.setdefault(k, []).append(v)

            torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRADIENT_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        bs = labels.shape[0]
        total_loss += loss.detach().item() * bs
        sample_count += bs
        all_logits.append(logits.detach().float().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())
        pbar.set_postfix(loss=total_loss / max(sample_count, 1))

    metrics = compute_metrics(
        np.concatenate(all_logits, axis=0),
        np.concatenate(all_labels, axis=0),
        threshold=config.DEFAULT_THRESHOLD,
        label_names=config.LABEL_NAMES,
    )

    grad_summary = {}
    if log_gradients:
        grad_summary = {k: float(np.mean(v)) for k, v in grad_accum.items() if len(v) > 0}
        grad_summary["valid_steps"] = int(len(next(iter(grad_accum.values()), [])))
        grad_summary["nonfinite_steps"] = int(nonfinite_steps)
        if hasattr(model, "photo_scale"):
            grad_summary["photo_scale_sigmoid_mean"] = float(torch.sigmoid(model.photo_scale).mean().item())
        if hasattr(model, "radio_scale"):
            grad_summary["radio_scale_sigmoid_mean"] = float(torch.sigmoid(model.radio_scale).mean().item())

    return total_loss / max(sample_count, 1), metrics, grad_summary


def execute_training_run(
    run_name: str,
    model_builder: Callable[[], nn.Module],
    modalities: tuple[str, ...],
    seed: int,
    out_dir: Path,
    dataset_csv: Path,
    image_root: Path,
    device: torch.device,
    num_workers: int,
    log_gradients: bool,
    keep_checkpoints: bool,
    extra_meta: dict,
) -> dict:
    final_results_path = out_dir / "final_results.json"
    if final_results_path.exists():
        print(f"[SKIP] Already completed: {final_results_path}")
        return json.loads(final_results_path.read_text(encoding="utf-8"))

    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest_path = ckpt_dir / "latest.pt"
    best_path = ckpt_dir / "best.pt"

    # CRITICAL FIX (R1-1): Set RNG seed BEFORE dataset, DataLoader, AND model construction
    # to guarantee deterministic initialization of projection heads, CBAM, and classifier weights.
    set_seed(seed)
    print("\n" + "=" * 78)
    print(f"RUN (v2): {run_name} | Modalities={modalities} | Seed={seed} | Workers={num_workers} | LogGrads={log_gradients}")
    print("=" * 78)

    train_ds, val_ds, test_ds = build_datasets_custom(modalities, dataset_csv, image_root)
    train_loader = build_loader(train_ds, shuffle=True, num_workers=num_workers)
    val_loader = build_loader(val_ds, shuffle=False, num_workers=num_workers)
    test_loader = build_loader(test_ds, shuffle=False, num_workers=num_workers)

    criterion = build_criterion(train_ds, device)
    model = model_builder().to(device)
    params = parameter_counts(model)
    print(f"Parameters -> Total: {params['total']:,} | Trainable: {params['trainable']:,} | Frozen: {params['frozen']:,}")

    optimizer = build_v4_optimizer(model)
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(config.NUM_EPOCHS - config.WARMUP_EPOCHS, 1),
        eta_min=1e-7,
    )
    scaler = create_grad_scaler(device)

    history = []
    grad_history = []
    best_val_f1 = -math.inf
    best_epoch = None
    patience_counter = 0
    start_epoch = 1

    if latest_path.exists():
        print(f"[RESUME] Restoring checkpoint: {latest_path}")
        ckpt = torch.load(latest_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") is not None:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        if ckpt.get("rng_state") is not None:
            restore_rng_state(ckpt["rng_state"])
        history = ckpt.get("history", [])
        grad_history = ckpt.get("grad_history", [])
        best_val_f1 = float(ckpt.get("best_val_macro_f1", -math.inf))
        best_epoch = ckpt.get("best_epoch")
        patience_counter = int(ckpt.get("patience_counter", 0))
        start_epoch = int(ckpt["epoch"]) + 1
        print(f"[RESUME] Continuing from epoch {start_epoch} (best_val_f1={best_val_f1:.4f} @ ep {best_epoch})")

    start_time = time.time()

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        if epoch <= config.WARMUP_EPOCHS:
            set_warmup_learning_rate(optimizer, epoch - 1)

        train_loss, train_metrics, grad_summary = train_one_epoch_logged(
            model, train_loader, criterion, optimizer, scaler, device, epoch, log_gradients=log_gradients
        )

        val_logits, val_labels = predict(
            model, val_loader, device, use_tta=False, description=f"Epoch {epoch:02d} [Val]"
        )
        val_loss = criterion(
            torch.as_tensor(val_logits, dtype=torch.float32, device=device),
            torch.as_tensor(val_labels, dtype=torch.float32, device=device),
        ).item()
        val_metrics = compute_metrics(
            val_logits, val_labels, threshold=config.DEFAULT_THRESHOLD, label_names=config.LABEL_NAMES
        )

        if epoch > config.WARMUP_EPOCHS:
            scheduler.step()

        cur_val_f1 = float(val_metrics["macro_f1"])
        improved = cur_val_f1 > best_val_f1

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "validation_loss": float(val_loss),
                "train_macro_f1": float(train_metrics["macro_f1"]),
                "validation_macro_f1": cur_val_f1,
                "validation_micro_f1": float(val_metrics["micro_f1"]),
                "validation_auroc": float(val_metrics["auroc"]),
                "validation_exact_match": float(val_metrics["accuracy"]),
                "learning_rates": current_learning_rates(optimizer),
            }
        )

        if log_gradients:
            grad_history.append({"epoch": epoch, **grad_summary})
            (out_dir / "gradient_history.json").write_text(json.dumps(grad_history, indent=2), encoding="utf-8")

        if improved:
            best_val_f1 = cur_val_f1
            best_epoch = epoch
            patience_counter = 0
            atomic_torch_save(
                {"epoch": epoch, "val_macro_f1": best_val_f1, "model_state_dict": model.state_dict()},
                best_path,
            )
        else:
            patience_counter += 1

        atomic_torch_save(
            {
                "epoch": epoch,
                "best_val_macro_f1": best_val_f1,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
                "history": history,
                "grad_history": grad_history,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "rng_state": get_rng_state(),
            },
            latest_path,
        )

        (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        grad_msg = ""
        if log_gradients and "photo_total" in grad_summary:
            grad_msg = (
                f" | gP={grad_summary['photo_total']:.3f}"
                f" gR={grad_summary['radio_total']:.3f}"
                f" gT={grad_summary['text_encoder']:.3f}"
            )
        print(
            f"Epoch {epoch:02d} | TrLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | "
            f"Val F1 {cur_val_f1:.4f} | Val AUROC {val_metrics['auroc']:.4f} | "
            f"Pat {patience_counter}/{config.EARLY_STOPPING_PATIENCE}{grad_msg}"
        )

        if patience_counter >= config.EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered.")
            break

    # Final evaluation on best checkpoint (uniform No-TTA)
    best_ckpt = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    val_logits, val_labels = predict(model, val_loader, device, use_tta=False, description="[Best Val]")
    test_logits, test_labels = predict(model, test_loader, device, use_tta=False, description="[Best Test]")

    opt_th = optimize_thresholds(
        val_logits, val_labels,
        minimum=config.THRESHOLD_MIN, maximum=config.THRESHOLD_MAX, step=config.THRESHOLD_STEP,
    )

    val_def = compute_metrics(val_logits, val_labels, threshold=0.5, label_names=config.LABEL_NAMES)
    test_def = compute_metrics(test_logits, test_labels, threshold=0.5, label_names=config.LABEL_NAMES)
    test_opt = compute_metrics(test_logits, test_labels, threshold=opt_th, label_names=config.LABEL_NAMES)
    test_macro_prauc, test_per_lbl_prauc = compute_macro_prauc(test_logits, test_labels)

    np.save(out_dir / "val_logits.npy", val_logits.astype(np.float32))
    np.save(out_dir / "val_labels.npy", val_labels.astype(np.int8))
    np.save(out_dir / "test_logits.npy", test_logits.astype(np.float32))
    np.save(out_dir / "test_labels.npy", test_labels.astype(np.int8))

    results = {
        "script_version": "revision_phase3_kaggle_v2.py",
        "seed_before_model_init": True,
        "num_workers": int(num_workers),
        "run_name": run_name,
        "modalities": list(modalities),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_validation_macro_f1": float(best_val_f1),
        "parameter_counts": params,
        "fusion_input_dim": int(model.classifier.in_features),
        "validation_default": val_def,
        "optimized_thresholds": np.asarray(opt_th).tolist(),
        "test_default": test_def,
        "test_optimized": test_opt,
        "test_macro_prauc": test_macro_prauc,
        "test_per_label_prauc": test_per_lbl_prauc,
        "elapsed_seconds": float(time.time() - start_time),
        "extra_meta": extra_meta,
    }
    final_results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not keep_checkpoints and ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
        print(f"[CLEANUP] Removed bulky checkpoints in {ckpt_dir} to save disk space.")

    print(
        f"[DONE] {run_name} | Best Ep={best_epoch} | "
        f"Test Macro-F1={test_def['macro_f1']:.4f} | Micro-F1={test_def['micro_f1']:.4f} | "
        f"AUROC={test_def['auroc']:.4f} | PR-AUC={test_macro_prauc:.4f} | "
        f"Exact-Match={test_def['accuracy']:.4f}"
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


# =============================================================================
# Task Runners: Part B (Ablation), Part C (Multi-Seed), Summarize
# =============================================================================

def run_part_b_ablation(args, device: torch.device) -> None:
    out_root = Path(args.output_root)
    ablation_root = out_root / "part_b_ablation"
    ablation_root.mkdir(parents=True, exist_ok=True)

    for variant in args.variants:
        run_dir = ablation_root / f"{variant}_seed{args.seed}"
        execute_training_run(
            run_name=f"ablation_{variant}",
            model_builder=lambda v=variant: AblationMultimodalV4(fusion_mode=v),
            modalities=("photograph", "radiograph", "text"),
            seed=args.seed,
            out_dir=run_dir,
            dataset_csv=Path(args.dataset_csv),
            image_root=Path(args.image_root),
            device=device,
            num_workers=args.num_workers,
            log_gradients=True,
            keep_checkpoints=args.keep_checkpoints,
            extra_meta={"task": "part_b_ablation", "fusion_mode": variant},
        )
        summarize_all(out_root)
        sync_to_kaggle_dataset(
            output_root=out_root,
            dataset_slug=args.kaggle_dataset_slug,
            message=f"v2 Part B ablation completed: {variant} (seed {args.seed})",
        )


def run_part_c_multiseed(args, device: torch.device) -> None:
    out_root = Path(args.output_root)
    ms_root = out_root / "part_c_multiseed"
    ms_root.mkdir(parents=True, exist_ok=True)

    for scenario in args.scenarios:
        modalities = config.SCENARIOS[scenario]
        for seed in args.seeds:
            run_dir = ms_root / f"{scenario}_seed{seed}"
            execute_training_run(
                run_name=f"multiseed_{scenario}_s{seed}",
                model_builder=lambda m=modalities: FinalLinearV4(
                    modalities=m,
                    text_model_name=config.TEXT_MODEL_NAME,
                    num_labels=config.NUM_LABELS,
                    pretrained_image=config.PRETRAINED_IMAGE_ENCODER,
                    freeze_image_encoder=config.FREEZE_IMAGE_ENCODER,
                    freeze_text_layers=config.FREEZE_TEXT_LAYERS,
                    text_internal_dropout=config.TEXT_INTERNAL_DROPOUT,
                    dropout=config.DROPOUT,
                    modality_dropout=config.MODALITY_DROPOUT,
                ),
                modalities=modalities,
                seed=seed,
                out_dir=run_dir,
                dataset_csv=Path(args.dataset_csv),
                image_root=Path(args.image_root),
                device=device,
                num_workers=args.num_workers,
                log_gradients=False,
                keep_checkpoints=args.keep_checkpoints,
                extra_meta={"task": "part_c_multiseed", "scenario": scenario},
            )
            summarize_all(out_root)
            sync_to_kaggle_dataset(
                output_root=out_root,
                dataset_slug=args.kaggle_dataset_slug,
                message=f"v2 Part C multiseed completed: {scenario} seed={seed}",
            )


def summarize_all(out_root: Path) -> None:
    # 1. Summarize Part B
    ab_root = out_root / "part_b_ablation"
    if ab_root.exists():
        ab_rows = []
        grad_rows = []
        for res_file in sorted(ab_root.glob("*/final_results.json")):
            r = json.loads(res_file.read_text(encoding="utf-8"))
            td = r["test_default"]
            to = r["test_optimized"]
            variant = r.get("extra_meta", {}).get("fusion_mode", res_file.parent.name)
            row = {
                "variant": variant,
                "fusion_dim": r["fusion_input_dim"],
                "total_params": r["parameter_counts"]["total"],
                "trainable_params": r["parameter_counts"]["trainable"],
                "seed": r["seed"],
                "num_workers": r.get("num_workers"),
                "best_epoch": r["best_epoch"],
                "val_macro_f1": r["best_validation_macro_f1"],
                "test_macro_f1_05": td["macro_f1"],
                "test_micro_f1_05": td["micro_f1"],
                "test_auroc": td["auroc"],
                "test_macro_prauc": r["test_macro_prauc"],
                "test_exact_match_05": td["accuracy"],
                "test_macro_f1_opt": to["macro_f1"],
            }
            for lbl in config.LABEL_NAMES:
                row[f"f1_{lbl.replace('label_', '')}"] = td["per_label"][lbl]["f1"]
            ab_rows.append(row)

            gfile = res_file.parent / "gradient_history.json"
            if gfile.exists():
                gh = json.loads(gfile.read_text(encoding="utf-8"))
                for g in gh:
                    grad_rows.append({"variant": variant, **g})

        if ab_rows:
            pd.DataFrame(ab_rows).to_csv(out_root / "part_b_ablation_summary.csv", index=False)
        if grad_rows:
            pd.DataFrame(grad_rows).to_csv(out_root / "part_b_gradient_norms_by_epoch.csv", index=False)

    # 2. Summarize Part C
    ms_root = out_root / "part_c_multiseed"
    if ms_root.exists():
        ms_rows = []
        for res_file in sorted(ms_root.glob("*/final_results.json")):
            r = json.loads(res_file.read_text(encoding="utf-8"))
            td = r["test_default"]
            scen = r.get("extra_meta", {}).get("scenario", res_file.parent.name)
            ms_rows.append(
                {
                    "scenario": scen,
                    "seed": r["seed"],
                    "num_workers": r.get("num_workers"),
                    "best_epoch": r["best_epoch"],
                    "val_macro_f1": r["best_validation_macro_f1"],
                    "test_macro_f1_05": td["macro_f1"],
                    "test_micro_f1_05": td["micro_f1"],
                    "test_auroc": td["auroc"],
                    "test_macro_prauc": r["test_macro_prauc"],
                    "test_exact_match_05": td["accuracy"],
                    "test_macro_f1_opt": r["test_optimized"]["macro_f1"],
                }
            )
        if ms_rows:
            ms_df = pd.DataFrame(ms_rows)
            ms_df.to_csv(out_root / "part_c_multiseed_runs.csv", index=False)


# =============================================================================
# CLI
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Phase 3 (v2) Revision Experiments (Kaggle / Local)")
    parser.add_argument("--task", required=True, choices=["ablation", "multiseed", "all", "summarize"])
    parser.add_argument("--variants", nargs="+", default=list(ABLATION_VARIANTS), choices=list(ABLATION_VARIANTS))
    parser.add_argument("--scenarios", nargs="+", default=list(MULTISEED_SCENARIOS), choices=list(MULTISEED_SCENARIOS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[123, 2026])
    parser.add_argument("--seed", type=int, default=42, help="Seed for Part B ablation (default: 42)")
    parser.add_argument("--dataset-csv", type=str, default=str(config.DATASET_PATH))
    parser.add_argument("--image-root", type=str, default=str(config.IMAGE_ROOT))
    parser.add_argument("--output-root", type=str, default=str(PROJECT_ROOT / "results" / "revision" / "phase3_v2"))
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument(
        "--kaggle-dataset-slug",
        type=str,
        default=None,
        help="Optional Kaggle dataset slug (e.g., 'ahforootan/code-revision-phase3-v2-outputs') for auto-export after each run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_root = Path(args.output_root)
    env = capture_environment_audit(out_root)
    print(
        f"Environment -> Python {env['python_version']} | PyTorch {env['pytorch_version']} | "
        f"Transformers {env['transformers_version']} | GPU: {env['gpu_name']} ({env['gpu_vram_gb']} GB)"
    )

    device = get_device()
    if args.task == "ablation":
        run_part_b_ablation(args, device)
    elif args.task == "multiseed":
        run_part_c_multiseed(args, device)
    elif args.task == "all":
        run_part_b_ablation(args, device)
        run_part_c_multiseed(args, device)
        summarize_all(out_root)
        print(f"All Part B + Part C runs completed and summarized in {out_root}")
    elif args.task == "summarize":
        summarize_all(out_root)
        print(f"Summaries updated in {out_root}")


if __name__ == "__main__":
    main()
