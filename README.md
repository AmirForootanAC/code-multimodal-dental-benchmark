# Controlled Benchmark of Multimodal Deep Learning for Multi-Label Classification of Dental Diagnoses

Official implementation, clinical text sanitization pipeline, patient-level cohort construction, and statistical audit scripts accompanying the manuscript submitted to *Scientific Reports*.

## 1. Repository Structure

```
├── src/
│   ├── baseline/
│   │   ├── image_loader.py                        # Multi-view photograph & radiograph loader
│   │   └── final_linear_v4/                       # Authoritative V4 model & training pipeline
│   │       ├── config.py                          # Hyperparameters, splits, and modality scenarios
│   │       ├── model.py                           # ResNet-50+CBAM, DistilBERT, GPMB & Tri-Stream Synergy
│   │       ├── transforms.py                      # Modality-specific training & evaluation transforms
│   │       ├── dataset.py / collate.py            # Complete-case multimodal dataset & batching
│   │       ├── loss.py                            # Sqrt-damped class-weighted BCE + asymmetric smoothing
│   │       ├── metrics.py                         # Validation threshold grid search & evaluation metrics
│   │       └── train.py                           # Differential-LR AdamW training & single-checkpoint selection
│   ├── data/
│   │   ├── clinical_text_sanitization.py          # 16 regex rules removing explicit diagnostic terms (no [MASK])
│   │   ├── label_reconstruction.py                # Diagnostic mapping from COde anomalies_en
│   │   └── six_label_patient_level_dataset.py     # Patient-disjoint train/val/test split & 6-label construction
│   └── audit/
│       ├── revision_phase2_evaluation.py          # Patient-level cluster bootstrap (B=2000), No-TTA vs TTA, PR-AUC
│       ├── revision_text_audit.py                 # Residual leakage audit & TF-IDF field-level sensitivity
│       ├── revision_distilbert_field_ablation.py  # DistilBERT field-level text ablation
│       ├── revision_phase3_kaggle.py              # 6-way GPMB/Synergy factorial ablation, grad norms & multi-seed
│       └── revision_phase3_missing_modality.py    # Test-time & natural missing-modality evaluation
├── results/                                       # Aggregated summary CSV/JSON tables (de-identified, no patient data)
├── requirements.txt
├── .gitignore
└── README.md

```

## 2. Dataset Access & Setup

1. **Obtain the COde Dataset:** The clinical images and structured electronic dental records belong to the **COde** dataset (Lv et al., 2026). Place the extracted dataset under `data/raw/COde-Dataset/` (or update `IMAGE_ROOT` in `src/baseline/final_linear_v4/config.py`).

2. **Install Dependencies:**

   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   
   ```

3. **Construct the Patient-Disjoint 6-Label Cohort & Sanitize Clinical Text:**

   ```
   python3 -m src.data.six_label_patient_level_dataset
   
   ```

## 3. Reproducing Training & Revision Audits

* **Train any of the 7 modality configurations (`text_only`, `image_only`, `xray_only`, `image_text`, `image_xray`, `text_xray`, `full_multimodal`):**
  Set `ACTIVE_SCENARIO` in `src/baseline/final_linear_v4/config.py` and run:

  ```
  python3 -m src.baseline.final_linear_v4.train
  
  ```

* **Patient-Level Bootstrap, Uniform No-TTA Evaluation, Per-Label Clinical Metrics & Cohort Flow:**

  ```
  python3 src/audit/revision_phase2_evaluation.py
  
  ```

* **Clinical Text Sanitization Audit & Field-Level Ablations:**

  ```
  python3 src/audit/revision_text_audit.py
  python3 src/audit/revision_distilbert_field_ablation.py
  
  ```

* **Factorial Ablation (GPMB / Tri-Stream Synergy), Branch Gradient Norms & Multi-Seed Runs:**

  ```
  python3 src/audit/revision_phase3_kaggle.py --task all
  
  ```

* **Missing-Modality Sensitivity (Simulated Complete-Case & Natural Radiograph-Missing Cohorts):**

  ```
  python3 src/audit/revision_phase3_missing_modality.py
  
  ```

## 4. Data Privacy & Ethics Note

No raw clinical records, patient identifiers, intraoral photographs, dental radiographs, or trained model weights are included in this repository. Only source code and aggregated benchmark summary tables are distributed.