# Controlled Benchmark of Multimodal Deep Learning for Multi-Label Classification of Dental Diagnoses

Official implementation, clinical text sanitization pipeline, patient-level cohort construction, and statistical audit scripts accompanying the manuscript submitted to *Scientific Reports*.

## 1. Repository Structure

```text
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
│   │   ├── clinical_text_sanitization.py          # 17 regex rules removing explicit diagnostic terms (no [MASK])
│   │   ├── label_reconstruction.py                # Diagnostic mapping from COde anomalies_en
│   │   ├── patient_level_split.py                 # Patient-disjoint train/validation/test split utility
│   │   └── six_label_patient_level_dataset.py     # Patient-disjoint split & 6-label cohort construction
│   └── audit/
│       ├── revision_phase2_evaluation.py          # Patient-level cluster bootstrap (B=2000), No-TTA vs TTA, PR-AUC
│       ├── revision_text_audit.py                 # Residual leakage audit & TF-IDF field-level sensitivity
│       ├── revision_distilbert_field_ablation.py  # DistilBERT field-level text ablation
│       ├── revision_phase3_kaggle_v2.py           # Authoritative Round 2 script (seed set before model init, --task all)
│       ├── revision_phase3_missing_modality.py    # Test-time & natural missing-modality evaluation
│       ├── revision_round2_audit_v1.py            # Tooth-loss residual mechanism, Table S2 overlap & radiograph check
│       ├── revision_round2_case_examples_v1.py    # Test-set success/failure case extraction (Table S11)
│       ├── revision_round2_comparison_plot_v1.py  # 7-model comparative figure with 95% CIs (Supplementary Fig. S2)
│       └── revision_phase3_kaggle.py              # Legacy v1 script (archived; set_seed called after model init)
├── results/
│   ├── audit/revision_text_audit/                 # Residual term audit & TF-IDF field ablation summaries
│   ├── revision/
│   │   ├── phase2_evaluation/                     # Primary V4 bootstrap CIs, pairwise tests & cohort flow tables
│   │   ├── phase3_missing_modality/               # Simulated & natural missing-modality summaries
│   │   ├── phase3_v2/                             # Authoritative Round 2 outputs (Part B 6-way & Part C 3-seed)
│   │   ├── text_field_ablation/                   # DistilBERT text-field ablation summary
│   │   ├── round2_audit_v1/                       # De-identified aggregate audit summary (no IDs/raw text)
│   │   ├── round2_case_examples_v1/               # De-identified Table S11 selected 6 cases
│   │   └── round2_comparison_plot_v1/             # Supplementary Fig. S2 (PNG/PDF) & source summary CSV
│   └── revision_phase3_outputs/                   # Legacy pre-fix v1 outputs (archived for transparency)
├── requirements.txt
├── .gitignore
└── README.md
2. Dataset Access & Setup
Obtain the COde Dataset: The clinical images and structured electronic dental records belong to the COde dataset (Lv et al., 2026). Place the extracted dataset under data/raw/COde-Dataset/ (or update IMAGE_ROOT in src/baseline/final_linear_v4/config.py).

Install Dependencies:

Bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
Construct the Patient-Disjoint 6-Label Cohort & Sanitize Clinical Text:

Bash
python3 -m src.data.six_label_patient_level_dataset
3. Reproducing Training & Revision Audits
Train any of the 7 modality configurations (text_only, image_only, xray_only, image_text, image_xray, text_xray, full_multimodal):
Set ACTIVE_SCENARIO in src/baseline/final_linear_v4/config.py and run:

Bash
python3 -m src.baseline.final_linear_v4.train
Patient-Level Bootstrap, Uniform No-TTA Evaluation, Per-Label Clinical Metrics & Cohort Flow:

Bash
python3 src/audit/revision_phase2_evaluation.py
Clinical Text Sanitization Audit & Field-Level Ablations:

Bash
python3 src/audit/revision_text_audit.py
python3 src/audit/revision_distilbert_field_ablation.py
Factorial Ablation (GPMB / Tri-Stream Synergy), Branch Gradient Norms & Multi-Seed Runs (Authoritative v2):
Uses seed_before_model_init=True and deterministic seeding prior to model and DataLoader construction. Run both Part B (6-variant ablation) and Part C (3-seed comparison: 42, 123, 2026):

Bash
python3 src/audit/revision_phase3_kaggle_v2.py --task all --seeds 42 123 2026 --num-workers 2
(Note: revision_phase3_kaggle.py and results/revision_phase3_outputs/ are retained strictly as a legacy pre-fix archive where set_seed was invoked after model initialization.)

Missing-Modality Sensitivity (Simulated Complete-Case & Natural Radiograph-Missing Cohorts):

Bash
python3 src/audit/revision_phase3_missing_modality.py
Round 2 Diagnostics, Table S11 Case Extraction & Supplementary Fig. S2:

Bash
python3 src/audit/revision_round2_audit_v1.py
python3 src/audit/revision_round2_case_examples_v1.py
python3 src/audit/revision_round2_comparison_plot_v1.py
4. Data Privacy & Ethics Note
No raw clinical records, patient identifiers, visit IDs, intraoral photographs, dental radiographs, raw cached logits (.npy/.npz), or trained model weights are included in this repository. Only source code, aggregated benchmark summary tables/figures, and de-identified representative case excerpts approved for Supplementary Table S11 are distributed.
