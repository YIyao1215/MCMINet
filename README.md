# MCMINet

This repository provides the implementation of MCMINet for neoadjuvant therapy
(NAT) response prediction in hormone receptor-positive (HR⁺) breast cancer using
pretreatment dynamic contrast-enhanced MRI (DCE-MRI) and H&E-stained whole-slide
images (WSIs). The MRI branch encodes primary tumor, peritumoral region, and
axillary lymph node ROIs, while the WSI branch uses ResNet-18 patch features and
a graph attention network (GAT) for spatial modeling. Both modalities are mapped
to a shared 256-D representation space and combined by a multimodal classifier
for binary prediction. The model integrates intra-modal and cross-modal metric
learning with proxy-based representation learning.

## Reproduction workflow

Request study data through the manuscript's Data Availability statement.
After approval, organize the available inputs using the
[example patient manifest](examples/patient_manifest.csv). The example
shows the CSV structure. Use the original study cohort assignments and
response labels to reproduce the reported evaluation.

| Stage | Where to start | Output or next input |
| --- | --- | --- |
| Environment setup | [Computational environment](COMPUTATIONAL_ENVIRONMENT.md) | Python environment and version report |
| MRI and WSI preparation | [Prepare the inputs](#prepare-the-inputs) | MRI ROI tensors and cached WSI features and coordinates |
| Training and validation | [Train and evaluate](#train-and-evaluate), using [configs/default.yaml](configs/default.yaml) | Validation-selected checkpoint and training history |
| Inference with the trained model | [Trained model release](MODEL_RELEASE.md) | Run evaluation with the study checkpoint, its configuration, and the prepared evaluation cohort |
| Evaluation | [Train and evaluate](#train-and-evaluate) | Per-patient raw logits in `predictions.csv` and cohort AUROC in `metrics.json` |

## Installation

From the repository root, create a clean Python 3.12 environment and install
the package. The CPU environment can use the matching PyTorch CPU wheels.
For a CUDA deployment, use matching PyTorch/torchvision wheels and driver.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[wsi,dev]'
python -m pip check
python -m pytest -q
```

The MRI and WSI encoders use torchvision ImageNet ResNet-18 initialization.
The first run may download those weights to the PyTorch cache. The ImageNet
weights are distinct from a trained MCMINet checkpoint.

## Prepare the inputs

Use one row per patient. See [the example manifest](examples/patient_manifest.csv)
for the headers. Relative paths resolve from the directory containing the CSV.
Provide a single selected DCE-MRI DICOM series per directory, both NIfTI masks,
an H&E NDPI slide, and a basename-matched QuPath GeoJSON beside that slide.
Supply binary response labels with the study's label definition. Use fresh local
output directories whenever source images, masks, or annotations change.

```bash
python scripts/preprocess_mri.py --manifest development.csv --output outputs/mri
python scripts/preprocess_wsi.py --manifest development.csv --output outputs/patches
python scripts/extract_wsi_features.py --manifest development.csv \
  --input outputs/patches --output outputs/features
```

Each stage names artifacts using the SHA-256 of the manifest patient ID.
Images, annotation-derived tensors, feature caches, predictions, and run
metadata belong in an approved local environment. Run metadata can contain
patient identifiers and labels.

## Train and evaluate

The development manifest must contain distinct patients in explicit
`TRAIN` and `INTERNAL_VALIDATION` cohorts. Validation AUROC requires both
classes. A held-out test manifest is supplied separately. The packaged YAML
describes the candidate protocol and can be inspected without data.

```bash
python scripts/train.py --config configs/default.yaml --validate-config
python scripts/train.py --config configs/default.yaml --manifest development.csv \
  --mri-dir outputs/mri --feature-dir outputs/features --output outputs/run
```

Use the directory identified by `best.bundle` in `outputs/run/best.json`.
Prepare the held-out manifest with the same three input commands, using fresh
output directories. Pass the selected candidate bundle's `state.pt` explicitly.

```bash
python scripts/evaluate.py --config configs/default.yaml \
  --checkpoint outputs/run/SELECTED_BUNDLE/state.pt --manifest held_out.csv \
  --mri-dir outputs/held_out_mri --feature-dir outputs/held_out_features \
  --output outputs/held_out_scores
```

Evaluation writes one raw logit per patient and cohort AUROC without fitting
a decision threshold. Add `--predictions-only` to export patient scores without
computing AUROC. This entry point expects the labeled manifest for either mode
and a checkpoint from the same candidate source and provenance policy.

## Computational environment

See [COMPUTATIONAL_ENVIRONMENT.md](COMPUTATIONAL_ENVIRONMENT.md) for the
versioned setup, study hardware, and randomness controls.

## Trained model release

See [MODEL_RELEASE.md](MODEL_RELEASE.md) for release assets, the checkpoint
export procedure, input requirements, and inference without retraining.

## Mapping outputs to manuscript results

With the matching study checkpoint, configuration, and evaluation cohort,
`scripts/evaluate.py` computes the MCMINet point estimate of AUROC reported
in Table 1. Compare `metrics.json` with the corresponding cohort entry in
the table. The patient IDs, labels, and raw logits in `predictions.csv`
are the inputs for constructing the MCMINet ROC curves in Figure 3. Run
evaluation separately for each cohort.

| Manuscript result | Additional inputs or scripts needed |
| --- | --- |
| Table 1 and Figure 3 baseline comparisons | Original baseline predictions or matching baseline code and checkpoints, plus the ROC plotting script. |
| Table 1 confidence intervals and statistical comparisons | Original R scripts and settings for confidence intervals, paired DeLong and bootstrap analyses, and the decision threshold for accuracy, sensitivity, and specificity. |
| Figure 4 and related interpretability analyses | Original Grad-CAM and spatial analysis scripts, visualization settings, and the relevant checkpoint for each model variant. |
| Pathology and IHC validation | Original analysis scripts and the corresponding annotation and validation inputs. |

## Citation

If you use this code, please cite the accompanying MCMINet manuscript.
