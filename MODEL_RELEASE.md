# MCMINet model release

## Prepare the release from the original study run

Identify the completed training run that produced the results reported in the
manuscript. Use the matching source revision and configuration. For a run
produced with this repository's checkpoint format, run:

```bash
python scripts/export_model.py --run-dir /path/to/original-study-run \
  --config configs/default.yaml --output outputs/model-release
```

The exporter follows the validation-selected checkpoint reference in
`last.json` and checks the checkpoint and metadata hashes before export.
Upload the following files as assets of the GitHub Release for the matching
source revision. Verify the download and example command before citing it.

| Release asset | Contents |
| --- | --- |
| `mcminet_weights.pt` | Inference checkpoint containing the trained model state and compatibility metadata |
| `model_config.yaml` | Configuration matching the exported model |
| `model_manifest.json` | Selected epoch (zero-based) and SHA-256 digests for the checkpoint and configuration |

The exporter omits the optimizer, resumption state and patient-level run
metadata. A legacy checkpoint from a different pipeline requires explicit
format and architecture verification before export.

## Load the pretrained model and run inference

Download the three files above from the release linked in the manuscript.
Compare the downloaded checkpoint and configuration SHA-256 values with
`model_manifest.json`.
Follow **Prepare the inputs** in [README.md](README.md) to prepare the three
DCE-MRI ROIs and the H&E WSI feature/coordinate cache. The WSI pipeline uses
the separately initialized torchvision ImageNet ResNet-18 patch encoder.
Use the labeled patient manifest format in
[examples/patient_manifest.csv](examples/patient_manifest.csv).

```bash
python scripts/evaluate.py --config /path/to/release/model_config.yaml \
  --checkpoint /path/to/release/mcminet_weights.pt --manifest evaluation.csv \
  --mri-dir outputs/evaluation_mri --feature-dir outputs/evaluation_features \
  --output outputs/model_predictions --predictions-only
```

The script loads the supplied weights and writes patient-level raw logits
to `predictions.csv`. For a labeled cohort with both classes, omit
`--predictions-only` to also compute AUROC. These commands require no MCMINet
training or fine-tuning.
