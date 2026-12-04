"""Run patient-level inference and AUROC with an explicit candidate checkpoint."""
import argparse
import csv
import json
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True, help="Exported mcminet_weights.pt or candidate bundle state.pt")
    parser.add_argument("--manifest", required=True, help="Labeled manifest containing one cohort")
    parser.add_argument("--mri-dir", required=True)
    parser.add_argument("--feature-dir", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--predictions-only", action="store_true", help="Skip AUROC calculation")
    args = parser.parse_args()
    import torch
    from torch.utils.data import DataLoader
    from mcminet.config import build_model, load_config
    from mcminet.data.cached_patient_dataset import MRI_FIELDS
    from mcminet.data.real_data_manifest import load_patient_manifest
    from mcminet.data.release_inputs import cache_identity, encoder_sha256, prepared_dataset
    from mcminet.data.variable_mri_collate import variable_mri_collate
    from mcminet.models.variable_mri_batching import VariableMRICachedMCMINet
    from mcminet.training.checkpointing import training_identity
    from mcminet.training.scientific_metrics import patient_auroc
    from mcminet.training.training_history import atomic_write

    config = load_config(args.config)
    records = load_patient_manifest(args.manifest)
    if len({record.cohort for record in records}) != 1:
        parser.error("evaluation requires one explicit cohort per invocation")
    if not args.predictions_only and {record.label for record in records} != {0, 1}:
        parser.error("AUROC requires both classes. Use --predictions-only for scores.")
    canonical = build_model(config)
    model = VariableMRICachedMCMINet(canonical)
    encoder = canonical.wsi_branch.patch_encoder.requires_grad_(False).eval()
    digest = encoder_sha256()
    expected = training_identity(cache_identity(encoder, digest), model)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    saved = checkpoint["identity"]
    for key in expected.keys() - {"training_configuration"}:
        if saved.get(key) != expected[key]:
            raise ValueError(f"Checkpoint identity mismatch: {key}")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(args.device).eval()
    dataset = prepared_dataset(records, mri_dir=args.mri_dir, feature_dir=args.feature_dir,
                               encoder=encoder, digest=digest)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], collate_fn=variable_mri_collate)
    scores = []
    with torch.inference_mode():
        for batch in loader:
            logits = model(*(batch[key] for key in MRI_FIELDS),
                           batch["wsi_features_list"], batch["wsi_coordinates_list"])
            for record_id, label, logit in zip(batch["patient_ids"], batch["labels"].tolist(),
                                                logits.cpu().tolist(), strict=True):
                if not math.isfinite(logit):
                    raise ValueError("Model returned a nonfinite score")
                scores.append(dict(patient_id=record_id, label=label, raw_logit=logit))

    metrics = dict(patient_count=len(scores))
    if not args.predictions_only:
        metrics["auroc"] = patient_auroc(scores)

    def write_scores(path):
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["patient_id", "label", "raw_logit"])
            writer.writeheader()
            writer.writerows(scores)

    atomic_write(args.output / "predictions.csv", write_scores)
    def write_metrics(path):
        Path(path).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    atomic_write(args.output / "metrics.json", write_metrics)


if __name__ == "__main__":
    main()
