"""Encode preprocessed WSI patches with the fixed ImageNet ResNet-18."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    import torch
    from mcminet.data.real_data_manifest import load_patient_manifest
    from mcminet.data.release_inputs import artifact_path, fixed_encoder, encoder_sha256, patient_provenance
    from mcminet.data.wsi_feature_cache import make_record, save_cache

    records = load_patient_manifest(args.manifest)
    encoder = fixed_encoder().to(args.device)
    digest = encoder_sha256()
    with torch.inference_mode():
        for record in records:
            expected = patient_provenance(record, encoder, digest)
            sample = torch.load(artifact_path(args.input, record.patient_id),
                                map_location="cpu", weights_only=True)
            if sample["provenance"] != expected:
                raise ValueError("Preprocessed WSI provenance differs from the requested inputs")
            parts = [
                encoder(patches.to(args.device)).cpu()
                for patches in sample["patches"].split(args.batch_size)
            ]
            cache = make_record(torch.cat(parts), sample["coordinates"], expected)
            save_cache(artifact_path(args.output, record.patient_id), cache, expected)


if __name__ == "__main__":
    main()
