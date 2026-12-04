"""Prepare three native-size MRI ROIs per patient from an explicit manifest."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    from mcminet.data.mri_preprocessing import preprocess_mri
    from mcminet.data.real_data_manifest import load_patient_manifest
    from mcminet.data.release_inputs import artifact_path
    from mcminet.training.training_history import atomic_write

    records = load_patient_manifest(args.manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    for record in records:
        result = preprocess_mri(record)
        path = artifact_path(args.output, record.patient_id)
        atomic_write(path, lambda temporary: torch.save(dict(patient_id=result.patient_id, tumor_roi=result.tumor_roi, peritumoral_roi=result.peritumoral_roi, lymph_node_roi=result.lymph_node_roi), temporary))


if __name__ == "__main__":
    main()
