"""Apply the packaged WSI pipeline to NDPI slides and paired QuPath GeoJSON."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--memory-mib", type=int, default=1024)
    args = parser.parse_args()
    import openslide
    import torch
    from mcminet.data.final_wsi_preprocessor import preprocess_final_wsi
    from mcminet.data.qupath_annotation_adapter import load_annotations
    from mcminet.data.real_data_manifest import load_patient_manifest
    from mcminet.data.release_inputs import artifact_path
    from mcminet.data.wsi_feature_cache import expected_provenance
    from mcminet.training.training_history import atomic_write
    from mcminet.data.release_inputs import fixed_encoder, encoder_sha256

    records = load_patient_manifest(args.manifest)
    encoder = fixed_encoder()
    digest = encoder_sha256()
    args.output.mkdir(parents=True, exist_ok=True)
    for record in records:
        with openslide.OpenSlide(str(record.wsi_path)) as slide:
            annotations = load_annotations(record.patient_id, record.wsi_path, slide)
            result = preprocess_final_wsi(slide, annotations, args.memory_mib * 1024**2)
        provenance = expected_provenance(record.patient_id, record.wsi_path,
                                         annotations.geojson_path, encoder, digest)
        payload = dict(patches=result.patches, coordinates=result.coordinates, provenance=provenance)
        atomic_write(artifact_path(args.output, record.patient_id),
                     lambda temporary: torch.save(payload, temporary))


if __name__ == "__main__":
    main()
