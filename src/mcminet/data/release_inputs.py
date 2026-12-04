"""Shared artifact and provenance handling for the command-line workflow."""
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlparse

import torch

from mcminet.data.cached_patient_dataset import CachedPatientDataset, CachedPatientRecord, MRI_FIELDS
from mcminet.data.qupath_annotation_adapter import paired_geojson
from mcminet.data.wsi_feature_cache import expected_provenance, preprocessing_identity, sha256_file
from mcminet.utils.state_fingerprint import state_fingerprint


def artifact_path(directory, patient_id):
    return Path(directory) / (sha256(patient_id.encode("utf-8")).hexdigest() + ".pt")


def fixed_encoder():
    from mcminet.models.wsi_patch_encoder import WSIPatchEncoder

    return WSIPatchEncoder(pretrained=True, trainable=False).eval()


def encoder_sha256():
    from torchvision.models import ResNet18_Weights
    from mcminet.config import default

    url = ResNet18_Weights[default("WSI.weights")].url
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(url).path).name
    return sha256_file(path)


def cache_identity(encoder, digest):
    return dict(encoder_state_sha256=state_fingerprint(encoder),
                checkpoint_sha256=digest, preprocessing_sha256=preprocessing_identity()["sha256"])


def patient_provenance(record, encoder, digest):
    return expected_provenance(record.patient_id, record.wsi_path,
                               paired_geojson(record.wsi_path), encoder, digest)


def prepared_dataset(records, *, mri_dir, feature_dir, encoder, digest):
    prepared = []
    for record in records:
        mri = torch.load(artifact_path(mri_dir, record.patient_id), map_location="cpu", weights_only=True)
        if mri["patient_id"] != record.patient_id:
            raise ValueError("MRI artifact patient identity mismatch")
        prepared.append(CachedPatientRecord(
            patient_id=record.patient_id, label=record.label,
            cache_path=artifact_path(feature_dir, record.patient_id),
            expected_provenance=patient_provenance(record, encoder, digest),
            **{key: mri[key] for key in MRI_FIELDS},
        ))
    return CachedPatientDataset(prepared)
