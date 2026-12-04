"""Export the selected study checkpoint as a weights-only inference release."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


def export_model(run_dir, config_path, output):
    import torch
    import yaml
    from mcminet.config import load_config, require_candidate, scientific_settings
    from mcminet.data.wsi_feature_cache import sha256_file
    from mcminet.training.scientific_checkpoint_bundle import _read

    # last.json is the driver's atomic record of the selected best checkpoint.
    pointer = json.loads((run_dir / "last.json").read_text(encoding="utf-8"))["best"]
    bundle, sidecar = _read(run_dir, pointer)
    if sidecar["run"]["data_kind"] != "real" or sidecar["run"]["execution_mode"] != "scientific":
        raise ValueError("A synthetic or dry-run checkpoint cannot be exported as the study model")
    checkpoint = torch.load(bundle / "state.pt", map_location="cpu", weights_only=True)
    epoch = sidecar["best_epoch"]
    if checkpoint["epoch"] != epoch or sidecar["epoch"] != epoch:
        raise ValueError("The checkpoint does not match the selected epoch")
    config = load_config(config_path)
    require_candidate(config)
    identity = checkpoint["identity"]
    if identity["candidate_configuration"] != scientific_settings(config):
        raise ValueError("The release configuration does not match the trained model")
    # Omit local paths, rosters, predictions, optimizer and RNG state.
    config["data"] = load_config()["data"]
    identity = {key: value for key, value in identity.items() if key != "training_configuration"}
    weights = checkpoint["model"]
    if not weights or any(not isinstance(item, torch.Tensor) or not torch.isfinite(item).all()
                          for item in weights.values()):
        raise ValueError("The checkpoint model state is empty or invalid")

    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        release = Path(staging) / "release"
        release.mkdir()
        torch.save({"model": weights, "identity": identity}, release / "mcminet_weights.pt")
        (release / "model_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        files = ("mcminet_weights.pt", "model_config.yaml")
        manifest = {"format": "MCMINet inference checkpoint", "selected_epoch_zero_based": epoch,
                    "sha256": {name: sha256_file(release / name) for name in files}}
        (release / "model_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        release.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Original completed training run directory")
    parser.add_argument("--config", type=Path, required=True, help="Configuration used by the run")
    parser.add_argument("--output", type=Path, required=True, help="New directory for release assets")
    args = parser.parse_args()
    export_model(args.run_dir, args.config, args.output)


if __name__ == "__main__":
    main()
