"""Print a reproducibility snapshot from the active MCMINet environment."""
import json
import platform
from importlib import metadata
from pathlib import Path

PACKAGES = (
    "torch", "torchvision", "torch-geometric", "numpy", "scipy", "pydicom",
    "nibabel", "Pillow", "PyYAML", "shapely", "openslide-python", "openslide-bin",
)


def installed_version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from mcminet.config import load_config

    reproducibility = load_config(args.config)["reproducibility"]
    devices = []
    for index in range(torch.cuda.device_count()):
        properties = torch.cuda.get_device_properties(index)
        devices.append(dict(name=properties.name, total_memory_bytes=properties.total_memory,
                            compute_capability=[properties.major, properties.minor]))
    report = dict(
        operating_system=platform.platform(),
        architecture=platform.machine(),
        python=platform.python_version(),
        packages={package: installed_version(package) for package in PACKAGES},
        pytorch_cuda_build=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        cuda_devices=devices,
        configured_reproducibility=reproducibility,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
