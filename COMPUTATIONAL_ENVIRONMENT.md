# Computational environment

## Study hardware and resource requirements

MCMINet training for the study used an NVIDIA A100 GPU with 80 GB of
on-device memory. This is the hardware used for training. GPU
memory usage depends on the input sizes, graph sizes, and batch size.
The inference entry point supports CPU and CUDA devices. CPU smoke testing
covered synthetic inputs. Set the device explicitly with `--device cpu` or
`--device cuda:0`. The WSI preprocessing command accepts a host-memory budget
via `--memory-mib` (default 1024 MiB for its internal processing safeguards;
this is not a total system RAM requirement).

## Versioned Python environment

The released Python workflow was smoke-tested on CPU using synthetic inputs
with Python 3.12.14 and PyTorch 2.7.0. The pinned direct dependencies include
torchvision 0.22.0, PyTorch Geometric 2.6.1, NumPy 1.26.4, SciPy 1.15.3,
pydicom 3.0.2, nibabel 5.4.2, and OpenSlide Python 1.4.2. See
`requirements.txt` for the full list and `pyproject.toml` for package
metadata and optional dependency groups.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
python -m pip check
python scripts/report_environment.py --config configs/default.yaml > environment.json
```

For GPU execution, install a matching CUDA-enabled PyTorch and torchvision
wheel pair appropriate to the host driver before installing the remaining
requirements. Use `report_environment.py` to record the active Python and
package versions, the CUDA version PyTorch was built against, the cuDNN
version, and visible GPU memory and model. Capture the host NVIDIA driver
with `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv`.

The environment report describes the active installation. The CPU-tested
versions above describe the released workflow. Statistical analyses reported
in the manuscript were performed using R 4.3.1.

## Randomness control

The released configuration (`configs/default.yaml`) lists seeds 601–605.
It assigns 601 to the primary run and 602–605 to the robustness runs.

`src/mcminet/training/reproducibility.py` seeds Python, NumPy and PyTorch
(including CUDA when available). The training entry point uses a separately
seeded CPU generator for the data loader and batch sampler. The released
configuration disables cuDNN benchmarking and does not enable strict
deterministic algorithms. Floating-point results may vary across devices or
software builds despite fixed seeds.
