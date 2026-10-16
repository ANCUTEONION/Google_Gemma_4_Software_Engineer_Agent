"""Configure the offline Kaggle runtime and install its wheelhouse dependencies."""
import argparse
import glob
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheelhouse", type=Path, required=True, help="Directory containing the pre-downloaded .whl files")
    parser.add_argument("--temp-dir", type=Path, default=Path(tempfile.gettempdir()) / "gemma4-wheelhouse")
    args = parser.parse_args()

    for key, value in {
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "TRANSFORMERS_NO_TF": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
        "VLLM_NO_USAGE_STATS": "1",
        "OTEL_SDK_DISABLED": "true",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }.items():
        os.environ[key] = value

    for pattern in (
        "/usr/local/lib/python*/dist-packages/*cutlass*.pth",
        "/usr/local/lib/python*/site-packages/*cutlass*.pth",
    ):
        for hook in glob.glob(pattern):
            try:
                Path(hook).unlink()
            except OSError:
                pass

    wheelhouse = args.wheelhouse.resolve()
    if not wheelhouse.is_dir():
        raise NotADirectoryError(wheelhouse)
    temp_dir = args.temp_dir.resolve()
    temp_dir.mkdir(parents=True, exist_ok=True)
    for wheel in wheelhouse.glob("*.whl"):
        if "cutlass" in wheel.name.lower():
            continue
        name = wheel.name.replace("cu128", "+cu128") if "cu128" in wheel.name and "+" not in wheel.name else wheel.name
        target = temp_dir / name
        if not target.exists():
            try:
                target.symlink_to(wheel.resolve())
            except OSError:
                shutil.copy2(wheel, target)

    wheels = sorted(str(path) for path in temp_dir.glob("*.whl"))
    if not wheels:
        raise FileNotFoundError(f"No wheels found in {wheelhouse}")
    print(f"Installing {len(wheels)} wheels from {wheelhouse}...")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--force-reinstall", *wheels],
        check=True,
    )
    importlib.invalidate_caches()
    print("Wheelhouse installation complete.")


if __name__ == "__main__":
    main()
