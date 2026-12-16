"""CPU-only input checks and offline dependency setup for the Kaggle notebook."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys


WHEELS = {
    "transformers-5.13.1-py3-none-any.whl": "53f0ea8aa397e29244c2377ba981bcaf0c87adcf44fbdd447ef6306522afcacd",
    "tokenizers-0.22.2-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "369cc9fc8cc10cb24143873a0d95438bb8ee257bb80c71989e3ee290e8d72c67",
    "safetensors-0.8.0-cp310-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl": "f216afd4ba743e744c86cbd08e7185efa8749e4c905f14e4e977d65576466cb0",
}
NATIVE_SHA256 = "2a4771640ed867adf273945f75e7392707d62427c6c3468c8ad46db8a19fc3ca"
BASELINE_SHA256 = "491d62ca72399083c7b23a4021f03c02d501d6d8f4c1bd442ddda70354ede592"


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_wheels(input_root, expected=WHEELS):
    verified = []
    for name, digest in expected.items():
        matches = sorted(Path(input_root).rglob(name))
        if not matches:
            raise ValueError(f"Missing pinned wheel {name}; add the official competition wheelhouse")
        if any(file_hash(path) != digest for path in matches):
            raise ValueError(f"SHA256 mismatch for {name}; use the documented wheelhouse snapshot")
        verified.append(matches[0])
    return verified


def locate_training_inputs(input_root):
    root = Path(input_root)
    datasets = sorted(root.rglob("lora_native_resolved.jsonl"))
    if not datasets:
        raise ValueError("Add Input: dmitriigluzdov/gemma-4-serving-and-lora-verification-kit")
    if any(file_hash(path) != NATIVE_SHA256 for path in datasets):
        raise ValueError("Native dataset SHA256 differs from the audited snapshot")
    models = sorted(p.parent for p in root.rglob("config.json")
                    if "gemma-4-31b-it-qat-q4_0-unquantized" in str(p).lower()
                    and "assistant" not in str(p).lower())
    if len(models) != 1:
        raise ValueError("Attach exactly one official google/gemma-4 31B qat-q4_0-unquantized model version")
    model_dir = models[0]
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    text = config.get("text_config", config)
    expected = dict(num_hidden_layers=60, hidden_size=5376, intermediate_size=21504, vocab_size=262144)
    if any(text.get(k) != v for k, v in expected.items()) or config.get("quantization_config"):
        raise ValueError("Wrong model architecture or quantized serving weights instead of the BF16 training checkpoint")
    if not (model_dir / "tokenizer.json").is_file():
        raise ValueError("The attached training model has no tokenizer.json")
    return datasets[0], model_dir


def install_offline_wheels(wheels):
    if "transformers" in sys.modules or "tokenizers" in sys.modules or "safetensors" in sys.modules:
        raise RuntimeError("Restart the Kaggle kernel and Run All: pinned wheels must be installed before imports")
    for key, value in {"TRANSFORMERS_OFFLINE": "1", "HF_HUB_OFFLINE": "1",
                       "TRANSFORMERS_NO_TF": "1", "TRANSFORMERS_NO_FLAX": "1",
                       "USE_TF": "0", "USE_FLAX": "0",
                       "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}.items():
        os.environ[key] = value
    subprocess.run([sys.executable, "-m", "pip", "install", "--no-index", "--no-deps",
                    "--force-reinstall", *map(str, wheels)], check=True)
    importlib.invalidate_caches()
    return verify_transformers_dependencies()


def verify_transformers_dependencies():
    """Check installed runtime and torch-extra requirements without importing torch."""
    from packaging.requirements import Requirement

    verified = {}
    for raw in importlib.metadata.requires("transformers") or []:
        requirement = Requirement(raw)
        if requirement.marker is not None and not any(
                requirement.marker.evaluate({"extra": extra}) for extra in ("", "torch")):
            continue
        try:
            installed = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError(f"Missing Kaggle dependency {requirement.name}; Transformers requires "
                               f"{requirement} before loading the training model") from None
        if not requirement.specifier.contains(installed, prereleases=True):
            raise RuntimeError(f"Incompatible Kaggle dependency {requirement.name}=={installed}; "
                               f"Transformers requires {requirement} before loading the training model")
        verified[requirement.name] = installed
    return verified


def environment_receipt(model_dir, data_file, wheels):
    packages = verify_transformers_dependencies()
    for name in ("torch", "transformers", "tokenizers", "safetensors", "accelerate", "numpy", "huggingface-hub"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            raise RuntimeError(f"The Kaggle image is missing {name}; use the documented training environment")
    return {
        "python": sys.version, "packages": packages,
        "native_file": str(data_file), "native_sha256": file_hash(data_file),
        "model_path": str(model_dir),
        "model_config_sha256": file_hash(model_dir / "config.json"),
        "tokenizer_sha256": file_hash(model_dir / "tokenizer.json"),
        "model_files": [{"name": p.name, "bytes": p.stat().st_size}
                        for p in sorted(model_dir.glob("*.safetensors"))],
        "model_index_sha256": file_hash(model_dir / "model.safetensors.index.json")
                              if (model_dir / "model.safetensors.index.json").exists() else None,
        "wheels": [{"name": p.name, "sha256": file_hash(p)} for p in wheels],
        "training_model": "google/gemma-4-31B-it-qat-q4_0-unquantized",
        "serving_model": "gemma-4-31b-it-qat-w4a16-ct",
        "note": "Architecture-compatible QAT formats; numerically identical base weights are not claimed.",
    }
