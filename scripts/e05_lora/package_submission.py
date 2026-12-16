"""Validate a trained edit LoRA and add it to the exact E05 0.17 archive.

No training or serving is performed here. A passed, hash-bound training receipt
must be present; an adapter with arbitrary nonzero tensors is not sufficient.
"""
from array import array
import hashlib
import json
from pathlib import Path
import struct
import sys
import zipfile


BASELINE_SHA256 = "491d62ca72399083c7b23a4021f03c02d501d6d8f4c1bd442ddda70354ede592"
SERVING_BASE = "google/gemma-4-31b-it-qat-w4a16-ct"
BASELINE_FILES = {"agent.yaml", "prompts/system.md", "configs/sampling.yaml", "eval_config.yaml"}
ADAPTER_NAME = "main_lora"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def expected_shapes():
    """Shapes from Google's 31B config: 32 heads, head_dim 256/global 512.

    Official config: google/gemma-4-31B-it-qat-q4_0-unquantized/config.json.
    Every sixth layer is global. The export uses the PEFT conditional-model
    prefix, matching the competition's Gemma4ForConditionalGeneration model.
    """
    shapes = {}
    for layer in range(30, 60):
        attention_size = 32 * (512 if layer % 6 == 5 else 256)
        for part, projection, incoming, outgoing in (
            ("self_attn", "q_proj", 5376, attention_size),
            ("self_attn", "o_proj", attention_size, 5376),
            ("mlp", "down_proj", 21504, 5376),
        ):
            prefix = f"base_model.model.model.language_model.layers.{layer}.{part}.{projection}"
            shapes[prefix + ".lora_A.weight"] = [16, incoming]
            shapes[prefix + ".lora_B.weight"] = [outgoing, 16]
    return shapes


def _validate_config(config):
    if config.get("base_model_name_or_path") != SERVING_BASE:
        raise ValueError("Adapter must name the E05 official serving base model")
    if config.get("r") != 16 or isinstance(config.get("r"), bool):
        raise ValueError("Expected LoRA rank 16")
    if config.get("lora_alpha") != 8 or isinstance(config.get("lora_alpha"), bool):
        raise ValueError("Expected alpha 8 and alpha/r scale 0.5")
    if config.get("peft_type") != "LORA" or config.get("task_type") != "CAUSAL_LM":
        raise ValueError("Expected a causal-LM LoRA config")
    if config.get("lora_dropout") != 0.0 or config.get("bias") != "none":
        raise ValueError("Expected dropout 0 and no trained bias")
    if any(config.get(key) for key in ("use_dora", "use_rslora", "fan_in_fan_out", "rank_pattern", "alpha_pattern", "modules_to_save")):
        raise ValueError("Unsupported LoRA variant, scale pattern, or extra trained modules")
    targets = config.get("target_modules")
    if not isinstance(targets, list) or len(targets) != 3 or set(targets) != {"q_proj", "o_proj", "down_proj"}:
        raise ValueError("Expected only q_proj, o_proj, and down_proj")
    if config.get("layers_to_transform") != list(range(30, 60)):
        raise ValueError("Expected only layers 30 through 59")


def _bf16_stats(raw):
    """Return (finite, nonzero); BF16's exponent occupies bits 7..14."""
    try:
        import numpy as np
    except ImportError:
        words = array("H")
        words.frombytes(raw)
        if sys.byteorder != "little":
            words.byteswap()
        return (all((word & 0x7F80) != 0x7F80 for word in words),
                any(word & 0x7FFF for word in words))
    words = np.frombuffer(raw, dtype="<u2")
    return bool(np.all((words & 0x7F80) != 0x7F80)), bool(np.any(words & 0x7FFF))


def inspect_adapter(adapter_dir):
    """Check all 180 PEFT tensors, including shape, offsets and BF16 values."""
    adapter_dir = Path(adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    _validate_config(config)
    weights = adapter_dir / "adapter_model.safetensors"
    shapes = expected_shapes()
    total_size = weights.stat().st_size
    nonzero_a, nonzero_b = set(), set()
    with weights.open("rb") as stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError("Truncated safetensors header")
        header_size = struct.unpack("<Q", prefix)[0]
        if not 2 <= header_size <= min(2**20, total_size - 8):
            raise ValueError("Invalid safetensors header size")
        header = json.loads(stream.read(header_size))
        if not isinstance(header, dict):
            raise ValueError("Invalid safetensors header")
        header.pop("__metadata__", None)
        if set(header) != set(shapes):
            raise ValueError("Expected exactly 90 LoRA modules / 180 named tensors")
        payload_size = total_size - 8 - header_size
        intervals = []
        for name, info in header.items():
            if info.get("dtype") != "BF16" or info.get("shape") != shapes[name]:
                raise ValueError(f"Wrong dtype or shape for {name}")
            offsets = info.get("data_offsets")
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(value) is not int for value in offsets)):
                raise ValueError(f"Invalid data offsets for {name}")
            start, end = offsets
            required = shapes[name][0] * shapes[name][1] * 2
            if start < 0 or end - start != required or end > payload_size:
                raise ValueError(f"Invalid tensor size or offsets for {name}")
            intervals.append((start, end, name))
        end_of_previous = 0
        for start, end, name in sorted(intervals):
            if start != end_of_previous:
                raise ValueError("Tensor data offsets must be contiguous and non-overlapping")
            stream.seek(8 + header_size + start)
            remaining, nonzero = end - start, False
            while remaining:
                block = stream.read(min(2**20, remaining))
                if not block:
                    raise ValueError("Truncated tensor data")
                finite, active = _bf16_stats(block)
                if not finite:
                    raise ValueError(f"NaN/Inf: nonfinite weights in {name}")
                nonzero |= active
                remaining -= len(block)
            if nonzero:
                destination = nonzero_a if name.endswith(".lora_A.weight") else nonzero_b
                destination.add(name.rsplit(".lora_", 1)[0])
            end_of_previous = end
        if end_of_previous != payload_size:
            raise ValueError("Unexpected bytes after tensor payload")
    if not nonzero_b:
        raise ValueError("All lora_B weights are zero; adapter was not trained")
    if not nonzero_a.intersection(nonzero_b):
        raise ValueError("No module has both nonzero A and B weights")
    return {
        "modules": 90, "tensors": 180,
        "parameters": sum(shape[0] * shape[1] for shape in shapes.values()),
        "rank": 16, "alpha": 8, "scale": 0.5, "finite": True,
        "nonzero_A_modules": len(nonzero_a), "nonzero_B_modules": len(nonzero_b),
        "weights_sha256": sha256_file(weights),
        "config_sha256": sha256_file(adapter_dir / "adapter_config.json"),
    }


def build_submission(baseline_zip, adapter_dir, out_zip, report_path=None,
                     *, expected_baseline_sha256=BASELINE_SHA256):
    """Build a new ZIP only after structural and recorded training checks pass."""
    baseline_zip, adapter_dir, out_zip = map(Path, (baseline_zip, adapter_dir, out_zip))
    sources = [baseline_zip, *adapter_dir.glob("*")]
    if out_zip.resolve() in {path.resolve() for path in sources}:
        raise ValueError("Refusing to overwrite a baseline or adapter input")
    if report_path is not None:
        report_path = Path(report_path)
        if report_path.resolve() in {path.resolve() for path in sources} | {out_zip.resolve()}:
            raise ValueError("Refusing to overwrite an input or submission with the report")
    baseline_hash = sha256_file(baseline_zip)
    if baseline_hash != expected_baseline_sha256:
        raise ValueError("The baseline SHA256 does not match the approved E05 ZIP")
    with zipfile.ZipFile(baseline_zip) as archive:
        names = archive.namelist()
        if len(names) != 4 or set(names) != BASELINE_FILES or archive.testzip() is not None:
            raise ValueError("Unexpected or corrupt baseline ZIP")
        original = {name: archive.read(name) for name in names}
    adapter = inspect_adapter(adapter_dir)
    receipt = json.loads((adapter_dir / "training_receipt.json").read_text(encoding="utf-8"))
    if (receipt.get("status") != "passed" or receipt.get("roundtrip_passed") is not True
            or type(receipt.get("updates")) is not int or receipt["updates"] < 2):
        raise ValueError("Training receipt must show two updates and a passed roundtrip")
    if receipt.get("weights_sha256") != adapter["weights_sha256"]:
        raise ValueError("Training receipt weights_sha256 does not match the adapter hash")
    licences = {}
    for name in ("LICENSE", "NOTICE.txt"):
        path = adapter_dir / name
        if not path.is_file() or not path.read_bytes().strip():
            raise ValueError(f"Missing adapter attribution file: {name}")
        licences[name] = path
    files = dict(original)
    if not files["agent.yaml"].endswith(b"\n"):
        raise ValueError("The approved baseline agent.yaml must end in a newline")
    files["agent.yaml"] += b"adapter: main_lora\n"
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    partial = out_zip.with_suffix(out_zip.suffix + ".partial")
    try:
        with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
            for name, content in files.items():
                archive.writestr(name, content)
            for name in ("adapter_config.json", "adapter_model.safetensors", "LICENSE", "NOTICE.txt"):
                # The competition rejects extensionless files, including LICENSE.
                archive_name = "LICENSE.txt" if name == "LICENSE" else name
                archive.write(adapter_dir / name, f"adapters/{ADAPTER_NAME}/{archive_name}")
        with zipfile.ZipFile(partial) as archive:
            if archive.testzip() is not None or len(archive.namelist()) != 8:
                raise ValueError("Built ZIP failed validation")
            unchanged = {}
            for name, content in original.items():
                actual = archive.read(name)
                if name == "agent.yaml":
                    if actual != content + b"adapter: main_lora\n":
                        raise ValueError("agent.yaml changed beyond the adapter line")
                elif actual != content:
                    raise ValueError(f"Baseline changed: {name}")
                else:
                    unchanged[name] = hashlib.sha256(actual).hexdigest()
        partial.replace(out_zip)
    finally:
        if partial.exists():
            partial.unlink()
    manifest = {
        "status": "passed", "baseline_sha256": baseline_hash,
        "submission_sha256": sha256_file(out_zip), "submission_bytes": out_zip.stat().st_size,
        "adapter": adapter, "training_updates": receipt["updates"],
        "roundtrip_passed": True, "unchanged_baseline_files": unchanged,
        "agent_yaml_change": "Only appended adapter: main_lora followed by newline",
        "attribution_sha256": {name: sha256_file(path) for name, path in licences.items()},
        "scoring_performed": False,
    }
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
