"""Run the single-agent experiment in one shared namespace."""
import argparse
import os
import shutil
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
REPOSITORY_DIR = PROJECT_DIR.parent

def main() -> None:
    os.environ.update({
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
        "TRANSFORMERS_NO_TF": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS": "1",
        "VLLM_ENGINE_READY_TIMEOUT_S": "1200",
        "VLLM_NO_USAGE_STATS": "1",
        "OTEL_SDK_DISABLED": "true",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    from swegemma.models import load_tasks
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_DIR)
    parser.add_argument("--submission-dir", type=Path, default=PROJECT_DIR / "single_agent_submission")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=PROJECT_DIR / "runs_single_agent")
    args = parser.parse_args()
    def resolve(path: Path) -> Path:
        return path.resolve() if path.is_absolute() else (REPOSITORY_DIR / path).resolve()
    data_dir, submission_dir, model_dir, run_dir = map(resolve, (args.data_dir, args.submission_dir, args.model_dir, args.run_dir))
    run_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = data_dir / "tasks.jsonl"
    if not submission_dir.is_dir():
        raise FileNotFoundError(submission_dir)
    namespace = {
        "Path": Path, "shutil": shutil, "sys": sys,
        "DATA_DIR": data_dir, "WORKING_DIR": run_dir, "AGENT_DIR": submission_dir,
        "MODEL_DIR": model_dir, "TASKS_PATH": tasks_path,
        "GRAPH_DIR": str(data_dir / "graphs"), "EMBEDDINGS_DIR": str(data_dir / "embeddings"),
        "tasks": load_tasks(tasks_path),
    }
    def execute(name: str) -> None:
        path = SCRIPT_DIR / name
        exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    execute("start_server.py")
    execute("run_evaluation.py")
    execute("package_submission.py")

if __name__ == "__main__":
    main()
