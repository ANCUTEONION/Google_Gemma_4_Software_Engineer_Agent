# Gemma 4 Developer Agent — experiment scripts

This directory contains the reusable Python workflow extracted from the executable cells in `notebook/getting-started-gemma-4-developer-agent.ipynb`. Notebook-only setup and Kaggle output-download helpers are intentionally excluded.

## Files

- `prepare_environment.py` — configures environment variables and installs pre-downloaded wheels from a supplied wheelhouse.
- `run_pipeline.py` — runs the workflow in one shared Python namespace, preserving the in-memory ADK model registry between server startup and evaluation.
- `inspect_graph.py` — loads a task's precomputed graph and embeddings and prints graph-based diagnostics.
- `start_server.py` — validates the agent submission and starts the local vLLM server with its adapters.
- `run_evaluation.py` — runs the sample evaluator, logs per-task results, and builds prediction/metrics tables.
- `package_submission.py` — packages the configured agent directory and validates the competition archive constraints.

The prompts and experiment configuration in `gemma-4-developer-agent/prompt_submission/` are already prepared from Notebook Cell 4. The scripts use that directory as the submission input and do not rewrite its prompts. Edit those prompt files directly when changing the experiment prompt; rerunning the workflow will retain them.

## Paths and runtime

Defaults are resolved from this checkout, not from the shell's current directory. The submission defaults to `prompt_submission/` inside this project directory; the model directory must be supplied with `--model-dir` (or placed at the path passed to that option). Competition data defaults to the `gemma-4-developer-agent/` project directory itself.

The wheelhouse installer reproduces the notebook setup using an explicit wheelhouse path; it does not assume a Kaggle mount. Run it in the target Linux/Kaggle runtime, for example `python .\gemma-4-developer-agent\scripts\prepare_environment.py --wheelhouse gemma-4-developer-agent\wheels`. It uses pip with `--no-deps --force-reinstall`, matching the notebook. The main pipeline sets the vLLM/LiteLLM environment variables before loading runtime modules. The evaluation script requires `swegemma`, `adk_submission`, vLLM, PyTorch, Google ADK, LiteLLM, pandas and PyYAML.

## Run

From the repository root, after provisioning the runtime and placing the model files at the indicated path:

```powershell
python .\gemma-4-developer-agent\scripts\run_pipeline.py --model-dir models/gemma-4-31b-it-qat-w4a16-ct
```

`--model-dir` is required. Optional flags: `--data-dir`, `--submission-dir`, `--run-dir`, `--skip-graph`, and `--skip-evaluation`. The pipeline runs graph inspection, starts vLLM, runs evaluation (unless skipped), and produces a validated submission ZIP in the run directory.

For a syntax-only check, run:

```powershell
python -m compileall gemma-4-developer-agent/scripts
```

The GPU model-server startup and full evaluation have not been run in this workspace; they require the competition runtime, prepared data and supported hardware.



