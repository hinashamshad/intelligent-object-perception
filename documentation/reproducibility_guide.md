# Reproducibility guide

Use CPython 3.11 and the pinned packages in `requirements.txt`. Keep the approved Object-only ARMBench staging tree, manifests and model files local. Verify available memory before new inference. [Installation and usage](../README.md) · [Experiment index](master_experiment_summary.md)

A fresh Windows CPython 3.11.18 environment installed from the existing offline uv cache using `uv pip install --offline -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu`. Omit `--offline` on a connected machine without the cache. CPU suffices for the demo and small smoke checks. The historical ARMBench evaluator uses a 1,300 MiB available-memory guard. GPU access is optional for this handoff.

For inference, run `.\.venv\Scripts\python.exe -m scripts.demo`. If the default checkpoint is missing, restore the verified local epoch-12 checkpoint or use a compatible local detector via `--model`. If the port is occupied, pass `--port 8767` and open the address printed by the server. JPEG, PNG and WebP inputs must be still images up to 10 MiB and 20 megapixels. The frontend displays original and annotated images, scored boxes and timing, and offers a JPEG download. For the full training protocol and expected logs, see the [four-seed reproduction notes](four_seed_reproduction.md).

From PowerShell at the repository root, select a new output directory:

```powershell
$env:MPLCONFIGDIR = Join-Path $PWD 'results/scale_aware_training/plot_cache'
$run = 'results/confidence_calibration/exploratory_reproduction'
.\.venv\Scripts\python.exe -m scripts.exploratory_calibration $run --prepare-only
.\.venv\Scripts\python.exe -m scripts.exploratory_calibration $run
.\.venv\Scripts\python.exe -m scripts.summarize_exploratory_calibration $run
.\.venv\Scripts\python.exe -m pytest -q
```

On a memory-constrained host, run one worker at a time from the shell with `--worker s0_320`, then `s0_480`, continuing through seed 3. This saves a Python parent process. Leave the worker's 1,300 MiB memory check in place. Preserve failed logs and rerun only pending arms. The run directory contains exact image IDs, file digests, checkpoints, settings, raw predictions and fitted parameters.
