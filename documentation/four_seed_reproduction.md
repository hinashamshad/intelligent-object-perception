# Four-seed training-resolution reproduction

Run from the project root with the verified Windows CPU environment. Python 3.11.18, PyTorch 2.15.0+cpu and Ultralytics 8.4.226 match the pilot. Dependencies are pinned in requirements.txt. The evaluator retains its existing 1,300 MiB memory guard. The trainer checks for 5 GiB of free disk space before each arm.

The study verifies and reuses the completed scale-aware seed-0 pair. Seeds 1, 2 and 3 were taken from the prior project seed registry. The controller creates one byte-verified run-local copy of official-train and primary development-validation selections. It uses the initial pretrained checkpoint and split hashes recorded in the prior trainer. Each new arm writes its own configuration, training log, checkpoint inventory, losses and timings. Existing results remain archived in their original locations.

```powershell
$env:PYTHONUNBUFFERED='1'
$env:PYTHONIOENCODING='utf-8'
.\.venv\Scripts\python.exe -m scripts.four_seed_scale
```

The controller runs serially, reuses verified completed arms and preserves failed attempts under timestamped names. Exact child commands and exit results are logged in `results/scale_aware_training/four_seed_v1/events.jsonl`. Phase commands for an unused seed directory are:

```powershell
.\.venv\Scripts\python.exe -m scripts.four_seed_scale --seed 1 --phase 320
.\.venv\Scripts\python.exe -m scripts.four_seed_scale --seed 1 --phase 480
.\.venv\Scripts\python.exe -m scripts.four_seed_scale --seed 1 --phase evaluate
.\.venv\Scripts\python.exe -m scripts.summarize_four_seed_scale
.\.venv\Scripts\python.exe -m pytest -q
```

Each standalone evaluation uses the identical 128-image hash manifest, 320 px inference, raw predictions before filtering, and the fixed 0.25 endpoint. The official test split stays closed. A full result is written to aggregate only when all four seed pairs are scored. Earlier invocations of the summarizer write timestamped partial reports. See the [prior session audit](recording_group_audit_reproducibility.md) for capture-group limitations.

On December 6, 2026, seed 1 at 320 px finished in 924.48 seconds including 638.21 seconds of trainer validation. The initial 480 px attempt stopped before training at the resource guard. The controller now waits up to one minute for Windows memory headroom between phases. The original 1,300 MiB RAM and 5 GiB trainer launch checks still apply. The retry started with the original settings. Its prior attempt directory and log are preserved under `seed_1`.
