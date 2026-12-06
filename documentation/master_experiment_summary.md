# Master experiment summary

| Experiment identifier | Evidence | Reproduction |
|---|---|---|
| `armbench_pilot_yolo26n_cpu_v1` | Bounded Object-only CPU pilot | [Pilot plan and commands](armbench_experiment_plan.md) |
| `armbench_yolo26n_resolution_320_480_v1` | Fixed checkpoint, paired inference sizes | [Reproduction](../results/armbench_yolo26n_resolution_320_480_v1/reproduce.md) |
| `armbench_reproducibility_v1` | Four seeds, epoch-3 versus epoch-12 | [Study report](../results/armbench_reproducibility_v1/final_research_report.md) |
| `tiled_inference/comparison_v1` | Full frame versus tiles | [Methodology](tiled_inference_methodology.md) |
| `targeted_crop_inference/comparison_v1` | Full frame versus targeted crop | [Methodology](targeted_crop_inference_methodology.md) |
| `scale_aware_training/four_seed_v1` | Paired 320/480 px training, common 320 px scoring | [Reproduction and environment](four_seed_reproduction.md) |
| `confidence_calibration/archived_diagnostic_v2` | Archive-only matching and reliability replay | `.\.venv\Scripts\python.exe -m scripts.audit_saved_confidence results/confidence_calibration/archived_diagnostic_reproduction.json` |
| `confidence_calibration/exploratory_v1` | Approved image-level fit, threshold selection and locked evaluation, with session independence unknown | [Commands and outputs](reproducibility_guide.md) |

Archived runs retain resolved configuration, hashes and output locations in their own directories. The confidence replay records the code hash, checkpoint hashes, development manifest, size, matching and threshold. Use a new output path.
