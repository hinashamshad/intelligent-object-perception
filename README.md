# Intelligent Object Perception

## Run the local demonstration

Run `.\.venv\Scripts\python.exe -m scripts.demo` and open [the local demo](http://127.0.0.1:8765). Upload a JPEG, PNG or WebP and select **Run detection** to compare the original and predicted boxes, class and confidence. The interface reports inference-call wall time, including preprocessing and postprocessing. It runs on CPU and keeps uploads in memory. The default uses the verified seed-0 ARMBench detector. If its local weights are unavailable, supply `--model path/to/local-detector.pt`. The displayed 0.25 threshold and 320 px image size are fixed for this demonstration.

Use **Download annotated image** to save the result and **Process another image** to clear the preview and return focus to the upload control. Add `--sample path/to/local-image.jpg` to enable a one-click local example. Use only images you have permission to share when capturing portfolio material. [Browser evidence and release status](documentation/final_completion_report.md)

```mermaid
flowchart LR
    A[Local image upload] --> B[Validate and decode]
    B --> C[YOLO26n detection adapter]
    C --> D[Boxes, labels and confidence]
    D --> E[Annotated preview and timing]
    F[ARMBench Object-only manifests] --> G[Paired CPU training and evaluation]
    G --> H[Verified checkpoints and prediction exports]
    H --> C
    H --> I[Archived scoring and exploratory calibration]
```

The separate [COCO8-seg smoke evaluation](documentation/armbench_mask_evaluation_status.md) demonstrates mask scoring with compatible classes. The ARMBench detector demo displays boxes. See the [CV description](documentation/cv_project_description.md) and [local handoff audit](documentation/final_project_audit.md).

Research-oriented object detection and instance segmentation for cluttered robotic scenes.

## Current status

ARMBench segmentation data is credited to Amazon.com, Inc. under CC BY 4.0. Cite Mitash et al. (2023) when reporting results. Dataset terms apply separately from project code and checkpoint terms. No project-wide software licence has been selected. [Dataset and attribution terms](https://huggingface.co/datasets/amazon/armbench-segmentation) · [ARMBench paper](https://arxiv.org/abs/2303.16382)

The local CPU pilot includes detection, instance segmentation, one-epoch
fine-tuning, annotated video, and a controlled robustness comparison.
Results and their limitations are documented in the
[technical report](documentation/methodology.md).

### Results and completion status

- [Final audit](documentation/final_project_audit.md)
- [Master experiment summary](documentation/master_experiment_summary.md)
- [Final completion checklist](documentation/FINAL_COMPLETION_CHECKLIST.md)
- [Reproducibility guide](documentation/reproducibility_guide.md)
- [Supervisor discussion questions](documentation/supervisor_questions.md)
- [Calibration split decision](documentation/calibration_split_decision.md)

- [Academic research report](documentation/final_research_report.md)
- [Archived confidence diagnostic](documentation/confidence_calibration_results.md)
- [ARMBench instance-mask readiness](documentation/armbench_mask_evaluation_status.md)
- [Continuation plan](documentation/continuation_plan.md)
- [Project completion audit and next experiment](documentation/project_completion_audit.md)
- [Completed four-seed training-resolution study](documentation/four_seed_validation_results.md)
- [Recording-session provenance and split status](documentation/session_grouped_split.md)
- [Official split audit status](documentation/dataset_audit_report.md)
- [Smoke experiment readiness](documentation/training_readiness_report.md)

The [planned ARMBench baseline](documentation/methodology.md#planned-armbench-baseline)
documents split handling, model selection criteria, and the pre-training
checks. Warehouse results will be recorded after the verified data audit.

- [Matched model comparison](results/metrics/final_comparison/comparison.csv)
- [Robustness chart](results/metrics/final_comparison/robustness.png)
- [Confidence reliability chart](results/metrics/score_reliability/reliability.png)
- [Temperature-scaling pilot](results/metrics/calibration_smoke.json)
- [Warehouse image trial and experiment history](documentation/experiment_log.md)

The initial warehouse image trial used five unlabeled images. The
labeled ARMBench data subsequently supported a three-epoch CPU pilot
and a paired inference resolution experiment. Recording-session
independence remains unknown, and the official test split stays closed.

### Reproduce the ARMBench resolution experiment

The [resolution report](results/armbench_yolo26n_resolution_320_480_v1/experiment_summary.md)
compares the same YOLO26n checkpoint at 320 and 480 px. The
[reproduction instructions](results/armbench_yolo26n_resolution_320_480_v1/reproduce.md)
cover input hash checks, the 320 px reproduction gate, and the paired
analysis. They use the project virtual environment and a fresh output
directory.

The [training-duration experiment](results/armbench_yolo26n_duration_320_v1/experiment_summary.md)
compares four fixed checkpoints from one 12-epoch CPU run at 320 px.
Overall development-validation recall at a minimum of 50% precision
rose from 15.68% at epoch 3 to 19.55% at epoch 12. The report includes
reproduction commands, matched failures, and limitations.

The [multi-seed research report](results/armbench_reproducibility_v1/final_research_report.md)
documents four scored seed pairs evaluated on the same development split.
Mean recall at a minimum of 50% precision rose from 12.15% to 16.39%.

The [tiled-inference study](documentation/tiled_inference_results.md)
evaluated all four seeds at epochs 3 and 12 on a paired 128-image
development sample. Full-frame inference led on matched-precision recall
and CPU latency. See the [reproduction commands](documentation/tiled_inference_methodology.md).

The [targeted-crop experiment](documentation/targeted_crop_inference_results.md)
compares 320 px full-frame, 480 px full-frame, and one detector-triggered crop
on the same verified development sample.

The [proposal coverage study](documentation/results_analysis.md) adds
fixed-center and gradient crop controls. YOLO26n runs at 320 px on the
same 128 ARMBench development images and uses class-aware NMS to merge
crop and full-frame detections. Full-frame recall at ≥50% precision
was 15.09%. The fixed-center and gradient proposals covered more small
targets, with one recovery across the four gradient runs. Recording
groups remain unverified. See the [protocol](documentation/experimental_design.md)
and [supervisor proposal](documentation/supervisor_research_proposal.md).

```powershell
.\.venv\Scripts\python.exe -m scripts.proposal_coverage
.\.venv\Scripts\python.exe -m scripts.analyze_proposal_coverage
```

## Scope

- Object detection and instance segmentation
- Clutter, overlap, partial occlusion, lighting and orientation robustness
- Confidence and failure analysis
- Reusable perception modules for later 3D and robotic-grasping projects

See [documentation/project_overview.md](documentation/project_overview.md) for the architecture and [documentation/implementation_plan.md](documentation/implementation_plan.md) for the staged plan.

## Verified host environment

- Windows 10 Pro (10.0.19045)
- AMD Ryzen 5 4600U, 6 cores / 12 logical processors
- 8 GB RAM
- AMD Radeon integrated graphics (no NVIDIA CUDA device detected)
- Git 2.56 installed
- Python not yet available at the start of the project
- Free disk: about 39 GB on C: and 354 GB on D:

## Reproducibility rule

Only metrics produced by an actual logged execution belong in `results/metrics/`. Dataset availability, annotation format, and licensing are verified before use.

## Run the verified setup checks

### Run the installed project

From the repository root on this PC, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_project
```

This uses the locally installed checkpoints and COCO8-seg sample. It
collects detection, segmentation, robustness metrics and confidence
reliability in a new folder and prints its path. Add `--image <path>`
for a local photo or `--video <path>` to also produce an annotated video.

```powershell
$env:MPLCONFIGDIR="$PWD\.cache\matplotlib"
.\.venv\Scripts\python.exe scripts\check_environment.py
.\.venv\Scripts\python.exe -m pytest -q
```

## Run the Stage A demonstration

This downloads the official tiny pretrained checkpoint and sample image. It is a pipeline smoke test, not a trained project model or dataset evaluation.

```powershell
$env:MPLCONFIGDIR="$PWD\.cache\matplotlib"
$env:YOLO_CONFIG_DIR="$PWD\.cache\ultralytics"
.\.venv\Scripts\python.exe -m scripts.predict "https://ultralytics.com/images/bus.jpg" --model yolo26n.pt --device cpu
```

Outputs are written to `results/predictions/baseline/`.

## Reproduce the local evaluation

Extract the [COCO8-seg archive](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco8-seg.zip)
under `datasets/raw/`. The evaluator uses the local `yolo26n.pt` and
`yolo26n-seg.pt` checkpoints. Choose a new output directory on each run.

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate --output results/metrics/paired_eval_repeat
.\.venv\Scripts\python.exe -m scripts.evaluate --image-size 320 --checkpoint runs/coco8_smoke/weights/best.pt --checkpoint runs/coco8-seg_smoke/weights/best.pt --output results/metrics/matched_repeat
.\.venv\Scripts\python.exe -m scripts.video input.mp4 results/predictions/output.mp4 --model yolo26n-seg.pt
```

See the [technical report](documentation/methodology.md) for the protocol,
measured results and limits of the four-image pilot.

## Train on a labeled dataset

The approved ARMBench Object-only CPU pilot completed three YOLO26n
detection epochs at 320 px using 128 training images and 6,650 primary
validation images. The best checkpoint reached 19.05% box mAP@50 and
8.10% box mAP@50–95 on development validation. Recording-session
independence remains unknown. The official test split stayed closed.
See the [pilot report](results/armbench_pilot_yolo26n_cpu_v1/experiment_summary.md)
for staging checks, commands, results, prediction examples and limitations.

Prepare a local YOLO-format dataset YAML with an absolute `path`, class
`names`, and separate image directories for `train`, `val`, and `test`.
Keep the matching labels under `labels/` in the same split structure.
Use polygon labels for segmentation. The runner checks for duplicate
image paths and identical file contents across splits. Group related
captures by scene before splitting to prevent leakage across near-duplicates.

```powershell
.\.venv\Scripts\python.exe -m scripts.train_dataset configs/warehouse.yaml --task segment --output runs/warehouse_seg
```

Use `--task detect` for the detector. Defaults are one epoch on CPU for
verification. Choose epochs, image size, and batch size before the research
run. The best checkpoint is selected using validation, then evaluated
on the test split. Test metrics are saved in `held_out_metrics.json`.

## Run instance segmentation

To audit the local COCO8-seg polygons and run one CPU fine-tuning epoch,
use `.\.venv\Scripts\python.exe -m scripts.train --task segment`.
Add `--inspect-only` to audit without training.

A bounding box marks an object's rectangular extent. A binary instance mask
marks its predicted pixels and lets touching objects retain separate identities.
Run this with the local demo image or supply another image path. Choose a new
output directory for each run.

```powershell
.\.venv\Scripts\python.exe -m scripts.segment datasets/raw/demo/bus.jpg --output results/predictions/segmentation_run
```

Open `overlay.jpg` and a corresponding `mask_001.png`. Compare where the
mask ends with where the bounding box ends. `instances.json` maps each mask
to a class, confidence score, bounding box, and pixel area. If the input
image is missing, run the detection demo first or provide a local image.

