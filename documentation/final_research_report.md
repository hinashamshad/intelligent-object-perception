# Intelligent Object Perception for Robotic Applications

## Abstract

We investigated scale, confidence and compute in YOLO26n detection on the ARMBench warehouse benchmark. In four paired seeds, 480 px training increased mean raw small-target localization from 72.75 to 85.00 out of 440, while mean overall recall at ≥50% precision fell from 15.09% to 13.56%. Neither training size detected a small target at confidence 0.25 in any seed. In the approved exploratory follow-up, both calibration methods lowered Brier score on all eight checkpoints but yielded no small-object recovery at 50% precision. Recording-session independence remains unknown.

## Introduction and related work

**Keywords:** ARMBench, small-object detection, confidence calibration, YOLO26n, robotic perception.

Robotic bin picking requires finding individual objects among neighbors before downstream localization or grasp planning. Small instances can be lost through rescaling, filtering or incorrect localization. ARMBench provides instance annotations from warehouse scenes. Prior work uses overlapping crops to improve small-object coverage and studies how box geometry influences confidence. Those methods motivate a CPU-constrained comparison of what the detector localizes and what its score ranking makes usable. [Mitash et al., 2023](https://arxiv.org/abs/2303.16382) · [Akyon et al., 2022](https://arxiv.org/abs/2202.06934) · [Küppers et al., 2020](https://arxiv.org/abs/2004.13546) · [Kuzucu et al., 2024](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03148.pdf)

## Research questions and objectives

We measured the effects of training and inference resolution on detection and CPU time, and characterized localization and confidence as distinct bottlenecks. We also examined a clutter proxy. Session-held-out calibration, physical occlusion, and whether uncertainty can select a beneficial second observation remain research questions. [Research questions and evidence](research_gaps.md)

## Dataset and methodology

The approved Object-only train set contains 128 images with 1,058 annotations. Native trainer validation used 6,650 development images. Four matched training seeds used identical initialization and 12 CPU epochs per arm. Both resolutions were evaluated at 320 px on the same 128 development frames with 1,375 objects. Small targets have a box short side under 16 px at the common reference resolution. Box correctness uses one-to-one matching at IoU ≥0.50 for operating metrics. The experimental unit is the matched seed. The test split stayed closed. [Training and scoring commands](four_seed_reproduction.md)

## Quantitative results

| Metric | Train 320 px | Train 480 px |
|---|---:|---:|
| Overall recall at ≥50% precision | 15.09% | 13.56% |
| Box mAP@50–95 | 9.80% | 9.21% |
| Small targets with a raw overlap ≥0.50 IoU | 72.75/440 | 85.00/440 |
| Small true positives at 0.25 | 0 per seed | 0 per seed |
| Mean CPU training and validation | 937.14 s | 1,367.6 s |

The mean paired recall difference was −1.53 percentage points (sample SD 3.14). Raw localization improved in three seeds, with paired changes of +7, +27, −10 and +25 targets. The earlier full-development inference-resolution experiment found box mAP@50–95 fell from 8.10% at 320 px to 6.37% at 480 px, while total forward time rose from 125.99 s to 248.26 s. The inference study held the checkpoint fixed. [Per-seed tables](four_seed_validation_results.md) · [Inference study](../results/armbench_yolo26n_resolution_320_480_v1/experiment_summary.md)

![Four matched seeds across localization, detection, and training-cost endpoints](../results/scale_aware_training/four_seed_v1/aggregate/paired_comparison.png)

The lines connect runs sharing a seed. Each panel uses the same evaluation images at both training sizes.

## Qualitative analysis and robustness

The archived replay found true small-object matches below the operating threshold alongside hundreds to thousands of unmatched small predictions per run. At the export floor, the 480 px arm yielded fewer surviving small true positives in each pair. In images with at least 13 targets, overall recall at ≥50% precision improved for one seed and fell for three. Among 55 small targets whose nearest annotated box had IoU ≥0.30, raw coverage was mixed across seeds. Box overlap and target counts are proxies for scene difficulty. They do not measure physical visibility, orientation or lighting. [Confidence replay](confidence_calibration_results.md) · [Clutter protocol and examples](four_seed_validation_results.md)

![A seed-1 small target missed by both arms at confidence 0.25](../results/scale_aware_training/four_seed_v1/seed_1/evaluation/analysis/example_predictions/small_missed_both.jpg)

The panels show the same frame and threshold. The highlighted miss illustrates a remaining operational failure.

## Discussion and limitations

Brier score measures the squared difference between a reported probability and the binary match outcome. It can improve when scores become more accurate probabilities even if the retained boxes and their rank order stay identical. In this study, global calibration preserved the operating counts, and the one extra size-conditioned small detection occurred below the precision target. Variation across four seeds is descriptive, with all checkpoints sharing the same evaluation images.

A separate four-image COCO8-seg smoke run verified mask evaluation with compatible COCO classes, obtaining mask AP50–95 of 0.4192. The subset is drawn from COCO training images and may overlap with pretraining. ARMBench mask performance remains unmeasured. [Segmentation protocol and evidence](armbench_mask_evaluation_status.md)

In the approved exploratory image-level calibration follow-up, both global and size-conditioned logistic mappings lowered Brier score for all eight checkpoints on 128 separate evaluation images. Global calibration preserved every operating-point count. Size conditioning recovered one small target in one checkpoint at 46.84% overall precision, below the 50% target. This supports a descriptive improvement in probability reliability on the exported candidate population. It does not establish a gain in usable small-object recall at 50% precision or generalization across recording sessions. [Full calibration analysis](confidence_calibration_results.md)

The final archived replay adds correctness counts, Brier score, and binned reliability to the fixed comparison. These metrics describe each exported candidate population. Models retain different quantities of low-score boxes, so ECE and Brier score alone cannot establish a better detector or imply a calibration improvement. [Replay and protocol](confidence_calibration_results.md)

Higher-resolution training increased geometric candidate coverage without improving fixed-threshold small-object detection. Raw IoU describes a candidate's position. Detection also requires keeping and correctly ranking that candidate among false positives. Group independence remains unknown, so the fixed sample cannot establish generalization across acquisition sessions. Four seeds permit descriptive paired comparisons. The eight detector checkpoints provide box results. ARMBench mask accuracy and real robotic performance remain unmeasured. [Session provenance](session_grouped_split.md) · [Mask readiness](armbench_mask_evaluation_status.md)

## Conclusion and future research

A 3D extension should first pair RGB detections and masks with calibrated depth, then measure centroid or pose error and grasp prediction under a controlled view budget. A later manipulation study can test grasp execution and recovery on a robot with synchronized sensors and independently recorded outcomes.

The contribution is a reproducible empirical comparison separating geometric localization, confidence filtering, score reliability and CPU cost. The available results do not justify moving to 480 px training at the tested operating point. The next step is to acquire grouping metadata and repeat the calibration evaluation on session-disjoint data with sufficient small-object support. A separate mask experiment would test segmentation quality. Paired views or verified visibility labels are needed for acquisition and physical-occlusion questions.

## References

- Mitash, C., Wang, F., Lu, S., Terhuja, V., Garaas, T., Polido, F., and Nambi, M. (2023). *ARMBench: An Object-centric Benchmark Dataset for Robotic Manipulation*. [Paper](https://arxiv.org/abs/2303.16382)
- Akyon, F. C., Altinuc, S. O., and Temizel, A. (2022). *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*. [Paper](https://arxiv.org/abs/2202.06934)
- Küppers, F., Kronenberger, J., Shantia, A., and Haselhoff, A. (2020). *Multivariate Confidence Calibration for Object Detection*. [Paper](https://arxiv.org/abs/2004.13546)
- Kuzucu, S., Oksuz, K., Sadeghi, J., and Dokania, P. K. (2024). *On Calibration of Object Detectors: Pitfalls, Evaluation and Baselines*. [Paper](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/03148.pdf)
