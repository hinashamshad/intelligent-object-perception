# Archived confidence diagnostic

Replayed one-to-one matching at box IoU ≥0.50 from all eight saved exports, each with 128 manifest-matched development images. Raw localization is a target-level overlap before score filtering. Postprocessed true positives require one-to-one matching. False positives are grouped by predicted box size and duplicate false positives are shown separately. Small means a short side under 16 px at the common 320 px reference.

| Seed | Train px | Raw small targets localized | Postprocessed small TP at export floor | Small FP excluding duplicates | Small duplicate FP |
|---|---:|---:|---:|---:|---:|
| 0 | 320 | 70 | 38 | 2,145 | 20 |
| 0 | 480 | 77 | 30 | 1,290 | 11 |
| 1 | 320 | 61 | 45 | 3,417 | 28 |
| 1 | 480 | 88 | 31 | 574 | 20 |
| 2 | 320 | 91 | 68 | 4,272 | 37 |
| 2 | 480 | 81 | 49 | 1,787 | 28 |
| 3 | 320 | 69 | 40 | 3,509 | 30 |
| 3 | 480 | 94 | 33 | 1,469 | 15 |

All raw localized small targets had best matching confidence below 0.25. Small true positives were zero at 0.25 in all eight runs. At the archived export floor, scores recover some correct boxes alongside many unmatched boxes. The 480 px arm yielded fewer postprocessed small true positives at that floor in all four pairs despite greater raw coverage in three. This motivates evaluating both candidate retention and probability reliability.

The archived set informed the research question and was excluded from the approved exploratory calibration split. The completed follow-up is reported below. [Split decision](calibration_split_decision.md)

Reproduce to a fresh output path with `.\.venv\Scripts\python.exe -m scripts.audit_saved_confidence results/confidence_calibration/archived_diagnostic_reproduction.json`. [Saved bins, counts and hashes](../results/confidence_calibration/archived_diagnostic_v1.json)

## Consolidated replay and raw-score reliability

| Seed | Train px | Export TP / FP / FN | At 0.25 TP / FP / FN | Export ECE | Export Brier |
|---|---:|---|---|---:|---:|
| 0 | 320 | 865 / 27,329 / 510 | 48 / 15 / 1,327 | 0.0226 | 0.0273 |
| 0 | 480 | 865 / 19,049 / 510 | 110 / 38 / 1,265 | 0.0324 | 0.0373 |
| 1 | 320 | 916 / 32,484 / 459 | 44 / 16 / 1,331 | 0.0178 | 0.0245 |
| 1 | 480 | 824 / 14,615 / 551 | 60 / 33 / 1,315 | 0.0443 | 0.0483 |
| 2 | 320 | 952 / 34,203 / 423 | 163 / 73 / 1,212 | 0.0166 | 0.0225 |
| 2 | 480 | 880 / 18,570 / 495 | 104 / 41 / 1,271 | 0.0354 | 0.0397 |
| 3 | 320 | 901 / 32,814 / 474 | 104 / 39 / 1,271 | 0.0178 | 0.0232 |
| 3 | 480 | 814 / 14,394 / 561 | 41 / 26 / 1,334 | 0.0463 | 0.0497 |

Each arm evaluated 128 images and 1,375 targets. The matcher visits predictions in descending score and assigns the unmatched target with highest IoU if its IoU is at least 0.50. Duplicates count as false positives. ECE uses ten equal-width score bins, weighted by candidate count. Brier score is the mean squared difference between confidence and the binary match outcome. Candidate populations differ between checkpoints and are dominated by low-score predictions, so these reliability values apply to the exported populations. Prediction totals, median TP and FP scores, and median forward latency are recorded in the machine-readable output.

![Reliability of archived detector scores by seed](../results/confidence_calibration/archived_reliability_v2.png)

[Replay output](../results/confidence_calibration/archived_diagnostic_v2.json) · [Approval decision](calibration_split_decision.md)

## Approved exploratory calibration

Each role contained 128 images. Fitting, threshold selection and locked evaluation contained 1,100, 1,149 and 1,234 Object targets, including 286, 332 and 369 small targets. All eight fixed checkpoints ran at 320 px. The scoring workers took 16.97–18.18 seconds each, 140.87 seconds total, excluding control, fitting and staging. The first attempts stopped at the existing 1,300 MiB RAM guard. Releasing reclaimable browser memory and running one worker at a time let the study finish with the original guard and scoring settings.

| Training size | Mean paired Brier change, global vs raw | Mean paired Brier change, size-conditioned vs raw |
|---|---:|---:|
| 320 px | −0.001617 | −0.001626 |
| 480 px | −0.004045 | −0.004139 |

Both methods reduced Brier score on all eight checkpoints. Global calibration left locked precision and recall unchanged for every checkpoint. The size-conditioned method recovered one of 369 small targets in seed 3 at 320 px, where overall precision was 46.84%. The other seven size-conditioned runs and all raw and global runs recovered zero small targets. Only two checkpoints reached 50% precision on the locked images under the selected thresholds. Neither recovered a small target, so the pilot provides no evidence of improved small recall at that precision.

The fits use separate images from threshold selection and evaluation. Recording-session independence remains unknown, and the flagged similarities remain unresolved. Reliability is measured within each exported candidate population. Global calibration preserves rank. Size-conditioned scoring can change one-to-one assignments. The small fitting stratum has few positive predictions per checkpoint, so the marginal Brier difference between the two maps does not establish an advantage for size conditioning.

![Locked exploratory reliability by checkpoint](../results/confidence_calibration/exploratory_v1/reliability.png)

[Full per-checkpoint table and paired standard deviations](../results/confidence_calibration/exploratory_v1/results.md) · [Exact protocol and commands](reproducibility_guide.md)
