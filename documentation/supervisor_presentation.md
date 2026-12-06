# Supervisor presentation

## 1. Intelligent Object Perception

- ARMBench detection, confidence calibration and a separate segmentation smoke check.

**Figure:** Project architecture diagram in README.

**Speaker notes:** Introduce the warehouse perception task and CPU scope.

---

## 2. Why cluttered perception matters

- Bin picking requires locating individual objects despite crowding and scale variation.

**Figure:** Existing ARMBench detection example.

**Speaker notes:** Describe boxes as input to later pose or grasp stages.

---

## 3. Research question

- Does training resolution change usable small-object recall and confidence reliability?

**Figure:** Conceptual raw candidate → retained detection flow.

**Speaker notes:** Explain that more candidate overlaps can coexist with unchanged true positives.

---

## 4. System architecture

- Verified data → paired YOLO26n training → 320 px inference → matching → confidence analysis.

**Figure:** Architecture diagram in README.

**Speaker notes:** Describe the local upload demo as a second entry point into the same detector adapter.

---

## 5. Dataset and evaluation roles

- 128 Object-only training images, 6,650 trainer validation images, 128 fixed scoring frames.

**Figure:** Existing annotation overlay.

**Speaker notes:** Clarify that official test images remained closed.

---

## 6. Detection methodology

- Four paired seeds, common pretrained starting weights, 12 CPU epochs and identical scored inference settings.

**Figure:** Existing paired comparison chart.

**Speaker notes:** Explain one-to-one IoU ≥0.50 matching and fixed score 0.25.

---

## 7. Four-seed result

- 480 px increased raw small-target coverage in three seeds. Both arms recorded zero small true positives at 0.25.

**Figure:** [Paired comparison](../results/scale_aware_training/four_seed_v1/aggregate/paired_comparison.png).

**Speaker notes:** Quote mean overall recall of 15.09% versus 13.56% at the precision target.

---

## 8. Exploratory confidence calibration

- Three image-disjoint roles of 128 images each. Both methods lowered Brier score on all eight checkpoints.

**Figure:** [Reliability](../results/confidence_calibration/exploratory_v1/reliability.png).

**Speaker notes:** One size-conditioned run recovered one small object at 46.84% overall precision. Session independence is unknown.

---

## 9. Segmentation compatibility

- COCO8-seg validated the mask pipeline on four images. ARMBench Object has no verified mapping to the 80-class head.

**Figure:** [COCO8-seg predictions](../results/coco8_seg_handoff_v1/validation/val_batch0_pred.jpg).

**Speaker notes:** Report mask AP50–95 of 0.4192 as a smoke score with possible pretraining overlap.

---

## 10. Results and limits

- More geometric candidates did not translate into usable small detections at the target. Recording sessions and physical visibility remain unverified.

**Figure:** Existing paired small-object miss.

**Speaker notes:** Separate box overlap proxies from measured occlusion.

---

## 11. Technical contributions

- Manifest and checkpoint checks, paired CPU evaluation, exploratory calibration and local inference demonstration.

**Figure:** Live demo result and experiment index. The [browser capture notes](screenshots/README.md) explain how to reproduce the view.

**Speaker notes:** Explain what is reproducible locally and why held-out evidence is limited.

---

## 12. Future development

- Acquire session IDs, validate an Object-only mask model, then pair detections with calibrated depth for 3D localization and grasp prediction.

**Figure:** Conceptual RGB + depth → pose → grasp pipeline.

**Speaker notes:** Ask the supervisor which benchmark and lab resources should support the next stage.
