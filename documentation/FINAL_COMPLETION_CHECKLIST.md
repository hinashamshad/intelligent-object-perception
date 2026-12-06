# Final completion checklist

- [x] Preserved historical checkpoints and predictions. Reverified eight checkpoint hashes and prediction memberships.
- [x] Replayed all eight archived outputs and recorded TP, FP, FN, score reliability, and forward latency.
- [x] Ran 26 automated tests. All passed, with zero failures or skips reported. The initial reliability plot attempted Tk and failed to initialize Tcl. Rendering succeeded with the headless Agg backend.
- [x] Documented the test split boundary and kept it closed.
- [x] Updated the research report, slide source, and experiment index.
- [x] Completed user-approved exploratory calibration on distinct fitting, threshold and evaluation images. Session independence remains unknown. [Results](confidence_calibration_results.md)
- [x] Ran the final 28-test suite, verified all eight checkpoint digests, and retained the calibration memory-preflight failure logs.
- [ ] Run quantitative ARMBench mask evaluation after matching the label semantics and validating an eligible segmentation checkpoint. The 80-class checkpoint has no verified mapping to the Object class.
- [ ] Establish ground-truth visibility or paired observations before making physical occlusion or re-observation claims.
- [x] Prepared local commits from an explicit file allowlist. Verified that the tracked paths contain no dataset files, checkpoint files, or raw demo imagery.
- [ ] Finish a public-release review. The committed documentation still links to some local-only evidence and the code has no selected licence.

## Demonstration handoff

- [x] Recorded the pre-edit inventory and backed up research documentation.
- [x] Verified real local image inference and preserved the annotated API response.
- [x] Ran a separate, compatible COCO8-seg mask smoke validation.
- [x] Installed the pinned requirements in a fresh offline environment.
- [x] Added three CV bullets and a demo architecture diagram.
- [ ] Capture the browser view after file upload. Browser automation expired. The local endpoint and annotated output were independently verified.

## Publication preparation

Review the publisher’s dataset terms before redistributing any image or derivative. Stage approved code, test fixtures, requirements and safe docs explicitly. Review publication candidates for embedded paths, tokens, images, annotations, and checkpoint data. Spot-check staged sizes and links. Recommended commit order is source and tests, reproducibility configuration, and vetted academic documentation and aggregate figures. Keep raw dataset files, private outputs and model weights outside the release. No push was performed.

## Research status

The detection study and exploratory calibration are ready for supervisor discussion. The strongest contribution is the paired separation of candidate localization, operating performance, score reliability and CPU cost. Reliability improved on the exploratory split, while small-object recall at the precision target did not. Session-independent calibration, mask accuracy and physical robotic performance remain open.
