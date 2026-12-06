# Final project audit

Reviewed the repository inventory, experiment documentation, saved checkpoint and prediction layout, ARMBench manifests, test suite, README and Git state. Local Git commits are present. The project has no configured publication history.

The portfolio refresh verified 35 tests, checkpoint hashes, the browser sample result and the reset control. [Current completion report](final_completion_report.md)

| Workstream | Classification | Evidence or remaining dependency |
|---|---|---|
| Object-only training derivative and fixed development manifest | Completed and verified | Native training records and prior integrity checks. The archive replay checks evaluation membership again. |
| Four-seed scale comparison | Completed and verified | Eight archived checkpoint digests and eight scoring exports. Verification uses saved artifacts. |
| Training-duration, inference-resolution, crop and tile studies | Completed but not independently reproduced | Prior logs and reports retained. No fresh inference or training. |
| Confidence diagnosis | Partially completed | One-to-one archived replay is available. This phase adds aggregate correctness and score reliability. |
| Calibration fitting | Completed but exploratory | User approved image-level roles. Eight checkpoints completed, compared with raw scores on locked images. Session independence is unknown. |
| ARMBench mask evaluation | Blocked by missing information or approval | Local mask checkpoint has an 80-class ontology. ARMBench Object has no verified corresponding output; the eight ARMBench checkpoints have box heads. |
| Physical occlusion and robot outcomes | Pending | Box overlap supports a proxy. Visibility labels and robot outcomes are missing. |
| Academic handoff | Partially completed | Existing report and slide source will be updated with the verified evidence. |
| GitHub publication | Pending | Prepare an allowlist and review licence and privacy. No push authorized. |

The final phase completed exploratory fitting and locked evaluation, verified eight checkpoint digests and passed all 28 tests. The mask compatibility review found no generic Object class in the local 80-class segmentation checkpoint. The official test split remains closed. [Calibration evidence](confidence_calibration_results.md) · [Final checklist](FINAL_COMPLETION_CHECKLIST.md)

## CV and demonstration handoff

The pre-edit inventory recorded 110,193 files, prior Git state, the eight checkpoint hashes, and copies of the research documentation and README under `results/handoff_20261206_175346`. The local demo uploaded a real development image (003073) and returned a bounding box labelled Object with confidence 0.289. The inference call took 54.2 ms on that warm run. The browser opened the local interface. The file-chooser automation expired, so verification used the actual upload endpoint and saved its annotated response. The saved image is a model output, rather than a browser screenshot.

COCO8-seg mask validation completed as a separate workflow smoke check. ARMBench quantitative mask performance remains unmeasured. A fresh CPU environment was installed from a local package cache. No official ARMBench test data or locked evaluation images were used for new development.

The publication review screened selected source and documentation for credential terms and personal paths. Local commits used the automation identity because no Git author was configured. No remote was added and no push occurred. Historical documents with local paths, model weights, datasets, prediction exports and handoff backups remain outside the commits. The public release still requires a software licence decision, asset-rights review and resolution of links to local-only research evidence. [CV bullets](cv_project_description.md) · [Reproduction](reproducibility_guide.md)
