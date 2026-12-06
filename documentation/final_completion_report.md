# Portfolio completion report

**Status: complete with documented limitations for local portfolio review. Public publication is pending.**

The follow-up saved genuine [local browser screenshots](screenshots/README.md) and produced a separate Object-only ARMBench training-mask derivative. GitHub has no configured remote or authenticated destination in this checkout. Publication requires a destination and a licence decision.

The clean-source check used a Git archive plus the two candidate changes that move the archived matching rules into `src/evaluation/detection_matching.py`. All 35 tests passed from that isolated copy in the fresh CPU environment, without local research artifacts. The matching functions were copied unchanged, and the historical scripts and outputs were preserved. Replaying the actual experiments still requires the local evidence and checkpoints listed in the reproduction guide.

| Task | Status | Evidence | Remaining issues |
|---|---|---|---|
| Demo and inference | Verified locally | Real browser run showed Object at 28.9%, original and annotated images, timing and download link. Reset returned keyboard focus to upload. A direct upload separately returned the same detection. Chrome then saved and verified the browser captures. | Captures contain local ARMBench media. |
| Software QA | Verified | All 35 tests passed in the fresh CPU environment. This includes invalid uploads and HTTP response checks. | No GPU or public-server certification. |
| Checkpoints and detection | Verified | Eight checkpoint hashes still match. The same 128 frames underpin the paired resolution experiment. | Four seeds support descriptive variability. |
| Calibration | Complete, exploratory | Three distinct 128-image validation roles with 1,100, 1,149 and 1,234 target rows. Brier fell on every checkpoint, with no small recall gain at 50% precision. | Recording-session independence remains unknown. |
| Mask evaluation | Separate smoke complete | COCO8-seg mask AP50–95 was 0.4192 on four images. The ARMBench Object class has no verified mapping to the pretrained COCO mask head. | ARMBench masks require a compatible head and frozen validation policy. |
| Academic and CV handoff | Complete locally | Report, 12 slides, CV and interview notes, and reproduction commands. Local links in the main handoff files resolved in the audit. | Some links rely on local evidence omitted from Git. |
| Public release | Pending | Reviewed local Git history, source scope and upstream terms. No test-set use, data upload or GitHub push. | Select project licensing and resolve public-facing links and asset permissions. |

## Release decision

Amazon lists the ARMBench segmentation release under CC BY 4.0 with attribution requirements. Review any depicted inventory or sensitive content before sharing images. Ultralytics describes AGPL-3.0 and Enterprise licensing options, including terms for trained models. An AGPL release can carry corresponding-source obligations, including when users interact with a modified program over a network. Confirm rights and obligations before choosing a project licence or distributing weights. No project licence was selected. [ARMBench dataset terms](https://huggingface.co/datasets/amazon/armbench-segmentation) · [Ultralytics licensing](https://www.ultralytics.com/license)

Keep source, tests, configuration, vetted documentation and aggregate figures in the publication review. Leave raw data, weights, local paths, screenshots containing dataset media, logs and private research exports outside the public release unless explicitly cleared. Untracked artifacts are intentionally retained in this research checkout. A public clone still needs an exact link and asset review.
