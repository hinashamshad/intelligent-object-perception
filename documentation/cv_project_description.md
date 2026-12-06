# CV project description

**Intelligent Object Perception for Robotic Applications** · Python, PyTorch, Ultralytics YOLO26n, OpenCV

- Built a reproducible ARMBench Object detection pipeline with validated annotations, checkpoint hashing, one-to-one IoU matching and a local image-upload inference demo.
- Evaluated eight checkpoints across four matched seeds, comparing 320 and 480 px training at fixed inference resolution and measuring localization, operating-point recall and CPU cost.
- Evaluated global and size-conditioned confidence calibration on separate development partitions. Both lowered Brier score on all eight checkpoints, while neither improved small-object recall at the 50% precision target.

## Portfolio description

This project investigates reliable object detection in cluttered warehouse scenes using ARMBench and YOLO26n. It includes a validated dataset derivative, four seed-matched resolution comparisons, reproducible checkpoint and prediction checks, and a local CPU demo with annotated image export. Exploratory calibration improved prediction reliability as measured by Brier score. Small-object recall at the target precision did not improve. A separate COCO8-seg smoke evaluation demonstrates the segmentation workflow.

## 30-second interview explanation

“I wanted to know whether increasing image resolution made a warehouse detector better at finding small objects. I trained two YOLO26n configurations using four matched seeds and evaluated them the same way. Higher-resolution training found more candidate boxes in most seeds, but those boxes did not translate into useful small-object detections. I also tested calibration on separate development images. The scores became more reliable, while small-object recall at the precision target stayed unchanged.”

## Technical interview explanation

Use the 320 versus 480 px training comparison to explain experimental control. Both arms use the same initial checkpoint, number of epochs and 320 px inference. Raw overlap measures geometric coverage. A true positive requires a retained prediction to match an unused target at IoU ≥0.50. Global calibration rescales confidence without changing ordering, while size-conditioned scoring can reorder candidates. Explain why a lower Brier score can coexist with the same recall, and disclose unknown recording-session independence, incomplete ARMBench mask validation and the absence of manipulation trials.
