"""Report the reproducibility-critical local software and accelerator state."""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torchvision
import ultralytics


def environment_report() -> dict[str, object]:
    """Return a JSON-serializable environment report."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": {
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "accelerator": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_device_count": torch.cuda.device_count(),
        },
    }


def main() -> None:
    """Print the environment report and save the identical JSON artifact."""
    report = environment_report()
    output_path = Path("results/metrics/environment.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

