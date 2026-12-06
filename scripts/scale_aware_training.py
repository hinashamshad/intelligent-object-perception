"""Train and score the frozen scale-aware seed-zero pilot."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

from scripts.tiled_comparison import load_module, read, save, sha

OUT = Path("results/scale_aware_training/pilot_v1").resolve()
PRIOR = OUT.parents[1] / "armbench_yolo26n_duration_320_v1"


def trainer():
    return load_module(OUT / "trainer_snapshot.py", "duration_trainer")


def phase(name):
    os.environ["YOLO_OFFLINE"] = "true"
    if name == "prepare":
        OUT.mkdir(parents=True)
        original = PRIOR / "run_duration.py"
        source = original.read_text(encoding="utf-8")
        needle = '"epochs": 12, "imgsz": 320'
        if source.count(needle) != 1:
            raise ValueError("Unexpected trainer configuration")
        snapshot = OUT / "trainer_snapshot.py"
        snapshot.write_text(source.replace("PROJECT = ROOT.parent.parent", "PROJECT = ROOT.parents[2]")
                            .replace(needle, '"epochs": 12, "imgsz": TRAINING_SIZE')
                            .replace('EPOCHS = (3, 6, 9, 12)', 'EPOCHS = (3, 6, 9, 12)\nTRAINING_SIZE = 320'),
                            encoding="utf-8")
        module = trainer()
        module.prepare()
        save(OUT / "protocol.json", {"seed":0,"sizes":[320,480],"inference_size":320,
             "epochs":12,"original_trainer_sha256":sha(original),"snapshot_sha256":sha(snapshot),
             "train_val_manifest_sha256":module.MANIFEST_HASH})
        return
    size=int(name)
    module=trainer()
    module.ROOT=OUT / f"train{size}"
    module.ROOT.mkdir()
    module.TRAINING_SIZE=size
    for path in ("validation.yaml","inputs_verified.json"):
        shutil.copyfile(OUT/path,module.ROOT/path)
    module.train()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("prepare","320","480"))
    args=p.parse_args()
    if args.phase:
        phase(args.phase)
        return
    for step in ("prepare","320","480"):
        if step=="prepare" and (OUT/"protocol.json").exists():
            continue
        if step=="prepare":
            phase(step)
            continue
        if (OUT/f"train{step}/checkpoints.json").exists():
            continue
        with (OUT/f"train{step}.log").open("x") as stream:
            subprocess.run([sys.executable,"-m","scripts.scale_aware_training","--phase",step],
                           stdout=stream,stderr=subprocess.STDOUT,check=True)


if __name__=="__main__":
    main()
