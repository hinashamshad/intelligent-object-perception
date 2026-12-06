"""Run the registered four-seed scale-aware study in resumable, serial phases."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

from scripts.scale_aware_training import OUT as PILOT
from scripts.tiled_comparison import RESULTS, load_module, read, save, sha

ROOT=PILOT.parent/"four_seed_v1"
SEEDS=(0,1,2,3)
SIZES=(320,480)


def verify_pilot():
    import torch

    plan=read(PILOT/"protocol.json")
    assert (plan["seed"],plan["sizes"],plan["inference_size"],plan["epochs"])==(0,[320,480],320,12)
    assert sha(PILOT/"trainer_snapshot.py")==plan["snapshot_sha256"]
    meta=read(PILOT/"evaluation/run_metadata.json")
    assert meta["actual_seed"]==0 and meta["inference_size"]==320
    assert sha(PILOT/"evaluation/manifest.json")==meta["manifest_sha256"]
    assert sha(RESULTS/"armbench_pilot_staging_v1/file_manifest.json")==plan["train_val_manifest_sha256"]
    settings={}
    for size in SIZES:
        run=PILOT/f"train{size}"
        c=read(run/"checkpoints.json")["12"]
        assert sha(run/c["path"])==c["sha256"]==meta["seed_checkpoints"][str(size)]["sha256"]
        assert read(run/"training_resources.json")["completed"]
        state=torch.load(run/c["path"],map_location="cpu",weights_only=False)
        assert state["epoch"]==11 and state["train_args"]["seed"]==0 and state["train_args"]["imgsz"]==size
        settings[size]=read(run/"training_configuration.json")
        assert settings[size]["seed"]==0 and settings[size]["imgsz"]==size
        assert sha(Path("yolo26n.pt"))==settings[size]["starting_checkpoint_sha256"]
        assert (run/"validation.yaml").read_bytes()==(PILOT/"validation.yaml").read_bytes()
        assert (PILOT/f"evaluation/train{size}/metrics.json").is_file()
        del state
    allowed={"data","project","imgsz"}
    assert {k for k in settings[320] if settings[320][k]!=settings[480][k]}==allowed
    return plan,meta


def prepare():
    plan,meta=verify_pilot()
    legacy=read(RESULTS/"armbench_reproducibility_v1/aggregate/results.json")
    if set(legacy["seeds"])!=set(map(str,SEEDS)):
        raise ValueError("Previous study seed registry differs")
    ROOT.mkdir()
    source=(PILOT/"trainer_snapshot.py").read_text()
    marker='"seed": 0, "deterministic": True'
    if source.count(marker)!=1:
        raise ValueError("Seed override is ambiguous")
    (ROOT/"trainer_snapshot.py").write_text(source.replace(marker,'"seed": TRAIN_SEED, "deterministic": True')
        .replace("TRAINING_SIZE = 320","TRAINING_SIZE = 320\nTRAIN_SEED = 0"))
    module=trainer()
    module.prepare()
    save(ROOT/"protocol.json",{"seeds":SEEDS,"sizes":SIZES,"epochs":12,"inference_size":320,
         "pilot_reused":str(PILOT),"pilot_checkpoints":meta["seed_checkpoints"],
         "sample_manifest_sha256":meta["manifest_sha256"],"train_val_manifest_sha256":plan["train_val_manifest_sha256"],
         "trainer_sha256":sha(ROOT/"trainer_snapshot.py"),"controller_sha256":sha(Path(__file__)),
         "official_test_used":False})


def trainer():
    return load_module(ROOT/"trainer_snapshot.py","four_seed_trainer")


def run_train(seed,size):
    module=trainer()
    module.ROOT=ROOT/f"seed_{seed}"/f"train{size}"
    module.ROOT.mkdir(parents=True)
    module.TRAINING_SIZE=size
    module.TRAIN_SEED=seed
    for name in ("validation.yaml","inputs_verified.json"):
        shutil.copyfile(ROOT/name,module.ROOT/name)
    module.train()
    expected=read(PILOT/f"train{size}/training_configuration.json")
    actual=read(module.ROOT/"training_configuration.json")
    changed={k for k in expected if expected[k]!=actual[k]}
    if changed!={"seed","data","project"} or actual["seed"]!=seed:
        raise ValueError(f"Training settings differ from pilot: {changed}")


def recover_train(seed,size,log):
    """Recover checkpoint inventory only after the trainer saved all 12 epochs."""
    module=trainer()
    folder=ROOT/f"seed_{seed}"/f"train{size}"
    module.ROOT=folder
    module.TRAINING_SIZE=size
    module.TRAIN_SEED=seed
    with (folder/"train/results.csv").open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    if [int(row["epoch"]) for row in rows]!=list(range(1,13)):
        return False
    if "12 epochs completed" not in log.read_text(errors="replace"):
        return False
    if (folder/"training_resources.json").exists():
        return False
    shutil.copyfile(log,folder/"train.log")
    module.recover_after_training()
    return True


def run_evaluation(seed):
    from scripts import evaluate_scale_aware as evaluation
    from scripts import analyze_scale_aware as analysis
    from scripts.targeted_crop_comparison import worker
    import gzip

    folder=ROOT/f"seed_{seed}"
    evaluation.OUT=folder
    evaluation.EVAL=folder/"evaluation"
    if not evaluation.EVAL.exists():
        evaluation.snapshot(seed)
    for size in SIZES:
        run=evaluation.EVAL/f"train{size}"
        destination=evaluation.EVAL/f"train{size}_raw.jsonl.gz"
        if (run/"metrics.json").exists():
            continue
        if run.exists():
            preserve(run)
        if destination.exists():
            preserve(destination)
        with gzip.open(destination,"xt",compresslevel=1,encoding="utf-8") as f:
            worker(evaluation.EVAL,str(size),"full320",run_name=f"train{size}",
                   full_observer=lambda *record:evaluation.trace(f,*record))
    analysis.OUT=folder
    analysis.EVAL=evaluation.EVAL
    if (analysis.EVAL/"analysis").exists():
        preserve(analysis.EVAL/"analysis")
    (analysis.EVAL/"example_predictions").mkdir(exist_ok=True)
    analysis.main()


def preserve(path):
    tag=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path.rename(path.with_name(f"{path.name}.attempt_{tag}"))


def event(seed,phase,status):
    with (ROOT/"events.jsonl").open("a",encoding="utf-8") as f:
        f.write(json.dumps({"time":datetime.now().astimezone().isoformat(),
                            "seed":seed,"phase":phase,"status":status})+"\n")


def launch(seed,phase,log):
    import psutil

    # The previous child can exit before Windows releases all of its memory.
    for _ in range(20):
        if psutil.virtual_memory().available >= 1500 * 2**20:
            break
        time.sleep(3)
    if log.exists():
        preserve(log)
    command=[sys.executable,"-m","scripts.four_seed_scale","--seed",str(seed),"--phase",phase]
    event(seed,phase,{"started":command})
    with log.open("x",encoding="utf-8") as f:
        process=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,check=False)
    event(seed,phase,{"exit_code":process.returncode})
    if process.returncode:
        raise RuntimeError(f"Seed {seed} phase {phase} failed. See {log}")


def train_all():
    if not (ROOT/"protocol.json").is_file():
        prepare()
    for seed in SEEDS[1:]:
        folder=ROOT/f"seed_{seed}"
        folder.mkdir(exist_ok=True)
        for size in SIZES:
            run=folder/f"train{size}"
            logfile=folder/f"train{size}.log"
            if (run/"checkpoints.json").is_file() and read(run/"training_resources.json")["completed"]:
                continue
            if run.exists():
                if (run/"train/weights/epoch11.pt").is_file() and recover_train(seed,size,logfile):
                    event(seed,str(size),"verified existing 12 completed epochs after post-training interruption")
                    continue
                preserve(run)
            launch(seed,str(size),logfile)
        if not (folder/"evaluation/analysis/comparison.json").is_file():
            launch(seed,"evaluate",folder/"evaluate.log")
    subprocess.run([sys.executable,"-m","scripts.summarize_four_seed_scale"],check=True)


def main():
    os.environ["YOLO_OFFLINE"]="true"
    os.environ["MPLCONFIGDIR"]=str(ROOT.parent/"plot_cache")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=SEEDS[1:])
    p.add_argument("--phase",choices=("320","480","evaluate"))
    args=p.parse_args()
    if args.phase=="evaluate":
        run_evaluation(args.seed)
    elif args.phase:
        run_train(args.seed,int(args.phase))
    else:
        train_all()


if __name__=="__main__":
    main()

