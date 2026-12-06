import gzip
import json

import numpy as np
import torch

from scripts.analyze_raw_crop_trace import oracle_count, stage
from scripts.raw_crop_trace import raw_coordinates, write_trace


def test_raw_projection_for_letterboxed_crop():
    decoded=torch.tensor([[[160.],[160.],[80.],[80.],[.8]]])
    local, mapped, gain, pad=raw_coordinates(decoded,(100,200,500,400))
    assert gain==.8 and pad==(0,80)
    assert local.tolist()==[[150.,50.,250.,150.]]
    assert mapped.tolist()==[[250.,250.,350.,350.]]


def test_stage_distinguishes_score_crop_suppression_and_merge():
    overlap=np.array([.8])
    empty=np.array([])
    assert stage(overlap,np.array([.12]),empty,empty,empty,empty,False)=="below_operating_confidence"
    assert stage(overlap,np.array([.5]),empty,empty,empty,empty,False)=="crop_postprocessing_removed"
    assert stage(overlap,np.array([.5]),overlap,np.array([.5]),empty,empty,False)=="cross_merge_removed"
    assert stage(overlap,np.array([.5]),overlap,np.array([.5]),overlap,np.array([.5]),False)=="matching_conflict"


def test_oracle_cannot_recover_two_objects_with_one_box():
    assert oracle_count(np.array([[.6,.7]]),np.array([.5]))==1
    assert oracle_count(np.array([[.6,.7]]),np.array([.1]))==0


def test_trace_preserves_prediction_below_export_floor(tmp_path):
    from ultralytics.utils.nms import non_max_suppression

    decoded=torch.tensor([[[160.,80.],[160.,80.],[80.,40.],[80.,40.],[.8,.0001]]])
    nms=non_max_suppression(decoded.clone(),.001,.70,max_det=300,multi_label=True)[0]
    local,mapped,_,_=raw_coordinates(decoded,(0,0,320,320))
    crop={"bboxes":mapped[:1],"conf":decoded[0,4,:1],"cls":torch.tensor([0.])}
    empty={key:value[:0] for key,value in crop.items()}
    path=tmp_path/"trace.jsonl.gz"
    with gzip.open(path,"wt") as file:
        write_trace(file,"demo.jpg",(320,320),(0,0,320,320),decoded,nms[:,:4],local[:1],crop,empty,crop)
    with gzip.open(path,"rt") as file:
        row=json.loads(file.readline())
    assert len(row["decoded_xywh_score"])==2
    assert row["confidence_pass_ids"]==[0] and row["crop_nms_ids"]==[0]
