import csv
import json
from pathlib import Path
import cv2
import numpy as np
from defect_forge.config import load_config
from defect_forge.core import generate, initialize, prepare, train, validate

def put(root: Path, folder: str, name: str, value: np.ndarray):
    path=root/folder/name; path.parent.mkdir(parents=True,exist_ok=True); assert cv2.imwrite(str(path),value)

def test_mock_end_to_end(tmp_path):
    cfg=load_config(initialize(tmp_path/"demo","demo"))
    image=np.full((96,128,3),160,np.uint8); anomaly=image.copy(); anomaly[35:55,50:80]=60
    mask=np.zeros((96,128),np.uint8); mask[35:55,50:80]=255
    put(cfg.root,"data/anomaly","a.png",anomaly); put(cfg.root,"data/anomaly_masks","a.png",mask)
    put(cfg.root,"data/normal","n.png",image); put(cfg.root,"data/generation_masks","n.png",mask)
    assert prepare(cfg)==5; assert train(cfg).exists(); assert generate(cfg)==3
    count,report=validate(cfg); assert count==3 and report.exists()
    rows=list(csv.DictReader(report.open(encoding="utf-8"))); assert all(r["status"]=="accepted" for r in rows)
    metadata=json.loads((cfg.root/"outputs/generated/metadata.json").read_text(encoding="utf-8"))
    assert metadata[0]["license_notice"]

def test_init_is_non_destructive(tmp_path):
    config=initialize(tmp_path/"demo"); config.write_text("project: {name: custom}\n",encoding="utf-8")
    initialize(tmp_path/"demo"); assert "custom" in config.read_text(encoding="utf-8")
