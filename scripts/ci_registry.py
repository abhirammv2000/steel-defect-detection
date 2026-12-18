"""Build a registry holding one random-weight model, for the container smoke test in CI."""
import json
import sys

import torch

from app.predictor import build_unet
from ops import registry
from ops.export import export_fp32

out = sys.argv[1]
torch.manual_seed(0)
torch.save(build_unet().state_dict(), f"{out}/w.pt")
export_fp32(f"{out}/w.pt", f"{out}/m.onnx")
json.dump({"threshold": 0.5, "min_area": [0, 0, 0, 0], "val": {},
           "test": {"kaggle_dice": 0.0, "defect_dice": 0.0, "defect_present": {"recall": 0.0, "precision": 0.0}}},
          open(f"{out}/e.json", "w"))
version = registry.add(f"{out}/m.onnx", f"{out}/e.json", registry=f"{out}/registry")
registry.promote(version, registry=f"{out}/registry")
print(version)
