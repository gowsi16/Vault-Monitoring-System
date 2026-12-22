"""Export an upstream OSNet MSMT17 checkpoint with the matching torchreid architecture."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path("data").resolve()))
from osnet_source import osnet_x0_5

weights = torch.load("data/osnet_half.pt", map_location="cpu", weights_only=True)
model = osnet_x0_5(num_classes=1041, pretrained=False).eval()
model.load_state_dict(weights, strict=True)
torch.onnx.export(model, torch.zeros(1,3,256,128), "models/osnet_x0_5.onnx",
                  opset_version=17, dynamo=False, input_names=["image"], output_names=["embedding"])
