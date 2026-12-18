"""One interface over the two ways the model runs: PyTorch (training, GPU) and
ONNX Runtime (serving and edge, CPU). Both take a float32 batch (B, 3, H, W) in
[0, 1] and return per-class probabilities (B, 4, H, W).
"""
import numpy as np

from app.image import NUM_CLASSES


def build_unet(pretrained: bool = False):
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name="resnet18", encoder_weights="imagenet" if pretrained else None,
                    in_channels=3, classes=NUM_CLASSES)


class TorchPredictor:
    def __init__(self, weights_path: str, device: str = "cpu"):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        self.model = build_unet()
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.to(self.device).eval()

    def predict(self, batch: np.ndarray) -> np.ndarray:
        torch = self.torch
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16,
                                             enabled=self.device.type == "cuda"):
            logits = self.model(torch.from_numpy(batch).to(self.device))
        return torch.sigmoid(logits.float()).cpu().numpy()


class OnnxPredictor:
    def __init__(self, onnx_path: str, threads: int = 0):
        import onnxruntime as ort
        options = ort.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, batch: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input_name: batch.astype(np.float32)})[0]
        return 1.0 / (1.0 + np.exp(-logits))
