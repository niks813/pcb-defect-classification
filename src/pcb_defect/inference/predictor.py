from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort

from PIL import Image

from pcb_defect.models.mobilenet import create_mobilenet_v2
from pcb_defect.training.dataset import create_evaluation_transform
from pcb_defect.training.mobilenet_v2_config import MODEL_DIR


class PCBPredictor:
    """Predict PCB defect classes using PyTorch or ONNX Runtime."""

    def __init__(
        self,
        backend="pytorch",
        checkpoint_path=None,
        device="cpu",
    ):
        if backend not in {"pytorch", "onnx"}:
            raise ValueError("Backend must be either 'pytorch' or 'onnx'.")

        self.backend = backend
        self.device = torch.device(device)

        if checkpoint_path is None:
            checkpoint_path = MODEL_DIR / "best_padding_25.pth"

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        self.class_names = checkpoint["class_names"]
        self.image_size = checkpoint["experiment_config"]["image_size"]

        self.transform = create_evaluation_transform(self.image_size)

        if self.backend == "pytorch":
            self.model = create_mobilenet_v2(
                num_classes=len(self.class_names),
                pretrained=False,
            )

            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()

        else:
            onnx_path = MODEL_DIR / "best_padding_25.onnx"

            if not onnx_path.exists():
                raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

            self.session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
            )

            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name

    def predict(self, image):
        """
        Predict the defect class for an image path or PIL image.

        Returns predicted class, confidence and class probabilities.
        """

        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                image = img.convert("RGB")

        elif isinstance(image, Image.Image):
            image = image.convert("RGB")

        else:
            raise TypeError("Input must be an image path or PIL Image.")

        image_tensor = self.transform(image).unsqueeze(0)

        if self.backend == "pytorch":
            image_tensor = image_tensor.to(self.device)

            with torch.inference_mode():
                logits = self.model(image_tensor)
                probabilities = F.softmax(logits, dim=1)[0]

            probabilities = probabilities.cpu().numpy()

        else:
            onnx_outputs = self.session.run(
                [self.output_name],
                {self.input_name: image_tensor.numpy().astype(np.float32)},
            )

            logits = onnx_outputs[0][0]

            # Stable softmax.
            exp_logits = np.exp(logits - np.max(logits))
            probabilities = exp_logits / exp_logits.sum()

        predicted_index = int(np.argmax(probabilities))

        return {
            "predicted_class": self.class_names[predicted_index],
            "confidence": float(probabilities[predicted_index]),
            "probabilities": {
                class_name: float(probability)
                for class_name, probability in zip(self.class_names, probabilities)
            },
        }