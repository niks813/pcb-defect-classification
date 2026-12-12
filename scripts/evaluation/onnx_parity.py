import numpy as np
import onnxruntime as ort
import torch

from PIL import Image

from pcb_defect.inference.predictor import PCBPredictor
from pcb_defect.training.mobilenet_v2_config import MODEL_DIR


def main():
    image_path = input("Enter ROI image path: ").strip().strip('"')

    # Load PyTorch predictor.
    predictor = PCBPredictor()

    # Apply identical preprocessing.
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image_tensor = predictor.transform(image).unsqueeze(0)

    # PyTorch inference.
    with torch.inference_mode():
        pytorch_logits = (predictor.model(image_tensor).cpu().numpy())

    # ONNX Runtime inference.
    onnx_path = MODEL_DIR / "best_padding_25.onnx"

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )

    onnx_logits = session.run(
        ["logits"],
        {"input": image_tensor.numpy()},
    )[0]

    # Compare outputs.
    max_difference = np.max(np.abs(pytorch_logits - onnx_logits))

    pytorch_class = predictor.class_names[np.argmax(pytorch_logits, axis=1)[0]]

    onnx_class = predictor.class_names[np.argmax(onnx_logits, axis=1)[0]]

    print("\nPyTorch prediction:", pytorch_class)
    print("ONNX prediction:", onnx_class)
    print(f"Maximum logit difference: {max_difference:.8f}")

    print(
        "Prediction match:",
        pytorch_class == onnx_class,
    )


if __name__ == "__main__":
    main()