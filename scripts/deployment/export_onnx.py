import torch
import onnx

from pcb_defect.models.mobilenet import create_mobilenet_v2
from pcb_defect.training.mobilenet_v2_config import MODEL_DIR


def export_model():
    checkpoint_path = MODEL_DIR / "best_padding_25.pth"
    output_path = MODEL_DIR / "best_padding_25.onnx"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    class_names = checkpoint["class_names"]
    image_size = checkpoint["experiment_config"]["image_size"]

    model = create_mobilenet_v2(
        num_classes=len(class_names),
        pretrained=False,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 3, image_size, image_size)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        model,
        dummy_input,
        str(output_path),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
    )

    # Validate exported ONNX model.
    onnx_model = onnx.load(str(output_path))
    onnx.checker.check_model(onnx_model)

    print("ONNX export successful.")
    print(f"Model: {output_path}")
    print(f"Input shape: [batch, 3, {image_size}, {image_size}]")
    print(f"Classes: {class_names}")


if __name__ == "__main__":
    export_model()