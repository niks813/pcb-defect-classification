import argparse

from pcb_defect.inference.predictor import PCBPredictor


def main():
    parser = argparse.ArgumentParser(
        description="Predict PCB defects from an ROI image."
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the PCB defect ROI image.",
    )

    parser.add_argument(
        "--backend",
        choices=["pytorch", "onnx"],
        default="pytorch",
        help="Inference backend (default: pytorch).",
    )

    args = parser.parse_args()

    predictor = PCBPredictor(backend=args.backend)
    result = predictor.predict(args.image)

    print(f"\nBackend: {args.backend}")
    print(f"Predicted class: {result['predicted_class']}")
    print(f"Confidence: {result['confidence']:.4f}")

    print("\nClass probabilities:")

    for class_name, probability in result["probabilities"].items():
        print(f"{class_name:20s}: {probability:.4f}")


if __name__ == "__main__":
    main()