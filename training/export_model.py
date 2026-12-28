import argparse


def main():
    parser = argparse.ArgumentParser(description="Export a trained Ultralytics model for deployment.")
    parser.add_argument("--weights", required=True, help="Path to a trained .pt checkpoint.")
    parser.add_argument("--format", default="onnx", help="Export format, e.g. onnx, openvino, torchscript.")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size.")
    parser.add_argument("--opset", type=int, default=12, help="ONNX opset version.")
    parser.add_argument("--simplify", action="store_true", help="Simplify the exported ONNX graph.")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.weights)
    result = model.export(
        format=args.format,
        imgsz=args.imgsz,
        opset=args.opset,
        simplify=args.simplify,
    )
    print(result)


if __name__ == "__main__":
    main()
