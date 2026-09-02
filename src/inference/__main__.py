"""Main CLI entry point for inference."""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Refrigerator Items Classification Inference"
    )
    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Predict command
    predict_parser = subparsers.add_parser("predict", help="Predict class for image")
    predict_parser.add_argument("--image", required=True, help="Path to image file")
    predict_parser.add_argument("--model", default=None, help="Path to model file")
    predict_parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions")
    predict_parser.add_argument("--output", default=None, help="Output JSON file path")

    # Batch predict command
    batch_parser = subparsers.add_parser("batch", help="Predict classes for multiple images")
    batch_parser.add_argument("--dir", required=True, help="Directory containing images")
    batch_parser.add_argument("--model", default=None, help="Path to model file")
    batch_parser.add_argument("--top-k", type=int, default=5, help="Number of top predictions")
    batch_parser.add_argument("--output", default=None, help="Output JSON file path")

    # Info command
    info_parser = subparsers.add_parser("info", help="Show model information")
    info_parser.add_argument("--model", required=True, help="Path to model file")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    from src.inference.predict import RefrigeratorPredictor
    from src.utils.logging import logger

    if args.command == "predict":
        predictor = RefrigeratorPredictor(model_path=args.model)
        result = predictor.predict(args.image, top_k=args.top_k)

        if args.output:
            with open(args.output, "w") as f:
                json.dump(result, f, indent=2)
            print(f"Result saved to: {args.output}")
        else:
            print(json.dumps(result, indent=2))

    elif args.command == "batch":
        from src.inference.pipeline import InferencePipeline

        pipeline = InferencePipeline(model_path=args.model)
        results = pipeline.process_directory(args.dir, top_k=args.top_k)

        if args.output:
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            print(f"Results saved to: {args.output}")
        else:
            print(json.dumps(results, indent=2))

        summary = pipeline.get_summary(results)
        print(f"\nSummary: {json.dumps(summary, indent=2)}")

    elif args.command == "info":
        predictor = RefrigeratorPredictor(model_path=args.model)
        info = predictor.get_model_info()
        print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
