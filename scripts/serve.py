#!/usr/bin/env python3
import argparse
import logging
import yaml
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Start CTR prediction server")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--model-path", required=True, help="Path to serialized model")
    parser.add_argument("--model-type", default="lr", choices=["lr", "xgboost", "lightgbm", "deepfm", "wide_deep"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    from inference.online.api import server_state
    server_state.load_model(args.model_path, args.model_type, args.threshold)

    logger.info(f"Starting server: {args.model_type} model on {args.host}:{args.port}")
    uvicorn.run(
        "inference.online.api:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
