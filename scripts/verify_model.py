"""Verify the actual custom checkpoint and exercise a real CPU forward pass."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.detector import PPEDetector
from src.model_registry import DEFAULT_MODE, PROFILES, EXPERIMENTAL_PROFILES, selectable_profiles

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=[*PROFILES, *EXPERIMENTAL_PROFILES, "legacy", "all"], default=DEFAULT_MODE)
    args = parser.parse_args()
    modes = list(selectable_profiles()) if args.mode == "all" else [args.mode]
    for mode in modes:
        detector = PPEDetector() if mode == "legacy" else PPEDetector(mode=mode)
        detector.warmup()
        print(json.dumps(detector.metadata, indent=2))
