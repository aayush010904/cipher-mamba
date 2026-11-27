"""Create an encrypted, EViT-ready Corel-10K bundle without training.

Run from the project root, for example:
    python prepare_corel10k_evit.py --workers 2

The output contains encrypted bitstreams, private key material, the local and
Huffman feature arrays consumed by EViT, labels, and a manifest. No model
training is started by this script.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from optimized_corel10k import DATASET, preprocess


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET,
                        help="Corel-10K root with one image folder per class")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "data" / "corel10k_processed",
                        help="Folder where encrypted data and EViT features are saved")
    parser.add_argument("--workers", type=int, default=2,
                        help="Concurrent CPU workers (default: 2)")
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--width", type=int, default=192)
    parser.add_argument("--seed", type=int, default=2020)
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.height < 8 or args.width < 8 or args.height % 8 or args.width % 8:
        parser.error("--height and --width must be positive multiples of 8")
    if not args.dataset.is_dir():
        parser.error(f"Dataset folder does not exist: {args.dataset}")

    preprocess(args.dataset, args.output, args.height, args.width,
               args.workers, sample_count=None, seed=args.seed)
    print(f"\nEViT-ready encrypted dataset saved to: {args.output.resolve()}")
    print("Training was not started. Keep the secret_keys/ folder private.")


if __name__ == "__main__":
    main()
