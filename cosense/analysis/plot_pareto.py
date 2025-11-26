import argparse
import json
import os

import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_path", type=str, required=True,
                        help="JSON file with synthetic Pareto results.")
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()

    with open(args.results_path, "r") as f:
        rec = json.load(f)

    flops = rec["flops"]
    accs = rec["retrieval_r1"]
    labels = rec["labels"]

    plt.figure(figsize=(4.0, 3.0))
    plt.scatter(flops, accs)
    for x, y, label in zip(flops, accs, labels):
        plt.text(x, y, label)

    plt.xlabel("FLOPs (G)")
    plt.ylabel("Retrieval R@1")
    plt.grid(True)
    plt.tight_layout()

    if args.output_path is None:
        args.output_path = os.path.splitext(args.results_path)[0] + "_pareto.png"

    plt.savefig(args.output_path, dpi=200)
    print(f"Saved Pareto plot to {args.output_path}")

if __name__ == "__main__":
    main()
