import argparse
import json
import glob
import os

import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", type=str, required=True,
                        help="Directory containing eval_token_*.json files.")
    parser.add_argument("--output_path", type=str, default=None)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.results_dir, "eval_token_*.json")))
    token_ratios = []
    accs = []

    for path in files:
        with open(path, "r") as f:
            rec = json.load(f)
        token_ratios.append(rec["token_ratio"])
        accs.append(rec["val_acc"])

    plt.figure(figsize=(4.0, 3.0))
    plt.plot(token_ratios, accs, marker="o")
    plt.xlabel("Visual token ratio")
    plt.ylabel("Validation accuracy")
    plt.grid(True)
    plt.tight_layout()

    if args.output_path is None:
        args.output_path = os.path.join(args.results_dir, "ctc_curve.png")

    plt.savefig(args.output_path, dpi=200)
    print(f"Saved CTC plot to {args.output_path}")

if __name__ == "__main__":
    main()
