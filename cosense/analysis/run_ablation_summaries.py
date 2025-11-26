import argparse
import json
import os

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", type=str, required=True,
                        help="Root dir with ablation json files.")
    parser.add_argument("--output_path", type=str, required=True)
    args = parser.parse_args()

    summary = {}
    for root, _, files in os.walk(args.results_root):
        for name in files:
            if not name.endswith(".json"):
                continue
            path = os.path.join(root, name)
            with open(path, "r") as f:
                rec = json.load(f)
            key = rec.get("config_name", os.path.splitext(name)[0])
            summary[key] = {
                "val_acc": rec.get("val_acc", None),
                "token_ratio": rec.get("token_ratio", None),
                "notes": rec.get("notes", ""),
            }

    with open(args.output_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Wrote ablation summary to {args.output_path}")

if __name__ == "__main__":
    main()
