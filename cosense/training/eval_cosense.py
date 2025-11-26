import argparse
import os
import yaml
import json
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cosense.datasets.toy_vqa_dataset import ToyVQADataset
from cosense.models.cosense_agent import CoSenseAgent
from .metrics import accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--results_path", type=str, required=True)
    parser.add_argument("--token_ratio", type=float, default=1.0)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device(config["hardware"]["device"] if torch.cuda.is_available() else "cpu")

    val_ds = ToyVQADataset(
        size=config["data"]["val_size"],
        image_size=config["data"]["image_size"],
        seed=config["experiment"]["seed"] + 1,
    )
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=config["hardware"]["num_workers"])

    agent = CoSenseAgent(config, device=device)
    agent.load_state_dict(torch.load(args.checkpoint, map_location=device))
    agent.eval()

    preds, targets = [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="eval"):
            out = agent.forward_episode(batch)
            preds.append(out["pred_answer"])
            targets.append(out["target_answer"])

    acc = accuracy(preds, targets)

    os.makedirs(os.path.dirname(args.results_path), exist_ok=True)
    with open(args.results_path, "w") as f:
        json.dump({
            "token_ratio": args.token_ratio,
            "val_acc": acc,
        }, f, indent=2)

    print(f"Token ratio={args.token_ratio} -> Val acc={acc:.4f}")

if __name__ == "__main__":
    main()
