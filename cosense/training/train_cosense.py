import argparse
import os
import yaml
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from cosense.datasets.toy_vqa_dataset import ToyVQADataset
from cosense.models.cosense_agent import CoSenseAgent
from .logging_utils import JSONLLogger
from .metrics import accuracy

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_dataloaders(config):
    data_cfg = config["data"]
    train_ds = ToyVQADataset(
        size=data_cfg["train_size"],
        image_size=data_cfg["image_size"],
        seed=config["experiment"]["seed"],
    )
    val_ds = ToyVQADataset(
        size=data_cfg["val_size"],
        image_size=data_cfg["image_size"],
        seed=config["experiment"]["seed"] + 1,
    )
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              num_workers=config["hardware"]["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            num_workers=config["hardware"]["num_workers"])
    return train_loader, val_loader

def run_epoch(agent, loader, optimizer=None, train: bool = True):
    if train:
        agent.train()
    else:
        agent.eval()

    total_loss = 0.0
    preds, targets = [], []

    for batch in tqdm(loader, desc="train" if train else "val"):
        if train:
            optimizer.zero_grad()
        out = agent.forward_episode(batch)
        loss = out["loss"]
        total_loss += loss.item()
        preds.append(out["pred_answer"])
        targets.append(out["target_answer"])
        if train:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), 1.0)
            optimizer.step()

    avg_loss = total_loss / max(1, len(loader))
    acc = accuracy(preds, targets)
    return avg_loss, acc

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--experiment_name", type=str, default=None)
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    if args.experiment_name:
        config["experiment"]["name"] = args.experiment_name

    set_seed(config["experiment"]["seed"])

    device = torch.device(config["hardware"]["device"] if torch.cuda.is_available() else "cpu")

    train_loader, val_loader = build_dataloaders(config)
    agent = CoSenseAgent(config, device=device)

    optim_cfg = config["training"]
    optimizer = torch.optim.AdamW(
        agent.parameters(),
        lr=optim_cfg["lr"],
        weight_decay=optim_cfg["weight_decay"],
    )

    out_dir = os.path.join(
        config["experiment"]["output_dir"],
        config["experiment"]["name"],
    )
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train_logs.jsonl")
    logger = JSONLLogger(log_path)

    num_epochs = optim_cfg["num_epochs"]
    for epoch in range(num_epochs):
        train_loss, train_acc = run_epoch(agent, train_loader, optimizer, train=True)
        val_loss, val_acc = run_epoch(agent, val_loader, optimizer=None, train=False)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        print(record)
        logger.log(record)

    torch.save(agent.state_dict(), os.path.join(out_dir, "cosense_agent.pt"))
    logger.close()

if __name__ == "__main__":
    main()
