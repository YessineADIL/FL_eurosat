"""Repère centralisé (sans fédération) sur EuroSAT RGB — Bloc 1.

Même CNN, mêmes 21 600 images d'entraînement, même jeu de test (5 400 images),
mêmes hyperparamètres et exactement le même nombre de pas SGD que le scénario
fédéré A (iid) : 50 blocs de 2 epochs, batch 32, lr 0.01, momentum 0.9.
La seule différence est l'absence de partitionnement, d'agrégation FedAvg et
de communication : tout l'entraînement se fait au même endroit.

Usage :
  python centralized.py
  python centralized.py --rounds 2 --suffix _smoke
"""
import argparse
import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from fedlab.contrib.algorithm.basic_server import evaluate

from eurosat_dataset import (EuroSATCNN, TransformSubset, DATASETS_DIR,
                             RESULTS_DIR, get_transform)


def load_indices(scenario, num_clients):
    """Union des indices train des clients (les 21 600 images) + indices test."""
    path = os.path.join(DATASETS_DIR, scenario)
    train = []
    for cid in range(num_clients):
        train.extend(torch.load(os.path.join(path, "train", f"data{cid}.pkl"),
                                weights_only=False))
    test = torch.load(os.path.join(path, "test", "test.pkl"), weights_only=False)
    return sorted(set(train)), test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="iid")
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available() and not args.no_cuda
    device = "cuda" if cuda else "cpu"

    train_idx, test_idx = load_indices(args.scenario, args.num_clients)
    images = torch.load(os.path.join(DATASETS_DIR, "eurosat_images_uint8.pt"),
                        weights_only=True)
    base = torchvision_datasets_eurosat()
    targets = base.targets
    transform = get_transform(3)
    train_loader = DataLoader(
        TransformSubset(images, targets, train_idx, transform),
        batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(
        TransformSubset(images, targets, test_idx, transform),
        batch_size=128, shuffle=False)

    model = EuroSATCNN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr,
                                momentum=args.momentum)
    criterion = nn.CrossEntropyLoss()

    tag = "centralized" + args.suffix
    csv_path = os.path.join(RESULTS_DIR, f"{tag}.csv")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["round", "loss", "accuracy"])

    steps = args.rounds * args.epochs * (len(train_idx) // args.batch_size)
    print(f"Centralisée | tag={tag} | train={len(train_idx)} | test={len(test_idx)} | "
          f"rounds={args.rounds} | epochs={args.epochs} | batch={args.batch_size} | "
          f"lr={args.lr} | momentum={args.momentum} | ~{steps:,} pas SGD | "
          f"device={device}", flush=True)

    for r in range(args.rounds):
        model.train()
        for _ in range(args.epochs):
            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                loss = criterion(model(data), target)
                loss.backward()
                optimizer.step()
        loss, acc = evaluate(model, criterion, test_loader)
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([r, f"{loss:.6f}", f"{acc:.6f}"])
        if (r + 1) % 5 == 0 or r == 0 or r == args.rounds - 1:
            print(f"  round {r:2d} | loss={loss:.4f} | acc={100*acc:.2f}%", flush=True)

    torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"model_{tag}.pt"))
    print(f"Terminé. CSV: {csv_path}", flush=True)


def torchvision_datasets_eurosat():
    """Charge les labels EuroSAT (les images viennent du cache uint8)."""
    import torchvision
    return torchvision.datasets.EuroSAT(root=r"C:\Users\yessi\eurosat_data",
                                        download=False)


if __name__ == "__main__":
    main()
