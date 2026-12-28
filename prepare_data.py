"""Étape 2 : split 80/20 stratifié d'EuroSAT + partitionnement IID / Dirichlet pour FedLab.

Usage :
  python prepare_data.py                       # 10 clients : iid + noniid
  python prepare_data.py --num-clients 100 --tag bonus100 --scenarios iid noniid
"""
import argparse
import json
import os

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from fedlab.utils.dataset.partition import VisionPartitioner

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RAW_ROOT = r"C:\Users\yessi\eurosat_data"
DATASETS_DIR = os.path.join(ROOT, "datasets")


def stratified_split(targets, test_ratio, seed):
    """Répartit chaque classe en train / test de façon stratifiée."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for c in np.unique(targets):
        idx = np.where(targets == c)[0]
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_ratio))
        test_idx.extend(idx[:n_test].tolist())
        train_idx.extend(idx[n_test:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)
    return train_idx, test_idx


def compute_norm(images, train_idx):
    """Moyenne et écart-type par canal calculés UNIQUEMENT sur le train (depuis le cache uint8)."""
    arr = images[train_idx].float() / 255.0      # (N, 3, 64, 64)
    mean = arr.mean(dim=(0, 2, 3))
    std = arr.std(dim=(0, 2, 3))
    return mean.tolist(), std.tolist()


def save_partition(dataset, partitioner, num_clients, train_idx, test_idx, out_path):
    """Les indices du partitionneur sont relatifs à train_idx : on les remappe
    vers les indices globaux du dataset EuroSAT avant sauvegarde."""
    os.makedirs(os.path.join(out_path, "train"), exist_ok=True)
    os.makedirs(os.path.join(out_path, "test"), exist_ok=True)

    targets = np.asarray(dataset.targets)
    distribution = {}
    for cid in range(num_clients):
        local_indices = partitioner[cid]
        global_indices = [int(train_idx[i]) for i in local_indices]
        torch.save(global_indices, os.path.join(out_path, "train", f"data{cid}.pkl"))
        distribution[str(cid)] = np.bincount(
            targets[global_indices], minlength=len(dataset.classes)).tolist()

    torch.save(test_idx, os.path.join(out_path, "test", "test.pkl"))
    with open(os.path.join(out_path, "distribution.json"), "w", encoding="utf-8") as f:
        json.dump(distribution, f, indent=2)

    # Vérification d'intégrité : toutes les classes du train sont présentes
    totals = np.sum(list(distribution.values()), axis=0)
    expected = np.bincount(targets[train_idx], minlength=len(dataset.classes))
    assert np.array_equal(totals, expected), f"Distribution incohérente: {totals} vs {expected}"
    return distribution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", default=DEFAULT_RAW_ROOT)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tag", default="", help="préfixe du dossier (ex: bonus100)")
    parser.add_argument("--scenarios", nargs="+", default=["iid", "noniid"],
                        choices=["iid", "noniid"])
    args = parser.parse_args()

    os.makedirs(DATASETS_DIR, exist_ok=True)
    print("Chargement EuroSAT RGB...", flush=True)
    base = torchvision.datasets.EuroSAT(root=args.raw_root, download=False)
    targets = np.asarray(base.targets)
    print(f"  {len(base)} images, {len(base.classes)} classes : {base.classes}", flush=True)

    # Cache uint8 des 27 000 images : évite de redécoder les JPEG dans chaque
    # processus FedLab (standalone ou N processus cross-process).
    cache_path = os.path.join(DATASETS_DIR, "eurosat_images_uint8.pt")
    if not os.path.exists(cache_path):
        print("  Décodage et mise en cache des images (une seule fois)...", flush=True)
        to_tensor = transforms.ToTensor()
        images = torch.empty((len(base), 3, 64, 64), dtype=torch.uint8)
        for i in range(len(base)):
            img, _ = base[i]
            images[i] = (to_tensor(img) * 255).to(torch.uint8)
        torch.save(images, cache_path)
        print(f"  Cache écrit : {cache_path} ({os.path.getsize(cache_path)/1e6:.0f} Mo)", flush=True)
    images = torch.load(cache_path, weights_only=True)

    train_idx, test_idx = stratified_split(targets, args.test_ratio, args.seed)
    print(f"  Split {1-args.test_ratio:.0%}/{args.test_ratio:.0%} "
          f"-> {len(train_idx)} train / {len(test_idx)} test", flush=True)

    mean, std = compute_norm(images, train_idx)
    meta = {
        "mean": mean, "std": std, "seed": args.seed,
        "classes": base.classes,
        "num_train": len(train_idx), "num_test": len(test_idx),
        "raw_root": args.raw_root,
    }
    with open(os.path.join(DATASETS_DIR, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"  Normalisation (train) mean={[round(v, 4) for v in mean]} "
          f"std={[round(v, 4) for v in std]}", flush=True)

    train_targets = targets[train_idx]
    for scenario in args.scenarios:
        name = f"{args.tag}_{scenario}" if args.tag else scenario
        out_path = os.path.join(DATASETS_DIR, name)
        if scenario == "iid":
            partitioner = VisionPartitioner(
                train_targets, args.num_clients, partition="iid", seed=args.seed)
        else:
            partitioner = VisionPartitioner(
                train_targets, args.num_clients, partition="noniid-labeldir",
                dir_alpha=args.alpha, seed=args.seed)

        dist = save_partition(base, partitioner, args.num_clients,
                              train_idx, test_idx, out_path)
        total = sum(sum(v) for v in dist.values())
        sizes = [sum(v) for v in dist.values()]
        classes_per_client = [sum(1 for c in v if c > 0) for v in dist.values()]
        print(f"  [{name}] {len(dist)} clients, {total} images, "
              f"taille min/max = {min(sizes)}/{max(sizes)}, "
              f"classes/client min/max = {min(classes_per_client)}/{max(classes_per_client)}"
              f" -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
