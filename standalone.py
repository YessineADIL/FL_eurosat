"""Simulation fédérée en STANDALONE (FedAvg) sur EuroSAT RGB.

Exemples :
  python standalone.py --scenario iid --rounds 5              # test rapide
  python standalone.py --scenario iid --rounds 50             # Scénario A
  python standalone.py --scenario noniid --rounds 50          # Scénario B
  python standalone.py --scenario bonus100_iid --num-clients 100 --sample-ratio 0.1 --rounds 50
"""
import argparse
import csv
import os
import random

import numpy as np
import torch

from fedlab.contrib.algorithm.basic_server import SyncServerHandler
from fedlab.core.standalone import StandalonePipeline

from eurosat_dataset import (build_model, EuroSATFedDataset, EuroSATTrainer,
                             DATASETS_DIR, RESULTS_DIR)


class MetricsHandler(SyncServerHandler):
    """Enregistre (round, loss, accuracy) à chaque agrégation FedAvg."""

    def __init__(self, model, global_round, num_clients, sample_ratio, cuda, csv_path):
        super().__init__(model, global_round, num_clients=num_clients,
                         sample_ratio=sample_ratio, cuda=cuda)
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["round", "loss", "accuracy"])

    def global_update(self, buffer):
        super().global_update(buffer)
        loss, acc = self.evaluate()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([self.round, f"{loss:.6f}", f"{acc:.6f}"])


class NoExtraEvalPipeline(StandalonePipeline):
    """ Évite la double évaluation : MetricsHandler.evaluate() est déjà appelé à chaque round."""

    def evaluate(self):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="iid",
                        help="nom du dossier dans datasets/ (iid, noniid, bonus100_iid, ...)")
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--sample-ratio", type=float, default=1.0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--model", choices=["cnn", "resnet18_frozen", "resnet18_ft"],
                        default="cnn", help="architecture (défaut : EuroSATCNN)")
    parser.add_argument("--channels", choices=[3, 1], type=int, default=3,
                        help="canaux d'entrée : 3=RVB, 1=niveaux de gris (ablation)")
    parser.add_argument("--backbone-lr", type=float, default=None,
                        help="lr réduit pour le backbone (fine-tuning, ex. 0.0001)")
    parser.add_argument("--suffix", default="",
                        help="suffixe ajouté aux noms de fichiers de sortie")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available() and not args.no_cuda
    device = "cuda" if cuda else "cpu"

    # Nom de sortie : identique à l'origine pour les réglages par défaut.
    tag = args.scenario + args.suffix
    if args.model != "cnn":
        tag += f"_{args.model}"
    if args.channels != 3:
        tag += f"_{args.channels}ch"

    dataset = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, args.scenario),
                                num_clients=args.num_clients, channels=args.channels)
    model = build_model(args.model, in_channels=args.channels)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Scénario={args.scenario} | tag={tag} | modèle={args.model} | "
          f"canaux={args.channels} | clients={args.num_clients} | "
          f"sample_ratio={args.sample_ratio} | rounds={args.rounds} | "
          f"epochs={args.epochs} | batch={args.batch_size} | "
          f"lr={args.lr} | backbone_lr={args.backbone_lr} | momentum={args.momentum} | "
          f"param={total:,} (entraînables={trainable:,}, "
          f"{total * 4 / 1e6:.2f} Mo échangés) | device={device}", flush=True)

    csv_path = os.path.join(RESULTS_DIR, f"{tag}.csv")
    handler = MetricsHandler(model, args.rounds, args.num_clients,
                             args.sample_ratio, cuda, csv_path)
    handler.setup_dataset(dataset)

    trainer = EuroSATTrainer(model, args.num_clients, cuda=cuda)
    trainer.setup_dataset(dataset)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr, args.momentum,
                        backbone_lr=args.backbone_lr)

    pipeline = NoExtraEvalPipeline(handler, trainer)
    pipeline.main()

    model_path = os.path.join(RESULTS_DIR, f"model_{tag}.pt")
    torch.save(handler.model.state_dict(), model_path)
    print(f"Terminé. CSV: {csv_path} | Modèle: {model_path}", flush=True)


if __name__ == "__main__":
    main()
