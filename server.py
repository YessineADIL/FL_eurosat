"""Serveur CROSS-PROCESS (FedAvg) sur EuroSAT RGB.

Lancé par launch.ps1 avec rank=0 et world_size=11 (1 serveur + 10 clients).
"""
import argparse
import atexit
import csv
import os
import random
import traceback

import numpy as np
import torch

from fedlab.contrib.algorithm.fedavg import FedAvgServerHandler
from fedlab.core.server.manager import SynchronousServerManager
from fedlab.utils.logger import Logger

from eurosat_dataset import (EuroSATCNN, EuroSATFedDataset, LocalFileDistNetwork,
                             DATASETS_DIR, RESULTS_DIR)


class MetricsDistHandler(FedAvgServerHandler):
    """FedAvg pondéré + logging (round, loss, accuracy) à chaque round."""

    def __init__(self, model, global_round, num_clients, sample_ratio, cuda, csv_path, logger):
        # num_clients doit être fourni au constructeur : SynchronousServerManager
        # écrase ensuite handler.num_clients, mais round_clients est calculé ici.
        super().__init__(model, global_round=global_round, num_clients=num_clients,
                         sample_ratio=sample_ratio, cuda=cuda, logger=logger)
        self.csv_path = csv_path
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["round", "loss", "accuracy"])

    def global_update(self, buffer):
        super().global_update(buffer)
        loss, acc = self.evaluate()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([self.round, f"{loss:.6f}", f"{acc:.6f}"])
        print(f"SERVER round {self.round}: loss={loss:.4f} acc={acc*100:.2f}%", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.0.35")
    parser.add_argument("--port", default="3001")
    parser.add_argument("--world-size", type=int, default=11)
    parser.add_argument("--round", type=int, default=50)
    parser.add_argument("--sample", type=float, default=1.0)
    parser.add_argument("--scenario", default="iid")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available() and not args.no_cuda

    LOGGER = Logger(log_name="server")
    csv_path = os.path.join(RESULTS_DIR, "cross_process.csv")
    model = EuroSATCNN()
    handler = MetricsDistHandler(model, args.round, args.world_size - 1,
                                 args.sample, cuda, csv_path, LOGGER)
    dataset = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, args.scenario),
                                num_clients=args.world_size - 1)
    handler.setup_dataset(dataset)

    network = LocalFileDistNetwork(address=(args.ip, args.port),
                                   world_size=args.world_size, rank=0,
                                   ethernet="Wi-Fi")
    manager = SynchronousServerManager(handler=handler, network=network,
                                       mode="GLOBAL", logger=LOGGER)
    atexit.register(lambda: print("SERVER: atexit", flush=True))
    print("SERVER: lancement manager.run()", flush=True)
    try:
        manager.run()
    except BaseException:
        with open(os.path.join(RESULTS_DIR, "server_traceback.txt"), "w", encoding="utf-8") as f:
            f.write(traceback.format_exc())
        print("SERVER: exception -> server_traceback.txt", flush=True)
        raise
    print("SERVER: manager.run() terminé", flush=True)
    with open(os.path.join(RESULTS_DIR, "cross_process_done.txt"), "w", encoding="utf-8") as f:
        f.write("done")

    torch.save(handler.model.state_dict(),
               os.path.join(RESULTS_DIR, "model_cross_process.pt"))
    print(f"Serveur terminé. CSV: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
