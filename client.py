"""Client CROSS-PROCESS (FedAvg) sur EuroSAT RGB.

Un processus = un client. rank 0 = serveur, donc client_id = rank - 1.
Lancé par launch.ps1 avec rank = 1..10.
"""
import argparse
import os

import torch

from fedlab.core.client.manager import PassiveClientManager
from fedlab.utils.logger import Logger

from eurosat_dataset import (EuroSATCNN, EuroSATFedDataset, EuroSATDistTrainer,
                             LocalFileDistNetwork, DATASETS_DIR)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default="192.168.0.35")
    parser.add_argument("--port", default="3001")
    parser.add_argument("--world-size", type=int, default=11)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--scenario", default="iid")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--no-cuda", action="store_true")
    args = parser.parse_args()

    cuda = torch.cuda.is_available() and not args.no_cuda
    LOGGER = Logger(log_name=f"client {args.rank}")

    model = EuroSATCNN()
    network = LocalFileDistNetwork(address=(args.ip, args.port),
                                   world_size=args.world_size, rank=args.rank,
                                   ethernet="Wi-Fi")
    trainer = EuroSATDistTrainer(model, cuda=cuda)

    dataset = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, args.scenario),
                                num_clients=args.world_size - 1)
    trainer.setup_dataset(dataset)
    trainer.setup_optim(args.epochs, args.batch_size, args.lr, args.momentum)

    manager = PassiveClientManager(trainer=trainer, network=network, logger=LOGGER)
    manager.run()


if __name__ == "__main__":
    main()
