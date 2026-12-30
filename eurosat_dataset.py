"""Briques spécifiques EuroSAT pour FedLab :
  - EuroSATCNN : CNN adapté aux images RGB 64x64 (10 classes)
  - EuroSATFedDataset : adaptateur au format FedDataset (images chargées en RAM en uint8)
  - EuroSATTrainer / EuroSATDistTrainer : SGD + momentum 0.9
"""
import json
import os

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader, Dataset

import torch.distributed as _dist
from fedlab.core.communicator import (HEADER_DATA_TYPE_IDX, HEADER_SIZE,
                                      dtype_flab2torch)
from fedlab.core.communicator.package import Package
from fedlab.core.communicator.processor import PackageProcessor
from fedlab.core.network import DistNetwork
from fedlab.contrib.dataset.basic_dataset import FedDataset
from fedlab.contrib.algorithm.basic_client import SGDSerialClientTrainer
from fedlab.contrib.algorithm.fedavg import FedAvgClientTrainer
from fedlab.utils.serialization import SerializationTool

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW_ROOT = r"C:\Users\yessi\eurosat_data"
DATASETS_DIR = os.path.join(ROOT, "datasets")
RESULTS_DIR = os.path.join(ROOT, "results")


def _patch_fedlab_recv_package():
    """Corrige un bug amont de FedLab 1.3.0 (master) : depuis le commit 2400638,
    ``Package.slices`` contient [numel, ndim, *shape] par tenseur, mais
    ``PackageProcessor.recv_package`` alloue encore ``sum(slices)`` elements
    au lieu de la somme des seuls ``numel`` -> le recv gloo bloque indéfiniment.
    """
    def recv_package(src=None):
        buffer = torch.zeros(size=(HEADER_SIZE, ), dtype=torch.int32)
        _dist.recv(buffer, src=src)
        sender_rank, _, slices_size, message_code, data_type = Package.parse_header(buffer)
        if slices_size > 0:
            sl = torch.zeros(size=(slices_size, ), dtype=torch.int32)
            _dist.recv(sl, src=sender_rank)
            slices = [x.item() for x in sl]
            total = 0
            i = 0
            while i < len(slices):
                total += slices[i]
                i += slices[i + 1] + 2
            content = torch.zeros(size=(total, ), dtype=dtype_flab2torch(data_type))
            _dist.recv(content, src=sender_rank)
            content = Package.parse_content(slices, content)
        else:
            content = None
        return sender_rank, message_code, content

    PackageProcessor.recv_package = staticmethod(recv_package)


_patch_fedlab_recv_package()


class EuroSATCNN(nn.Module):
    """CNN léger pour EuroSAT RGB 64x64 -> 10 logits (in_channels paramétrable)."""

    def __init__(self, num_classes=10, in_channels=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),                       # 64 -> 32
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),                       # 32 -> 16
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
            nn.MaxPool2d(2),                       # 16 -> 8
            nn.AdaptiveAvgPool2d((4, 4)),          # taille garantie 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                          # 128 * 4 * 4 = 2048
            nn.Linear(128 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, num_classes),           # pas de Softmax (CrossEntropyLoss)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class FastNormalize:
    """Normalisation identique serveur/clients, à partir d'un tenseur uint8 (C,H,W).

    channels=3 : RVB normalisé avec mean/std par canal (comportement d'origine).
    channels=1 : conversion en niveaux de gris (0.299 R + 0.587 G + 0.114 B)
                 puis normalisation avec mean/std déduits des statitiques RVB.
    """

    GRAY_W = (0.299, 0.587, 0.114)

    def __init__(self, mean, std, channels=3):
        self.channels = channels
        self.mean_rgb = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std_rgb = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
        if channels == 1:
            w = torch.tensor(self.GRAY_W, dtype=torch.float32).view(3, 1, 1)
            self.mean = (self.mean_rgb * w).sum()
            self.std = torch.sqrt(((self.std_rgb * w) ** 2).sum())
        else:
            self.mean = self.mean_rgb
            self.std = self.std_rgb

    def __call__(self, x):
        x = x.float() / 255.0
        if self.channels == 1:
            w = torch.tensor(self.GRAY_W, dtype=x.dtype, device=x.device).view(3, 1, 1)
            x = (x * w).sum(dim=0, keepdim=True)
        return (x - self.mean) / self.std


def get_transform(channels=3):
    """Transform unique serveur/clients, normalisation calculée sur le train uniquement."""
    with open(os.path.join(DATASETS_DIR, "meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    return FastNormalize(meta["mean"], meta["std"], channels=channels)


class FrozenBNModel(nn.Module):
    """Enveloppe un modèle pré-entraîné en gardant ses BatchNorm2d en mode eval.

    FedLab appelle ``model.train()`` côté client à chaque round : sans cette
    enveloppe, les statistiques ImageNet des BatchNorm seraient écrasées par
    les petits lots locaux (piège classique du fine-tuning).
    """

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head  # module de la tête entraînable (fc pour ResNet18)

    def train(self, mode=True):
        super().train(mode)
        for m in self.backbone.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        return self.backbone(x)


def build_model(name="cnn", in_channels=3, num_classes=10):
    """Fabrique de modèles : 'cnn' (référence) ou variantes ResNet18 ImageNet."""
    if name == "cnn":
        return EuroSATCNN(num_classes=num_classes, in_channels=in_channels)
    if name not in ("resnet18_frozen", "resnet18_ft"):
        raise ValueError(f"Modèle inconnu : {name}")

    weights = torchvision.models.ResNet18_Weights.DEFAULT
    net = torchvision.models.resnet18(weights=weights)
    if in_channels != 3:
        # Adapte la première convolution (somme des poids RVB = luminance).
        old = net.conv1.weight.data
        new = torch.zeros((old.shape[0], in_channels, 7, 7), dtype=old.dtype)
        for c in range(in_channels):
            new[:, c:c + 1] = old[:, c % 3:c % 3 + 1]
        net.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2,
                              padding=3, bias=False)
        net.conv1.weight.data = new
    net.fc = nn.Linear(net.fc.in_features, num_classes)

    # Feature extraction : tout le backbone est gelé, seule la tête apprend.
    for p in net.parameters():
        p.requires_grad = False
    for p in net.fc.parameters():
        p.requires_grad = True
    # Fine-tuning partiel : on dégèle aussi le dernier bloc convolutionnel.
    if name == "resnet18_ft":
        for p in net.layer4.parameters():
            p.requires_grad = True
    return FrozenBNModel(net, net.fc)


class TransformSubset(Dataset):
    """Sous-ensemble d'images en RAM (uint8) appliquant la normalisation."""

    def __init__(self, images, targets, indices, transform=None):
        self.images = images
        self.targets = targets
        self.indices = indices
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        img = self.images[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, self.targets[idx]


class EuroSATFedDataset(FedDataset):
    """Jeu de données fédéré pour EuroSAT : indices sauvegardés par prepare_data.py.

    get_dataloader(type="test", batch_size=128) est appelé sans id par
    SyncServerHandler.evaluate() -> id=None est donc obligatoire.
    Les 27 000 images sont décodées une seule fois (~330 Mo en uint8) pour éviter
    de relire les JPEG à chaque époque.
    """

    def __init__(self, path, num_clients=10, raw_root=RAW_ROOT, transform=None, channels=3):
        super().__init__()
        self.path = path
        self.num_clients = num_clients
        self.num = num_clients
        self.raw_root = raw_root
        self.channels = channels
        self.transform = transform if transform is not None else get_transform(channels)
        self._base = None
        self._images = None

    def _load_base(self):
        if self._base is None:
            self._base = torchvision.datasets.EuroSAT(root=self.raw_root, download=False)
            cache_path = os.path.join(DATASETS_DIR, "eurosat_images_uint8.pt")
            if os.path.exists(cache_path):
                self._images = torch.load(cache_path, weights_only=True)
            else:
                # Repli si prepare_data.py n'a pas encore créé le cache
                n = len(self._base)
                self._images = torch.empty((n, 3, 64, 64), dtype=torch.uint8)
                for i in range(n):
                    img, _ = self._base[i]
                    self._images[i] = torch.from_numpy(
                        np.asarray(img, dtype=np.uint8).copy()).permute(2, 0, 1)
        return self._base

    def get_dataset(self, id=None, type="train"):
        base = self._load_base()
        if type == "test":
            indices = torch.load(
                os.path.join(self.path, "test", "test.pkl"), weights_only=False)
        else:
            indices = torch.load(
                os.path.join(self.path, "train", f"data{id}.pkl"), weights_only=False)
        return TransformSubset(self._images, base.targets, indices, transform=self.transform)

    def get_dataloader(self, id=None, batch_size=None, type="train"):
        dataset = self.get_dataset(id, type)
        if batch_size is None:
            batch_size = len(dataset)
        return DataLoader(dataset, batch_size=batch_size, shuffle=(type == "train"))


class LocalFileDistNetwork(DistNetwork):
    """DistNetwork avec rendez-vous FileStore local.

    Évite le TCPStore de PyTorch qui, sur cette machine Windows, tente de
    résoudre le nom d'hôte HP_VICTUS.home (erreur 10049) pour 11 processus.
    Le reste du protocole FedLab (send/recv via gloo) est inchangé.
    """

    def init_network_connection(self):
        self._LOGGER.info(self.__str__())
        iface = os.environ.get("GLOO_SOCKET_IFNAME") or self.ethernet
        if iface is not None:
            os.environ["GLOO_SOCKET_IFNAME"] = iface
        store_name = os.environ.get("FEDLAB_STORE_NAME", "_dist_store")
        store_path = os.path.join(RESULTS_DIR, store_name).replace("\\", "/")
        dist.init_process_group(
            backend=self.dist_backend,
            init_method=f"file:///{store_path}",
            rank=self.rank,
            world_size=self.world_size,
        )


class EuroSATTrainer(SGDSerialClientTrainer):
    """Standalone : SGD + momentum 0.9, avec lr différencié optionnel (fine-tuning)."""

    def setup_optim(self, epochs, batch_size, lr, momentum=0.9, backbone_lr=None):
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        if backbone_lr is None:
            params = self._model.parameters()
        else:
            head = getattr(self._model, "head", None)
            if head is None:
                head = getattr(self._model, "classifier", None)
            head_ids = {id(p) for p in head.parameters()}
            backbone_params = [p for p in self._model.parameters()
                               if id(p) not in head_ids and p.requires_grad]
            head_params = [p for p in head.parameters() if p.requires_grad]
            params = [{"params": backbone_params, "lr": backbone_lr},
                      {"params": head_params, "lr": lr}]
        self.optimizer = torch.optim.SGD(params, lr, momentum=momentum)
        self.criterion = nn.CrossEntropyLoss()


class HeadOnlyTrainer(EuroSATTrainer):
    """Entraînement standalone n'échangeant QUE les paramètres entraînables.

    Avec un backbone ImageNet gelé, les ~11,18 M de poids du backbone sont
    identiques chez le serveur et tous les clients et ne changent jamais :
    les transmettre à chaque round est inutile. On utilise les utilitaires
    ``serialize_trainable_model`` / ``deserialize_trainable_model`` de FedLab
    (le dépôt FedLab reste inchangé), ce qui fait passer l'échange de 44,73 Mo
    à ~0,02 Mo par client et par round. Le modèle complet reste intact en local
    et est sauvegardé en entier à la fin du run.
    """

    def train(self, model_parameters, train_loader):
        SerializationTool.deserialize_trainable_model(self._model, model_parameters)
        self._model.train()
        for _ in range(self.epochs):
            for data, target in train_loader:
                if self.cuda:
                    data = data.cuda(self.device)
                    target = target.cuda(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
        return [SerializationTool.serialize_trainable_model(self._model)]


class EuroSATDistTrainer(FedAvgClientTrainer):
    """Cross-process : FedAvgClientTrainer + momentum + poids = taille du dataset local.

    FedLab 1.3.0 : FedAvgClientTrainer.uplink_package n'envoie que [model_parameters]
    alors que FedAvgServerHandler.global_update attend [parameters, weight].
    On ajoute le nombre d'échantillons locaux pour une agrégation FedAvg pondérée.
    """

    def setup_optim(self, epochs, batch_size, lr, momentum=0.9):
        self.epochs, self.batch_size, self.lr = epochs, batch_size, lr
        self.data_size = 1
        self.optimizer = torch.optim.SGD(
            self._model.parameters(), lr, momentum=momentum)
        self.criterion = nn.CrossEntropyLoss()

    def train(self, model_parameters, train_loader):
        super().train(model_parameters, train_loader)
        self.data_size = sum(len(target) for _, target in train_loader)

    @property
    def uplink_package(self):
        return [self.model_parameters,
                torch.tensor([self.data_size], dtype=torch.float32)]
