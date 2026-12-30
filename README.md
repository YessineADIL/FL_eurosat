# FedLab + EuroSAT RGB — apprentissage fédéré (FedAvg)

Mini-projet d'apprentissage fédéré sur **EuroSAT RGB** (27 000 images satellites 64×64×3, 10 classes)
avec **FedLab 1.3.0** installé depuis GitHub (`pip install -e .` dans `C:\Users\yessi\FedLab`).

## 1. Données et partitionnement

- Jeu : `C:\Users\yessi\eurosat_data` (téléchargé via `torchvision.datasets.EuroSAT`, miroir HuggingFace `torchgeo/eurosat`).
- Split **stratifié 80/20** (seed 42) : **21 600 train / 5 400 test** (`datasets/meta.json`).
- Normalisation calculée **sur le train uniquement** : `mean=[0.3441, 0.3801, 0.4075]`, `std=[0.2028, 0.1372, 0.1157]`.
- Cache `datasets/eurosat_images_uint8.pt` (~332 Mo) : images décodées en `uint8` pour éviter de relire les JPEG à chaque epoch.
- Partitions créées par `fedlab.utils.dataset.partition.VisionPartitioner` (`prepare_data.py`) :
  - `datasets/iid` : 10 clients, 2 160 images chacun, **10/10 classes par client** (`iid`).
  - `datasets/noniid` : 10 clients, 981–3 123 images, **6–10 classes par client** (`noniid-labeldir`, Dirichlet **α = 0,5**).
  - `datasets/bonus100_iid` / `bonus100_noniid` : 100 clients (bonus 10 % participation).
  - `datasets/cp4_iid` : 4 clients pour le test cross-process rapide.
- `datasets/<scenario>/distribution.json` : matrice client × classe.

## 2. Modèle

`EuroSATCNN` (`eurosat_dataset.py`) : **357 258 paramètres** (~1,43 Mo en float32), adapté au 64×64 RGB :

| Couche | Sortie |
|---|---|
| Conv2d(3→32, 3×3) + BN + ReLU + MaxPool2d(2) | 32×32×32 |
| Conv2d(32→64, 3×3) + BN + ReLU + MaxPool2d(2) | 64×16×16 |
| Conv2d(64→128, 3×3) + BN + ReLU + MaxPool2d(2) | 128×8×8 |
| AdaptiveAvgPool2d((4,4)) | 128×4×4 |
| Flatten → Linear(2048→128) + ReLU + Dropout(0,2) → Linear(128→10) | 10 logits |

Pas de Softmax en sortie (CrossEntropyLoss). Optimiseur : **SGD lr = 0,01, momentum = 0,9**, 2 epochs locales, batch 32.

## 3. Architecture FedLab réutilisée

| Composant | FedLab | Notre glue (`fl_eurosat`) |
|---|---|---|
| Jeu fédéré | `FedDataset` | `EuroSATFedDataset` + `TransformSubset` (images en RAM, indices locaux → globaux) |
| Entraînement standalone | `SGDSerialClientTrainer` | `EuroSATTrainer` (momentum 0,9) |
| Entraînement cross-process | `FedAvgClientTrainer` | `EuroSATDistTrainer` (momentum 0,9 + poids `data_size`) |
| Serveur | `FedAvgServerHandler` | `MetricsDistHandler` (agrégation pondérée + CSV accuracy/loss) |
| Orchestration | `SynchronousServerManager`, `PassiveClientManager` | inchangées |
| Réseau | `DistNetwork` (gloo) | `LocalFileDistNetwork` (FileStore local, contournement TCPStore Windows) |
| Option « tête seule » | `SerializationTool.serialize_trainable_model` / `deserialize_trainable_model` | `HeadOnlyTrainer` + `HeadOnlyMetricsHandler` (`--comm head-only`, backbone gelé) |

**Correctifs nécessaires sur FedLab 1.3.0 (master, 2 bugs amonts)** — appliqués uniquement dans `eurosat_dataset.py`, sans modifier le dépôt FedLab :
1. `PackageProcessor.recv_package` alloue encore `sum(slices)` éléments alors que `Package.slices` contient désormais `[numel, ndim, *shape]` par tenseur (depuis le commit `2400638`) → blocage gloo sur la réception du contenu. `recv_package` est remplacé par une version qui somme les `numel`.
2. `FedAvgClientTrainer.uplink_package` n'envoie que `[model_parameters]`, alors que `FedAvgServerHandler.global_update` attend `[parameters, weight]`. `EuroSATDistTrainer.uplink_package` ajoute la taille du jeu local (`data_size`) pour une vraie moyenne pondérée.

**Windows / gloo** : le `TCPStore` de PyTorch échoue sur cette machine (résolution `HP_VICTUS.home`, erreur 10049). `LocalFileDistNetwork` utilise un `FileStore` local (`file:///.../results/_dist_store`) et `GLOO_SOCKET_IFNAME=Wi-Fi`, via `launch.ps1` (fenêtres masquées, `-u`, `--no-cuda`).

## 4. Commandes de reproduction

Depuis `C:\Users\yessi\fl_eurosat` (Python : `C:\Users\yessi\fl-venv\Scripts\python.exe`) :

```powershell
# Préparation des données / partitions (déjà effectuée)
python prepare_data.py

# Scénario A : IID, 10 clients, 50 rounds (GPU)
python -u standalone.py --scenario iid --rounds 50
# Scénario B : non-IID Dirichlet alpha=0.5, 10 clients, 50 rounds
python -u standalone.py --scenario noniid --rounds 50
# Bonus : 100 clients, 10 % de participation (IID et non-IID)
python -u standalone.py --scenario bonus100_iid --num-clients 100 --sample-ratio 0.1 --rounds 50
python -u standalone.py --scenario bonus100_noniid --num-clients 100 --sample-ratio 0.1 --rounds 50

# Cross-process : 1 serveur + N clients (world_size = N+1), GPU
powershell -ExecutionPolicy Bypass -File .\launch.ps1 -Rounds 50 -NumClients 10 -Scenario iid -Cuda
# Test rapide 4 clients (CPU par défaut) :
powershell -ExecutionPolicy Bypass -File .\launch.ps1 -Rounds 2 -NumClients 4 -Scenario cp4_iid

# Analyse (figures + métriques)
python -u analyse.py
# ou notebook analyse.ipynb

# Extensions : transfer learning (ResNet18 ImageNet) et ablation 1 canal
python -u standalone.py --scenario iid    --model resnet18_frozen --rounds 50
python -u standalone.py --scenario noniid --model resnet18_frozen --rounds 50
python -u standalone.py --scenario noniid --model resnet18_ft --backbone-lr 0.0001 --rounds 20
python -u standalone.py --scenario iid --channels 1 --rounds 50

# Bloc 1 : repère centralisé, communication « tête seule », budget réseau
python -u centralized.py
python -u standalone.py --scenario iid    --model resnet18_frozen --comm head-only --rounds 50
python -u standalone.py --scenario noniid --model resnet18_frozen --comm head-only --rounds 50
python -u budget_communication.py
```

Les options `--model`, `--channels`, `--backbone-lr` et `--comm` sont **additives** : sans elles, `standalone.py` reproduit exactement les 5 expériences d'origine (vérifié bit-à-bit en CPU déterministe). Les résultats additionnels sont écrits dans des fichiers distincts (`results/iid_resnet18_frozen.csv`, `results/iid_resnet18_frozen_headonly.csv`, `results/centralized.csv`, etc.) et ne remplacent aucun résultat existant.

## 5. Résultats et livrables

- `results/iid.csv`, `results/noniid.csv`, `results/bonus100_iid.csv`, `results/cross_process.csv` : accuracy/loss par round.
- `results/model_*.pt` : modèles globaux finaux.
- `results/figures/` : courbes accuracy/loss, heatmaps de distribution, matrices de confusion, variance inter-clients, `transfer_learning.png`, `transfer_learning_bars.png`, `ablation.png`, `client_variance_transfer.png` (16 figures).
- `results/analyse_summary.md` / `analyse_summary.json` : tableau récapitulatif (accuracy, F1 macro, convergence, écart-type clients).
- Bloc 1 : `results/centralized.csv`, `results/iid_resnet18_frozen_headonly.csv`, `results/noniid_resnet18_frozen_headonly.csv`, `results/budget_communication.csv`, `results/figures/communication_budget.png`.
- `analyse.ipynb` : notebook pédagogique complet.
- `RAPPORT.md` : description du modèle / serveur / clients, protocole et analyse comparative (en français).
