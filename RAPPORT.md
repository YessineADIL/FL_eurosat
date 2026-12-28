# Mini-projet — Apprentissage fédéré sur EuroSAT RGB avec FedLab (FedAvg)

## 1. Objectif et données

Comparer l'apprentissage fédéré **FedAvg** en régime **IID** et **non-IID** sur la classification de scènes satellites.

- **Jeu** : EuroSAT RGB (`torchvision.datasets.EuroSAT`, 27 000 images 64×64×3, 10 classes : AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake).
- **Split stratifié 80/20** (seed 42) : 21 600 images d'entraînement, 5 400 images de test (jamais distribuées aux clients).
- **Normalisation** calculée sur le train uniquement : `mean = [0,3441, 0,3801, 0,4075]`, `std = [0,2028, 0,1372, 0,1157]`.
- **Cache** `datasets/eurosat_images_uint8.pt` : images décodées en `uint8` (~332 Mo) pour accélérer les epochs.
- **Partitions** produites par `fedlab.utils.dataset.partition.VisionPartitioner` :
  - `iid` : 10 clients × 2 160 images, **10 classes par client**, effectifs identiques.
  - `noniid` : partition `noniid-labeldir` avec **Dirichlet α = 0,5** → 981 à 3 123 images/client, **6 à 10 classes par client** (certaines classes quasi absentes localement).
  - `bonus100_iid` / `bonus100_noniid` : 100 clients (bonus : 10 % de participation par round).

## 2. Modèle (`EuroSATCNN`, `eurosat_dataset.py`)

CNN compact (357 258 paramètres ≈ 1,43 Mo en float32), dimensionné pour 64×64 RGB :

| Bloc | Détail | Sortie |
|---|---|---|
| 1 | Conv2d(3→32, 3×3, padding=1) + BatchNorm2d + ReLU + MaxPool2d(2) | 32×32×32 |
| 2 | Conv2d(32→64, 3×3, padding=1) + BatchNorm2d + ReLU + MaxPool2d(2) | 64×16×16 |
| 3 | Conv2d(64→128, 3×3, padding=1) + BatchNorm2d + ReLU + MaxPool2d(2) | 128×8×8 |
| Pooling | AdaptiveAvgPool2d((4,4)) → Flatten (2048) | 2048 |
| Tête | Linear(2048→128) + ReLU + Dropout(0,2) + Linear(128→10) | 10 logits |

Pas de Softmax en sortie (`CrossEntropyLoss`). Optimiseur : **SGD lr = 0,01, momentum = 0,9** ; 2 epochs locales, batch 32.

## 3. Serveur et clients : pipeline FedLab réutilisé

| Rôle | Classe FedLab utilisée | Notre glue |
|---|---|---|
| Jeu fédéré | `FedDataset` | `EuroSATFedDataset` + `TransformSubset` (remappage indices locaux → globaux, normalisation à la volée) |
| Entraînement standalone | `SGDSerialClientTrainer` | `EuroSATTrainer` (ajout momentum 0,9) |
| Entraînement distribué | `FedAvgClientTrainer`, `PassiveClientManager` | `EuroSATDistTrainer` (momentum + poids `data_size` dans `uplink_package`) |
| Serveur | `FedAvgServerHandler`, `SynchronousServerManager` | `MetricsDistHandler` (agrégation pondérée + évaluation/CSV à chaque round) |
| Réseau | `DistNetwork` (backend gloo) | `LocalFileDistNetwork` (FileStore local) |

**Protocole** : à chaque round, le serveur échantillonne les clients (`sample_ratio = 1,0` pour A/B et cross-process ; `0,1` pour le bonus), diffuse les paramètres globaux, reçoit les modèles locaux pondérés par la taille du jeu local, agrège par `Aggregators.fedavg_aggregate`, puis évalue sur les 5 400 images de test.

**Deux bugs amont de FedLab 1.3.0 (master) corrigés dans la glue uniquement** (dépôt FedLab inchangé) :
1. `PackageProcessor.recv_package` alloue `sum(slices)` alors que `Package.slices` encode `[numel, ndim, *shape]` par tenseur → blocage gloo ; remplacé par un calcul sur les seuls `numel`.
2. `FedAvgClientTrainer.uplink_package` n'envoyait que `[model_parameters]` alors que `FedAvgServerHandler.global_update` attend `[parameters, weight]` → ajout du poids `data_size`.

**Spécificité Windows** : le `TCPStore` PyTorch résout `HP_VICTUS.home` (erreur 10049). `LocalFileDistNetwork` utilise un `FileStore` sur disque (`results/_dist_store`) avec `GLOO_SOCKET_IFNAME=Wi-Fi` ; `launch.ps1` orchestre 1 serveur + N clients en fenêtres masquées (option `-Cuda` pour activer le GPU ; délai d’attente 90 min).

**Piège FedLab corrigé côté serveur** : `SyncServerHandler.round_clients` est calculé dans le constructeur à partir de `num_clients`, qui vaut 0 avant `SynchronousServerManager.setup()`. `MetricsDistHandler` reçoit donc explicitement `num_clients = world_size - 1`, sinon un seul client serait échantillonné par round malgré `sample_ratio = 1.0`.

### Commandes

```powershell
$py = "C:\Users\yessi\fl-venv\Scripts\python.exe"
& $py -u standalone.py --scenario iid --rounds 50
& $py -u standalone.py --scenario noniid --rounds 50
& $py -u standalone.py --scenario bonus100_iid --num-clients 100 --sample-ratio 0.1 --rounds 50
& $py -u standalone.py --scenario bonus100_noniid --num-clients 100 --sample-ratio 0.1 --rounds 50
powershell -ExecutionPolicy Bypass -File .\launch.ps1 -Rounds 50 -NumClients 10 -Scenario iid -Cuda
& $py -u analyse.py
```

## 4. Résultats (jeu de test : 5 400 images)

| Scénario | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % | F1 macro |
|---|---:|---:|---:|---:|---:|
| **A — IID, 10 clients, 100 % actifs** | 50 | **93,67 %** | 0,1911 | 5 | 0,9345 |
| **B — Dirichlet α=0,5, 10 clients, 100 % actifs** | 50 | **91,56 %** | 0,2427 | 11 | 0,9135 |
| Bonus — IID, 100 clients, 10 % actifs | 50 | 82,96 % | 0,4655 | 24 | 0,8252 |
| Bonus — Dirichlet α=0,5, 100 clients, 10 % actifs | 50 | 69,70 % | 0,8404 | — | 0,6681 |
| Cross-process — IID, 10 clients (GPU, gloo) | 50 | **93,78 %** | 0,1883 | 5 | 0,9355 |

### Distribution des données (`results/figures/distribution.png`)

- **IID** : chaque client reçoit exactement 2 160 images et les **10 classes** (≈216 images/classe). Les gradients locaux pointent dans des directions similaires.
- **Non-IID Dirichlet α = 0,5** : effectifs très déséquilibrés (**981 à 3 123 images**) et **6 à 10 classes par client** ; certaines classes sont presque absentes d'un client (ex. 6 classes seulement pour C0). Chaque modèle local est biaisé vers ses classes dominantes, ce qui crée une dérive (*client drift*) lors de l'agrégation.

### Variance inter-clients (accuracy du modèle global sur chaque partition locale)

| Scénario | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|
| A (IID) | 97,60 % | 0,46 % | 96,57 % | 98,19 % |
| B (non-IID) | 94,94 % | 1,57 % | 90,94 % | 97,02 % |
| Cross-process (IID) | 97,76 % | 0,44 % | 97,08 % | 98,80 % |

L'hétérogénéité multiplie l'écart-type par **~3,4** et fait chuter le pire client de **5,6 points**, sans pour autant empêcher la convergence globale.

## 5. Analyse comparative

1. **Convergence** : A atteint 80 % dès le **round 5**, B au **round 11** (6 rounds de retard), avec des oscillations plus marquées en non-IID. Le non-IID ralentit l'apprentissage mais ne le bloque pas à α = 0,5.
2. **Performance finale** : l'écart A → B est de **2,11 points d'accuracy** (93,67 % vs 91,56 %) et **0,021 de F1 macro** (0,9345 vs 0,9135). Les matrices de confusion (`results/figures/confusion_iid.png`, `confusion_noniid.png`) montrent que les erreurs restent concentrées sur les classes visuellement proches (ex. *HerbaceousVegetation* / *PermanentCrop* / *AnnualCrop*, *Industrial* / *Residential*).
3. **Effet du nombre de clients et de la participation partielle (bonus)** : passer de 10 clients tous actifs à **100 clients avec 10 % de participation** réduit fortement la fréquence de mise à jour de chaque client (~5 participations sur 50 rounds) et augmente la variance d'échantillonnage du serveur → **82,96 %** en IID (**−10,71 pts** vs A) et **69,70 %** en non-IID (**−13,26 pts** vs A, **−21,97 pts** vs le bonus IID). La combinaison *non-IID + participation partielle* est donc le régime le plus difficile.
4. **Standalone vs cross-process** : le mode cross-process (1 serveur + 10 processus clients, backend gloo, GPU) réutilise exactement le même modèle, le même partitionnement, la même participation (10/10 clients par round) et la même agrégation FedAvg pondérée. Les résultats sont quasi identiques à A : **93,78 % vs 93,67 %** (+0,11 pt), **loss 0,1883 vs 0,1911**, et 80 % atteint au **round 5** dans les deux cas. Cela valide que le pipeline distribué de FedLab reproduit fidèlement le mode standalone, avec en plus la latence de communication inter-processus et la sérialisation des paramètres (~1,43 Mo par échange).

## 6. Livrables

- `results/iid.csv`, `results/noniid.csv`, `results/bonus100_iid.csv`, `results/bonus100_noniid.csv`, `results/cross_process.csv` : accuracy/loss par round.
- `results/model_*.pt` : modèles globaux finaux.
- `results/analyse_summary.md` / `.json` : récapitulatif chiffré.
- `results/figures/` : `curves.png`, `distribution.png`, `confusion_*.png`, `client_variance.png`.
- `analyse.py` / `analyse.ipynb` : scripts d'analyse reproductibles.
