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

## 6. Du cours au fédéré : transfer learning et ablation des canaux (extensions)

Le cahier des charges porte sur un **CNN RVB entraîné from scratch** : les 5 expériences ci-dessus le couvrent entièrement. Afin de faire le lien avec les notions de **transfer learning / fine-tuning** vues en cours et de montrer que le pipeline FedLab est indépendant de l'architecture et de la modalité, quatre runs additionnels ont été ajoutés **sans écraser aucun résultat existant** (noms de fichiers suffixés).

### 6.1 Intégration technique (glue uniquement, FedLab inchangé)

- `build_model(name, in_channels, num_classes)` dans `eurosat_dataset.py` :
  - `"cnn"` → `EuroSATCNN` (référence, `Conv2d(in_channels→32)`),
  - `"resnet18_frozen"` → `ResNet18` pré-entraîné ImageNet, tout le backbone gelé, tête `fc` (512→10) seule entraînable (**5 130 paramètres**),
  - `"resnet18_ft"` → idem + dernier bloc `layer4` dégelé avec un **learning rate 10× plus petit** (`--backbone-lr 0.0001` vs `0.01` pour la tête), via deux groupes de paramètres dans `EuroSATTrainer.setup_optim`.
- `FrozenBNModel` : redéfinit `train()` pour laisser les `BatchNorm2d` du backbone en mode `eval`. Sans cela, l'appel `model.train()` de FedLab à chaque round écraserait les statistiques ImageNet avec les petits lots locaux — piège classique du fine-tuning.
- `FastNormalize(channels=1)` : conversion en niveaux de gris (`0,299 R + 0,587 G + 0,114 B`) et normalisation avec `mean`/`std` déduits des statistiques calculées sur le train ; `EuroSATCNN(in_channels=1)` ne diffère de la référence que par le nombre de canaux d'entrée (356 682 vs 357 258 paramètres).

### 6.2 Résultats (jeu de test : 5 400 images)

| Approche / scénario | Rounds | Accuracy | Loss | F1 macro | 1er ≥ 80 % | Écart-type clients | Paramètres | Mo/client/round |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CNN RVB — A (IID, référence) | 50 | **93,67 %** | 0,1911 | 0,9345 | 5 | 0,46 % | 357 258 | **1,43** |
| CNN RVB — B (non-IID) | 50 | 91,56 % | 0,2427 | 0,9135 | 11 | 1,57 % | 357 258 | **1,43** |
| ResNet18 ImageNet gelé — A | 50 | 92,20 % | 0,3333 | 0,9188 | **0** | 0,45 % | 11 181 642 | 44,73 |
| ResNet18 ImageNet gelé — B | 50 | 91,20 % | 0,4008 | 0,9087 | **1** | **0,94 %** | 11 181 642 | 44,73 |
| ResNet18 fine-tuné (`layer4`, lr 1e-4) — B | **20** | **93,31 %** | 0,2485 | 0,9305 | **1** | 0,78 % | 11 181 642 | 44,73 |
| CNN 1 canal (gris) — A | 50 | 90,65 % | 0,2977 | 0,9025 | 11 | 0,33 % | 356 682 | 1,43 |

Figures associées : `results/figures/transfer_learning.png`, `transfer_learning_bars.png`, `ablation.png`, `client_variance_transfer.png` et `confusion_<extension>.png`.

### 6.3 Interprétation

1. **Gel des features ⇒ convergence immédiate et moins de dérive** : avec les « yeux » ImageNet gelés, tous les clients partagent exactement les mêmes descripteurs ; le modèle dépasse 80 % dès le **round 0/1** (vs 5/11 pour le CNN from scratch). En non-IID, l'écart-type inter-clients passe de **1,57 % à 0,94 %** (**−40 %**), confirmant la réduction du *client drift*. Le plafond est toutefois légèrement inférieur (92,20 % en IID, 91,20 % en non-IID) : des features ImageNet ne sont pas optimales pour l'imagerie satellite.
2. **Fine-tuning partiel ⇒ meilleur compromis** : dégeler `layer4` avec un lr réduit permet d'adapter les features tout en limitant la dérive : **93,31 % en non-IID en seulement 20 rounds** (+1,75 pt vs CNN non-IID, F1 macro 0,9305, écart-type 0,78 %).
3. **Coût de communication ⇒ le vrai arbitrage** : FedLab sérialise l'intégralité de `state_dict` à chaque round, soit **44,73 Mo/client/round pour ResNet18 contre 1,43 Mo pour `EuroSATCNN` (×31,3)**. Le transfer learning améliore la convergence et la robustesse au non-IID, mais au prix d'un trafic réseau ~31× supérieur : en déploiement réel, on privilégierait l'envoi de la tête seule ou une architecture légère. **Précision apportée au §8** : ce ×31,3 est un artefact de sérialisation, pas un coût intrinsèque du transfer learning (la tête seule ne représente que 0,0205 Mo).
4. **Ablation des canaux ⇒ le RVB apporte ~3 points** : passer de 3 canaux à 1 canal fait tomber l'accuracy IID de **93,67 % à 90,65 %** (**−3,02 pts**, F1 0,9025), sans changer la boucle FedAvg ni l'agrégation. Cela valide que le pipeline est **agnostique au nombre de canaux** : l'extension aux **13 bandes Sentinel-2** d'EuroSAT ne demanderait que `in_channels=13` et le cache d'images associé, sans modifier FedLab ni FedAvg.

## 7. Livrables

- `results/*.csv` : accuracy/loss par round pour les **9 expériences** (5 de base + 4 extensions).
- `results/model_*.pt` : modèles globaux finaux.
- `results/analyse_summary.md` / `.json` : récapitulatif chiffré complet (accuracy, loss, F1 macro, convergence, variance clients, paramètres, coût de communication).
- `results/figures/` : `curves.png`, `distribution.png`, `confusion_*.png`, `client_variance.png`, `transfer_learning.png`, `transfer_learning_bars.png`, `ablation.png`, `client_variance_transfer.png` (16 figures).
- `analyse.py` / `analyse.ipynb` : scripts d'analyse reproductibles.
- `README.md` : commandes de reproduction de toutes les expériences.

## 8. Bloc 1 — repère centralisé, communication « tête seule » et budget réseau

Ce bloc ajoute **trois éléments additifs** sans modifier aucun des 9 runs validés ni le dépôt FedLab. Non-régression vérifiée bit-à-bit : le code d'origine (`HEAD`) et le code modifié produisent exactement le même CSV en CPU déterministe (`round 0, loss 2,150888, accuracy 0,255000`), et les empreintes SHA-256 des 9 CSV validés sont inchangées. Il corrige l'interprétation du « ×31,3 » du §6.3 et donne un repère au 93,67 % de l'expérience A.

### 8.1 Repère centralisé (`centralized.py`)

Même `EuroSATCNN`, mêmes **21 600 images** d'entraînement, même jeu de test (**5 400 images**), mêmes hyperparamètres (SGD lr 0,01, momentum 0,9, 2 epochs/bloc, batch 32) et **exactement le même nombre de pas SGD** (~67 500) que l'expérience A : seule la fédération disparaît.

| Entraînement | Accuracy finale | Loss | F1 macro | Pic accuracy | 1er ≥ 80 % |
|---|---:|---:|---:|---:|---:|
| Centralisé (repère) | **94,43 %** | 0,2697 | **0,9424** | 95,41 % | 1 |
| FedAvg IID — A (10 clients) | 93,67 % | 0,1911 | 0,9345 | 94,17 % | 5 |

→ **Le coût du fédéré n'est que de 0,76 point d'accuracy** (et 0,0079 de F1 macro) face au centralisé, ou 0,98 pt face au meilleur round centralisé. FedAvg conserve donc l'essentiel de la performance sur ce scénario IID.

### 8.2 N'envoyer que la tête entraînable (`--comm head-only`)

Avec `resnet18_frozen`, les **11 176 512 poids du backbone ImageNet sont gelés** et identiques chez le serveur et tous les clients : les retransmettre à chaque round est inutile. L'option `--comm head-only` emploie `SerializationTool.serialize_trainable_model` / `deserialize_trainable_model` de FedLab dans `HeadOnlyTrainer` (`eurosat_dataset.py`) et `HeadOnlyMetricsHandler` (`standalone.py`) : seuls les **5 130 paramètres de la tête `fc`** (≈ **0,0205 Mo**) circulent ; le backbone reste intact en local et le modèle complet est sauvegardé en fin de run.

| Configuration | Échangé / client / round | Accuracy IID | Accuracy non-IID | Loss IID / non-IID |
|---|---:|---:|---:|---:|
| ResNet18 gelé — `state_dict` complet | 44,7266 Mo | 92,20 % | 91,20 % | 0,3333 / 0,4008 |
| ResNet18 gelé — **tête seule** | **0,0205 Mo** | **92,20 %** | **91,20 %** | 0,3333 / 0,4009 |

→ **Accuracy identique à 0,00 pt** (F1 macro inchangé à 0,9186 en IID et 0,9087 en non-IID), pour **~2 180× moins de données échangées par round**. Le « ×31,3 » du §6.3 était donc bien un **artefact de sérialisation de FedLab**, et non un coût intrinsèque du transfer learning.

### 8.3 Budget réseau complet (50 rounds × 10 clients, aller-retour)

`budget_communication.py` → `results/budget_communication.csv` et `results/figures/communication_budget.png` (4 octets/paramètre, descente + montée) :

| Configuration | Mo / client / round | Total 50 rounds (Go) | + distribution initiale du backbone (Go) |
|---|---:|---:|---:|
| EuroSATCNN (référence) | 1,4290 | 1,429 | 1,429 |
| ResNet18 gelé — complet | 44,7266 | 44,727 | 44,727 |
| ResNet18 gelé — **tête seule** | **0,0205** | **0,0205** | **0,468** |
| ResNet18 fine-tuné — complet | 44,7266 | 44,727 | 44,727 |
| EuroSATCNN 1 canal (ablation) | 1,4267 | 1,427 | 1,427 |

En régime établi, la tête seule est **69,6× moins chère** que le CNN ; même en comptant la distribution **unique** du backbone ImageNet aux 10 clients (447,06 Mo), elle reste **3,06× moins chère** que le CNN sur 50 rounds. La conclusion du §6.3 est ainsi nuancée : le vrai arbitrage n'est pas « le transfer learning coûte 31× trop cher », mais **« geler le backbone et n'échanger que la tête donne le meilleur compromis : convergence immédiate (≥ 80 % au round 0), dérive non-IID réduite et trafic divisé »**.

**Fichiers additifs du bloc 1** : `centralized.py`, `budget_communication.py`, `results/centralized.csv`, `results/iid_resnet18_frozen_headonly.csv`, `results/noniid_resnet18_frozen_headonly.csv`, `results/budget_communication.csv`, `results/figures/communication_budget.png` et leurs `model_*.pt`. Les 9 CSV, modèles, partitions, 16 figures et `analyse_summary.*` d'origine restent figés (12 runs au total : 5 de base + 4 extensions + 3 du bloc 1).
