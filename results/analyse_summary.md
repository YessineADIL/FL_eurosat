# Résumé des résultats — FedAvg / EuroSAT RGB / FedLab

## Courbes globales (jeu de test 5 400 images)

| Scénario | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % |
|---|---:|---:|---:|---:|
| A : IID (10 clients) | 50 | 93.67 % | 0.1911 | 5 |
| B : Dirichlet α=0.5 (10 clients) | 50 | 91.56 % | 0.2427 | 11 |
| Bonus : IID (100 clients, 10 %) | 50 | 82.96 % | 0.4655 | 24 |
| Bonus : Dirichlet α=0.5 (100 clients, 10 %) | 50 | 69.70 % | 0.8404 | — |
| Cross-process : IID (10 clients) | 50 | 93.78 % | 0.1883 | 5 |

## Modèles finaux (test)

| Modèle | Accuracy | F1 macro | Paramètres | Mo/client/round |
|---|---:|---:|---:|---:|
| A : IID (10 clients) | 93.67 % | 0.9345 | 357,258 | 1.43 |
| B : Dirichlet α=0.5 (10 clients) | 91.56 % | 0.9135 | 357,258 | 1.43 |
| Bonus : IID (100 clients, 10 %) | 82.96 % | 0.8252 | 357,258 | 1.43 |
| Bonus : Dirichlet α=0.5 (100 clients, 10 %) | 69.70 % | 0.6681 | 357,258 | 1.43 |
| Cross-process : IID (10 clients) | 93.78 % | 0.9355 | 357,258 | 1.43 |
| Extension : ResNet18 gelé — A (IID) | 92.20 % | 0.9188 | 11,181,642 | 44.73 |
| Extension : ResNet18 gelé — B (non-IID) | 91.20 % | 0.9087 | 11,181,642 | 44.73 |
| Extension : ResNet18 fine-tuné — B (20 rounds) | 93.31 % | 0.9305 | 11,181,642 | 44.73 |
| Extension : CNN 1 canal — A (IID) | 90.65 % | 0.9025 | 356,682 | 1.43 |

## Variance inter-clients (accuracy sur partition locale)

| Scénario | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|
| iid | 97.60 % | 0.46 % | 96.57 % | 98.19 % |
| noniid | 94.94 % | 1.57 % | 90.94 % | 97.02 % |
| cross_process | 97.76 % | 0.44 % | 97.08 % | 98.80 % |
| iid_resnet18_frozen | 96.28 % | 0.45 % | 95.65 % | 97.08 % |
| noniid_resnet18_frozen | 93.93 % | 0.94 % | 92.76 % | 95.81 % |
| noniid_resnet18_ft | 96.34 % | 0.78 % | 95.03 % | 97.31 % |
| iid_1ch | 96.56 % | 0.33 % | 95.79 % | 96.90 % |

## Courbes des extensions (transfer learning)

| Courbe | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % |
|---|---:|---:|---:|---:|
| CNN RVB — A (IID) | 50 | 93.67 % | 0.1911 | 5 |
| CNN RVB — B (non-IID) | 50 | 91.56 % | 0.2427 | 11 |
| ResNet18 gelé — A (IID) | 50 | 92.20 % | 0.3333 | 0 |
| ResNet18 gelé — B (non-IID) | 50 | 91.20 % | 0.4008 | 1 |
| ResNet18 fine-tuné — B (20 rounds) | 20 | 93.31 % | 0.2485 | 1 |

## Courbes de l'ablation des canaux

| Courbe | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % |
|---|---:|---:|---:|---:|
| CNN RVB (3 canaux) | 50 | 93.67 % | 0.1911 | 5 |
| CNN gris (1 canal) | 50 | 90.65 % | 0.2977 | 11 |

Figures : `results/figures/`
