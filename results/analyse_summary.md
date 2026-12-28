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

| Modèle | Accuracy | F1 macro |
|---|---:|---:|
| A : IID (10 clients) | 93.67 % | 0.9345 |
| B : Dirichlet α=0.5 (10 clients) | 91.56 % | 0.9135 |
| Bonus : IID (100 clients, 10 %) | 82.96 % | 0.8252 |
| Bonus : Dirichlet α=0.5 (100 clients, 10 %) | 69.70 % | 0.6681 |
| Cross-process : IID (10 clients) | 93.78 % | 0.9355 |

## Variance inter-clients (accuracy sur partition locale)

| Scénario | Moyenne | Écart-type | Min | Max |
|---|---:|---:|---:|---:|
| iid | 97.60 % | 0.46 % | 96.57 % | 98.19 % |
| noniid | 94.94 % | 1.57 % | 90.94 % | 97.02 % |
| cross_process | 97.76 % | 0.44 % | 97.08 % | 98.80 % |

Figures : `results/figures/`
