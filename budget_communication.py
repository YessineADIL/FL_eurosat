"""Budget réseau complet du projet (Bloc 1) sur 50 rounds x 10 clients.

Calcule le trafic réel (descente serveur->clients + montée clients->serveur)
à partir du nombre de paramètres des modèles, et distingue :
  - le trafic par round et par client ;
  - le total sur 50 rounds, avec et sans distribution initiale du backbone
    ImageNet gelé (44,73 Mo par client, une seule fois au démarrage).

Écrit results/budget_communication.csv et
results/figures/communication_budget.png (fichiers ADDITIFS, aucun
écrasement des 8 figures ni de analyse_summary.* d'origine).
"""
import csv
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch

from eurosat_dataset import RESULTS_DIR, build_model

sns.set_theme(style="whitegrid")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

ROUNDS = 50
CLIENTS = 10
BYTES_PER_PARAM = 4  # float32


def count_params(name, channels=3):
    m = build_model(name, in_channels=channels)
    total = sum(p.numel() for p in m.parameters())
    trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
    return total, trainable


rows = []
for label, model_name, channels, exchanged in [
    ("EuroSATCNN (référence)", "cnn", 3, "full"),
    ("ResNet18 gelé — state_dict complet", "resnet18_frozen", 3, "full"),
    ("ResNet18 gelé — tête seule (head-only)", "resnet18_frozen", 3, "head"),
    ("ResNet18 fine-tuné — state_dict complet", "resnet18_ft", 3, "full"),
    ("EuroSATCNN 1 canal (ablation)", "cnn", 1, "full"),
]:
    total, trainable = count_params(model_name, channels)
    n_exch = trainable if exchanged == "head" else total
    mo_round = n_exch * BYTES_PER_PARAM / 1e6
    mo_total = mo_round * ROUNDS * CLIENTS * 2  # descente + montée
    mo_init = (total - trainable) * BYTES_PER_PARAM / 1e6 * CLIENTS if exchanged == "head" else 0.0
    rows.append({
        "configuration": label,
        "params_total": total,
        "params_echanges": n_exch,
        "Mo_par_client_round": round(mo_round, 5),
        "Mo_total_aller_retour": round(mo_total, 2),
        "Mo_init_backbone": round(mo_init, 2),
        "Mo_total_avec_init": round(mo_total + mo_init, 2),
    })

df = pd.DataFrame(rows)
csv_path = os.path.join(RESULTS_DIR, "budget_communication.csv")
df.to_csv(csv_path, index=False, encoding="utf-8")

cnn = df.loc[0, "Mo_total_aller_retour"]
ho = df.loc[2, "Mo_total_aller_retour"]
ho_init = df.loc[2, "Mo_total_avec_init"]
print(df.to_string(index=False))
print(f"\nHead-only vs CNN : {cnn / ho:.1f}x moins cher en régime établi, "
      f"{cnn / ho_init:.2f}x moins cher en incluant la distribution initiale du backbone.")

# Figure additive : budget total (échelle log)
plot_df = df[["configuration", "Mo_total_aller_retour", "Mo_total_avec_init"]].copy()
plot_df["Mo_total_aller_retour"] /= 1000  # Go
plot_df["Mo_total_avec_init"] /= 1000
labels = plot_df["configuration"].tolist()
y = range(len(labels))
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.barh(y, plot_df["Mo_total_aller_retour"], height=0.55,
        color="#2a9d8f", label="Échanges sur 50 rounds (aller-retour)")
ax.barh([2], [plot_df.loc[2, "Mo_total_avec_init"]], height=0.25,
        left=[plot_df.loc[2, "Mo_total_aller_retour"]],
        color="#e9c46a", label="+ distribution initiale du backbone gelé")
ax.set_yticks(list(y))
ax.set_yticklabels(labels, fontsize=9)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlabel("Volume total échangé (Go, échelle logarithmique)")
ax.set_title(f"Budget réseau — 50 rounds × {CLIENTS} clients (10 entraînables/round)")
ax.legend(loc="lower right", fontsize=8)
for i, v in enumerate(plot_df["Mo_total_aller_retour"]):
    ax.text(v * 1.12, i, f"{v:.2f} Go", va="center", fontsize=8)
plt.tight_layout()
fig_path = os.path.join(FIG_DIR, "communication_budget.png")
plt.savefig(fig_path, dpi=160)
plt.close(fig)
print(f"Écrit : {csv_path}\nÉcrit : {fig_path}")
