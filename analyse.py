"""Analyse des expériences FedAvg sur EuroSAT RGB (FedLab).

Génère les figures et les métriques dans results/ :
  - figures/curves.png : accuracy / loss par round
  - figures/distribution.png : répartition classes x clients (IID vs non-IID)
  - figures/confusion_<nom>.png : matrices de confusion (jeu de test)
  - figures/client_variance.png : variance inter-clients
  - analyse_summary.json / analyse_summary.md : récapitulatif chiffré
"""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from eurosat_dataset import EuroSATCNN, EuroSATFedDataset, DATASETS_DIR, RESULTS_DIR

sns.set_theme(style="whitegrid")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

with open(os.path.join(DATASETS_DIR, "meta.json"), encoding="utf-8") as f:
    META = json.load(f)
CLASSES = META["classes"]
SHORT = [c[:6] for c in CLASSES]

CURVES = {
    "A : IID (10 clients)": "iid.csv",
    "B : Dirichlet α=0.5 (10 clients)": "noniid.csv",
    "Bonus : IID (100 clients, 10 %)": "bonus100_iid.csv",
    "Bonus : Dirichlet α=0.5 (100 clients, 10 %)": "bonus100_noniid.csv",
    "Cross-process : IID (10 clients)": "cross_process.csv",
}
MODELS = {
    "iid": "A : IID (10 clients)",
    "noniid": "B : Dirichlet α=0.5 (10 clients)",
    "bonus100_iid": "Bonus : IID (100 clients, 10 %)",
    "bonus100_noniid": "Bonus : Dirichlet α=0.5 (100 clients, 10 %)",
    "cross_process": "Cross-process : IID (10 clients)",
}

summary = {"device": device, "curves": {}, "models": {}, "clients": {}, "distribution": {}}


def load_csv(name):
    p = os.path.join(RESULTS_DIR, name)
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 20 else None


# 1. Courbes globales
frames = {label: load_csv(fn) for label, fn in CURVES.items()}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for label, df in frames.items():
    if df is None or df.empty:
        continue
    axes[0].plot(df["round"], df["accuracy"] * 100, label=label, linewidth=2)
    axes[1].plot(df["round"], df["loss"], label=label, linewidth=2)
    last = df.iloc[-1]
    hit80 = df[df["accuracy"] >= 0.80]
    summary["curves"][label] = {
        "rounds": int(len(df)),
        "final_accuracy": float(last["accuracy"]),
        "final_loss": float(last["loss"]),
        "round_80pct": int(hit80.iloc[0]["round"]) if len(hit80) else None,
        "last10_acc_std": float(df["accuracy"].tail(10).std()),
    }
    print(f"{label:36s} | rounds={len(df):3d} | acc={last.accuracy*100:6.2f}% "
          f"| loss={last.loss:.4f} | round80={summary['curves'][label]['round_80pct']}")
axes[0].set(xlabel="Round", ylabel="Accuracy (%)", title="Accuracy globale (jeu de test)")
axes[1].set(xlabel="Round", ylabel="Loss", title="Loss (jeu de test)")
for ax in axes:
    ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "curves.png"), dpi=150)
plt.close()

# 2. Distribution des données (client x classe)
def load_distribution(name):
    p = os.path.join(DATASETS_DIR, name, "distribution.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p, encoding="utf-8"))
    return np.array(list(d.values()))

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
for ax, name in zip(axes, ["iid", "noniid"]):
    mat = load_distribution(name)
    if mat is None:
        continue
    summary["distribution"][name] = {
        "classes_per_client": [int((row > 0).sum()) for row in mat],
        "samples_per_client": [int(row.sum()) for row in mat],
    }
    sns.heatmap(mat, annot=True, fmt="d", cmap="YlGnBu", ax=ax, cbar=False,
                xticklabels=SHORT, yticklabels=[f"C{i}" for i in range(len(mat))])
    ax.set_title(f"Distribution {name} (client × classe)")
    ax.set_xlabel("Classe")
    ax.set_ylabel("Client")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "distribution.png"), dpi=150)
plt.close()

# 3. Évaluation des modèles finaux sur le jeu de test (5 400 images)
test_ds = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, "iid")).get_dataset(type="test")
test_loader = DataLoader(test_ds, batch_size=128, shuffle=False)

def predict(model_path):
    model = EuroSATCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in test_loader:
            out = model(x.to(device))
            preds.extend(out.argmax(1).cpu().tolist())
            ys.extend(y.tolist())
    return np.array(ys), np.array(preds), model

y_true = None
for key, label in MODELS.items():
    p = os.path.join(RESULTS_DIR, f"model_{key}.pt")
    if not os.path.exists(p):
        continue
    y, pred, model = predict(p)
    y_true = y
    f1 = f1_score(y, pred, average="macro")
    acc = accuracy_score(y, pred)
    summary["models"][key] = {"label": label, "accuracy": float(acc), "macro_f1": float(f1)}
    print(f"{key:15s} | accuracy={acc*100:6.2f}% | F1 macro={f1:.4f}")
    cm = confusion_matrix(y, pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=SHORT, yticklabels=SHORT)
    plt.title(f"Matrice de confusion — {label}")
    plt.xlabel("Prédiction")
    plt.ylabel("Vraie classe")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, f"confusion_{key}.png"), dpi=150)
    plt.close()

    # 4. Variance inter-clients (accuracy du modèle global sur chaque partition locale)
    scenario_for_clients = {"iid": "iid", "noniid": "noniid", "cross_process": "iid"}.get(key)
    if scenario_for_clients:
        ds = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, scenario_for_clients), num_clients=10)
        accs = []
        with torch.no_grad():
            for cid in range(10):
                loader = ds.get_dataloader(cid, 128, type="train")
                correct = total = 0
                for x, yt in loader:
                    pr = model(x.to(device)).argmax(1).cpu()
                    correct += (pr == yt).sum().item()
                    total += len(yt)
                accs.append(correct / total)
        a = np.array(accs)
        summary["clients"][key] = {
            "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max()),
            "per_client": [float(v) for v in a],
        }
        print(f"  clients {key:14s} | moy={a.mean()*100:6.2f}% | écart-type={a.std()*100:5.2f}% "
              f"| min={a.min()*100:6.2f}% | max={a.max()*100:6.2f}%")

if summary["clients"]:
    plt.figure(figsize=(7, 5))
    plt.boxplot([np.array(v["per_client"]) * 100 for v in summary["clients"].values()],
                tick_labels=list(summary["clients"].keys()))
    plt.ylabel("Accuracy locale (%)")
    plt.title("Variance des performances entre clients")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "client_variance.png"), dpi=150)
    plt.close()

with open(os.path.join(RESULTS_DIR, "analyse_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

# Récapitulatif markdown lisible
lines = ["# Résumé des résultats — FedAvg / EuroSAT RGB / FedLab", "",
         "## Courbes globales (jeu de test 5 400 images)", "",
         "| Scénario | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % |",
         "|---|---:|---:|---:|---:|"]
for label, v in summary["curves"].items():
    r80 = v["round_80pct"] if v["round_80pct"] is not None else "—"
    lines.append(f"| {label} | {v['rounds']} | {v['final_accuracy']*100:.2f} % | "
                 f"{v['final_loss']:.4f} | {r80} |")
lines += ["", "## Modèles finaux (test)", "",
          "| Modèle | Accuracy | F1 macro |", "|---|---:|---:|"]
for key, v in summary["models"].items():
    lines.append(f"| {v['label']} | {v['accuracy']*100:.2f} % | {v['macro_f1']:.4f} |")
lines += ["", "## Variance inter-clients (accuracy sur partition locale)", "",
          "| Scénario | Moyenne | Écart-type | Min | Max |", "|---|---:|---:|---:|---:|"]
for key, v in summary["clients"].items():
    lines.append(f"| {key} | {v['mean']*100:.2f} % | {v['std']*100:.2f} % | "
                 f"{v['min']*100:.2f} % | {v['max']*100:.2f} % |")
lines += ["", "Figures : `results/figures/`"]
with open(os.path.join(RESULTS_DIR, "analyse_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\nFigures enregistrées dans", FIG_DIR)
