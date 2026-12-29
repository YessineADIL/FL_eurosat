"""Analyse des expériences FedAvg sur EuroSAT RGB (FedLab).

Génère les figures et les métriques dans results/ :
  - figures/curves.png : accuracy / loss par round (5 scénarios de base)
  - figures/distribution.png : répartition classes x clients (IID vs non-IID)
  - figures/confusion_<nom>.png : matrices de confusion (jeu de test)
  - figures/client_variance.png : variance inter-clients (scénarios de base)
  - figures/transfer_learning.png : CNN vs ResNet18 gelé / fine-tuné + coût de communication
  - figures/ablation.png : 3 canaux (RVB) vs 1 canal (gris)
  - figures/client_variance_transfer.png : variance inter-clients avec transfer learning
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

from eurosat_dataset import build_model, EuroSATFedDataset, DATASETS_DIR, RESULTS_DIR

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
TRANSFER_CURVES = {
    "CNN RVB — A (IID)": "iid.csv",
    "CNN RVB — B (non-IID)": "noniid.csv",
    "ResNet18 gelé — A (IID)": "iid_resnet18_frozen.csv",
    "ResNet18 gelé — B (non-IID)": "noniid_resnet18_frozen.csv",
    "ResNet18 fine-tuné — B (20 rounds)": "noniid_resnet18_ft.csv",
}
ABLATION_CURVES = {
    "CNN RVB (3 canaux)": "iid.csv",
    "CNN gris (1 canal)": "iid_1ch.csv",
}
# clé -> (label, architecture, canaux, scénario_client)
MODEL_SPEC = {
    "iid": ("A : IID (10 clients)", "cnn", 3, "iid"),
    "noniid": ("B : Dirichlet α=0.5 (10 clients)", "cnn", 3, "noniid"),
    "bonus100_iid": ("Bonus : IID (100 clients, 10 %)", "cnn", 3, None),
    "bonus100_noniid": ("Bonus : Dirichlet α=0.5 (100 clients, 10 %)", "cnn", 3, None),
    "cross_process": ("Cross-process : IID (10 clients)", "cnn", 3, "iid"),
    "iid_resnet18_frozen": ("Extension : ResNet18 gelé — A (IID)", "resnet18_frozen", 3, "iid"),
    "noniid_resnet18_frozen": ("Extension : ResNet18 gelé — B (non-IID)", "resnet18_frozen", 3, "noniid"),
    "noniid_resnet18_ft": ("Extension : ResNet18 fine-tuné — B (20 rounds)", "resnet18_ft", 3, "noniid"),
    "iid_1ch": ("Extension : CNN 1 canal — A (IID)", "cnn", 1, "iid"),
}

summary = {
    "device": device,
    "curves": {}, "extension_curves": {}, "ablation_curves": {},
    "models": {}, "clients": {}, "distribution": {},
}


def load_csv(name):
    p = os.path.join(RESULTS_DIR, name)
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 20 else None


def curve_stats(df):
    last = df.iloc[-1]
    hit80 = df[df["accuracy"] >= 0.80]
    return {
        "rounds": int(len(df)),
        "final_accuracy": float(last["accuracy"]),
        "final_loss": float(last["loss"]),
        "round_80pct": int(hit80.iloc[0]["round"]) if len(hit80) else None,
        "last10_acc_std": float(df["accuracy"].tail(10).std()),
    }


# 1. Courbes globales (scénarios de base, inchangées)
frames = {label: load_csv(fn) for label, fn in CURVES.items()}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for label, df in frames.items():
    if df is None or df.empty:
        continue
    axes[0].plot(df["round"], df["accuracy"] * 100, label=label, linewidth=2)
    axes[1].plot(df["round"], df["loss"], label=label, linewidth=2)
    summary["curves"][label] = curve_stats(df)
    v = summary["curves"][label]
    print(f"{label:36s} | rounds={v['rounds']:3d} | acc={v['final_accuracy']*100:6.2f}% "
          f"| loss={v['final_loss']:.4f} | round80={v['round_80pct']}")
axes[0].set(xlabel="Round", ylabel="Accuracy (%)", title="Accuracy globale (jeu de test)")
axes[1].set(xlabel="Round", ylabel="Loss", title="Loss (jeu de test)")
for ax in axes:
    ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "curves.png"), dpi=150)
plt.close()

# 1b. Extension : transfer learning (courbes + barres accuracy/F1 + coût de communication)
ext_frames = {label: load_csv(fn) for label, fn in TRANSFER_CURVES.items()}
ext_frames = {k: v for k, v in ext_frames.items() if v is not None and not v.empty}
if ext_frames:
    for label, df in ext_frames.items():
        summary["extension_curves"][label] = curve_stats(df)
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for label, df in ext_frames.items():
        axes[0, 0].plot(df["round"], df["accuracy"] * 100, label=label, linewidth=2)
        axes[0, 1].plot(df["round"], df["loss"], label=label, linewidth=2)
    axes[0, 0].set(xlabel="Round", ylabel="Accuracy (%)", title="Accuracy — CNN vs transfer learning")
    axes[0, 1].set(xlabel="Round", ylabel="Loss", title="Loss — CNN vs transfer learning")
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    # Les barres (accuracy / coût) sont ajoutées après l'évaluation des modèles.
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "transfer_learning.png"), dpi=150)
    plt.close()

# 1c. Extension : ablation 1 canal vs 3 canaux
abl_frames = {label: load_csv(fn) for label, fn in ABLATION_CURVES.items()}
abl_frames = {k: v for k, v in abl_frames.items() if v is not None and not v.empty}
if len(abl_frames) == 2:
    for label, df in abl_frames.items():
        summary["ablation_curves"][label] = curve_stats(df)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for label, df in abl_frames.items():
        axes[0].plot(df["round"], df["accuracy"] * 100, label=label, linewidth=2)
        axes[1].plot(df["round"], df["loss"], label=label, linewidth=2)
    axes[0].set(xlabel="Round", ylabel="Accuracy (%)", title="Ablation des canaux — Accuracy")
    axes[1].set(xlabel="Round", ylabel="Loss", title="Ablation des canaux — Loss")
    for ax in axes:
        ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "ablation.png"), dpi=150)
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
test_loaders = {}
for ch in (3, 1):
    ds = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, "iid"), channels=ch).get_dataset(type="test")
    test_loaders[ch] = DataLoader(ds, batch_size=128, shuffle=False)

def predict(model_path, arch, channels):
    model = build_model(arch, in_channels=channels).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    ys, preds = [], []
    with torch.no_grad():
        for x, y in test_loaders[channels]:
            out = model(x.to(device))
            preds.extend(out.argmax(1).cpu().tolist())
            ys.extend(y.tolist())
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return np.array(ys), np.array(preds), model, params, trainable

y_true = None
for key, (label, arch, channels, scenario_for_clients) in MODEL_SPEC.items():
    p = os.path.join(RESULTS_DIR, f"model_{key}.pt")
    if not os.path.exists(p):
        continue
    y, pred, model, params, trainable = predict(p, arch, channels)
    y_true = y
    f1 = f1_score(y, pred, average="macro")
    acc = accuracy_score(y, pred)
    summary["models"][key] = {
        "label": label, "accuracy": float(acc), "macro_f1": float(f1),
        "params": params, "trainable": trainable, "comm_mb": params * 4 / 1e6,
    }
    print(f"{key:24s} | accuracy={acc*100:6.2f}% | F1 macro={f1:.4f} "
          f"| params={params:,} | {params*4/1e6:.2f} Mo")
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
    if scenario_for_clients:
        ds = EuroSATFedDataset(path=os.path.join(DATASETS_DIR, scenario_for_clients),
                               num_clients=10, channels=channels)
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
        print(f"  clients {key:22s} | moy={a.mean()*100:6.2f}% | écart-type={a.std()*100:5.2f}% "
              f"| min={a.min()*100:6.2f}% | max={a.max()*100:6.2f}%")

# 3b. Comparaison accuracy / coût de communication (transfer learning)
ext_keys = ["iid", "noniid", "iid_resnet18_frozen",
            "noniid_resnet18_frozen", "noniid_resnet18_ft"]
ext_keys = [k for k in ext_keys if k in summary["models"]]
if ext_keys:
    names = [k.replace("_", "\n") for k in ext_keys]
    accs = [summary["models"][k]["accuracy"] * 100 for k in ext_keys]
    mbs = [summary["models"][k]["comm_mb"] for k in ext_keys]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    axes[0].bar(names, accs, color="#4C72B0")
    axes[0].set(ylim=(0, 105), ylabel="%", title="Accuracy finale — CNN vs transfer learning")
    for i, a in enumerate(accs):
        axes[0].text(i, a + 1.5, f"{a:.1f}", ha="center", fontsize=9)
    axes[1].bar(names, mbs, color="#DD8452")
    axes[1].set(ylabel="Mo / client / round", title="Coût de communication (poids complets)")
    for i, m in enumerate(mbs):
        axes[1].text(i, m + 0.8, f"{m:.2f}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "transfer_learning_bars.png"), dpi=150)
    plt.close()

base_clients = ["iid", "noniid", "cross_process"]
if all(k in summary["clients"] for k in base_clients):
    plt.figure(figsize=(7, 5))
    plt.boxplot([np.array(summary["clients"][k]["per_client"]) * 100 for k in base_clients],
                tick_labels=base_clients)
    plt.ylabel("Accuracy locale (%)")
    plt.title("Variance des performances entre clients")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "client_variance.png"), dpi=150)
    plt.close()

transfer_clients = ["iid", "noniid", "noniid_resnet18_frozen", "noniid_resnet18_ft"]
transfer_clients = [k for k in transfer_clients if k in summary["clients"]]
if len(transfer_clients) >= 3:
    plt.figure(figsize=(9, 5))
    plt.boxplot([np.array(summary["clients"][k]["per_client"]) * 100 for k in transfer_clients],
                tick_labels=[k.replace("_", "\n") for k in transfer_clients])
    plt.ylabel("Accuracy locale (%)")
    plt.title("Variance inter-clients — effet du transfer learning (non-IID)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "client_variance_transfer.png"), dpi=150)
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
          "| Modèle | Accuracy | F1 macro | Paramètres | Mo/client/round |",
          "|---|---:|---:|---:|---:|"]
for key, v in summary["models"].items():
    lines.append(f"| {v['label']} | {v['accuracy']*100:.2f} % | {v['macro_f1']:.4f} | "
                 f"{v['params']:,} | {v['comm_mb']:.2f} |")
lines += ["", "## Variance inter-clients (accuracy sur partition locale)", "",
          "| Scénario | Moyenne | Écart-type | Min | Max |", "|---|---:|---:|---:|---:|"]
for key, v in summary["clients"].items():
    lines.append(f"| {key} | {v['mean']*100:.2f} % | {v['std']*100:.2f} % | "
                 f"{v['min']*100:.2f} % | {v['max']*100:.2f} % |")

if summary["extension_curves"]:
    lines += ["", "## Courbes des extensions (transfer learning)", "",
              "| Courbe | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % |",
              "|---|---:|---:|---:|---:|"]
    for label, v in summary["extension_curves"].items():
        r80 = v["round_80pct"] if v["round_80pct"] is not None else "—"
        lines.append(f"| {label} | {v['rounds']} | {v['final_accuracy']*100:.2f} % | "
                     f"{v['final_loss']:.4f} | {r80} |")
if summary["ablation_curves"]:
    lines += ["", "## Courbes de l'ablation des canaux", "",
              "| Courbe | Rounds | Accuracy finale | Loss finale | 1er round ≥ 80 % |",
              "|---|---:|---:|---:|---:|"]
    for label, v in summary["ablation_curves"].items():
        r80 = v["round_80pct"] if v["round_80pct"] is not None else "—"
        lines.append(f"| {label} | {v['rounds']} | {v['final_accuracy']*100:.2f} % | "
                     f"{v['final_loss']:.4f} | {r80} |")
lines += ["", "Figures : `results/figures/`"]
with open(os.path.join(RESULTS_DIR, "analyse_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

print("\nFigures enregistrées dans", FIG_DIR)
