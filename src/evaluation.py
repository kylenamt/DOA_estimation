import json
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.baselines import alternating_projection, ml_two_sources, omp, ss_model_order, ss_music
from src.data_generation import SCENARIOS, generate_snapshot_dataset, impairment_matrix
from src.trainer import closest_sq_err

TEST_SNRS = list(range(0, 45, 5))
PAPER_SNRS = np.arange(0, 40.1, 2.5)
TEST_SEED = 1_000_000  # test seeds above all training seeds (= step)


def rmse(est, true):
    return closest_sq_err(est, true).mean().sqrt().item()


# Objective evaluation: same test set for every model
@torch.no_grad()
def evaluate_per_k(model, x, k, doa):
    model.cuda().eval()
    out = model(x)
    pred_k = out[0].argmax(1)

    # Accuracy, RMSE (Eq. 3) and predicted counts per true K
    results = {}
    for K in range(1, 5):
        mask = k == K - 1
        results[K] = {
            "n": int(mask.sum()),
            "acc": (pred_k[mask] == K - 1).float().mean().item(),
            "rmse": rmse(out[K][mask] * model.half_fov, doa[mask, :K]),
            "pred_counts": np.bincount(pred_k[mask].cpu().numpy(), minlength=4),
        }
    return results


def evaluate_per_snr(model):
    half_fov, amp_range = SCENARIOS["A"]["half_fov"], SCENARIOS["A"]["amp_range"]
    results = {}
    for snr in TEST_SNRS:
        x, k, doa = generate_snapshot_dataset(1, 4, 16, [snr], -half_fov, half_fov, 1000, amp_range, seed=TEST_SEED + 1)
        results[snr] = evaluate_per_k(model, x, k, doa)
    return results


def plot_results(results, title=""):
    snrs = list(results)
    Ks = range(1, 5)
    acc = {K: [results[snr][K]["acc"] for snr in snrs] for K in Ks}
    rmse_ = {K: [results[snr][K]["rmse"] for snr in snrs] for K in Ks}
    counts = np.array([sum(results[snr][K]["pred_counts"] for snr in snrs) for K in Ks])
    confusion = counts / counts.sum(axis=1, keepdims=True)

    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # Accuracy and RMSE vs SNR
    for ax, metric, name, ylabel in [(axes[0], acc, "Source-count accuracy", "Accuracy"),
                                     (axes[1], rmse_, "DOA RMSE", "RMSE (degrees)")]:
        for K, c in zip(Ks, colors):
            ax.plot(snrs, metric[K], "-o", color=c, lw=2, ms=6, label=f"K = {K}")
        ax.set(title=name, xlabel="SNR (dB)", ylabel=ylabel, xticks=snrs)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.3)
        ax.legend(frameon=False)
    axes[0].set_ylim(0, 1.05)
    axes[1].set_ylim(bottom=0)

    # Confusion matrix
    ax = axes[2]
    im = ax.imshow(confusion, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{confusion[i, j]:.2f}", ha="center", va="center",
                    color="white" if confusion[i, j] > 0.5 else "black")
    ax.set(title="Confusion matrix, all SNRs (row-normalized)", xlabel="Predicted K", ylabel="True K",
           xticks=range(4), xticklabels=Ks, yticks=range(4), yticklabels=Ks)
    fig.colorbar(im, ax=ax, fraction=0.046)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


# Paper figures
@torch.no_grad()
def dnn(model, y):
    model.cuda().eval()
    out = model(torch.cat([y.real, y.imag], 1))
    return out[0], out[1:]


def test_set(scenario, snr, n, K, seed):
    half_fov, amp_range = SCENARIOS[scenario]["half_fov"], SCENARIOS[scenario]["amp_range"]
    x, k, doa = generate_snapshot_dataset(1, K, 16, [snr], -half_fov, half_fov, n, amp_range, seed)
    x, doa = x[k == K - 1], doa[k == K - 1, :K]
    return torch.complex(x[:, :16], x[:, 16:]), doa


def fig2_data(estimators):
    res = {}
    for label in estimators:
        res[label] = []
    for i, snr in enumerate(PAPER_SNRS):
        y, doa = test_set("B", snr, 4000, K=2, seed=TEST_SEED + 200 + i)
        for label, estimate in estimators.items():
            res[label].append(rmse(estimate(y), doa))
    return res


def fig3_data(estimators, scenario):
    res = {}
    for label in estimators:
        res[label] = []
    for i, snr in enumerate(PAPER_SNRS):
        y, doa = test_set(scenario, snr, 2000, K=4, seed=TEST_SEED + 300 + i)
        for label, estimate in estimators.items():
            res[label].append(rmse(estimate(y), doa))
    return res


def fig6_data(estimators, scenario):
    res = {}
    for label in estimators:
        res[f"{label} - Medium impairments"] = []
        res[f"{label} - High impairments"] = []

    # Same H for every call: reseed
    torch.manual_seed(6)
    for i, snr in enumerate(PAPER_SNRS):
        y0, doa = test_set(scenario, snr, 2000, K=4, seed=TEST_SEED + 600 + i)
        for level in ["Medium", "High"]:
            y = (impairment_matrix(2000, 16, level.lower()) @ y0[:, :, None])[:, :, 0]
            for label, estimate in estimators.items():
                res[f"{label} - {level} impairments"].append(rmse(estimate(y), doa))
    return res


def fig7_data(counters, scenario):
    half_fov, amp_range = SCENARIOS[scenario]["half_fov"], SCENARIOS[scenario]["amp_range"]
    res = {}
    for label in counters:
        res[label] = []
    for i, snr in enumerate(PAPER_SNRS):
        x, k, _ = generate_snapshot_dataset(1, 4, 16, [snr], -half_fov, half_fov, 2500, amp_range, seed=TEST_SEED + 700 + i)
        y = torch.complex(x[:, :16], x[:, 16:])
        for label, count in counters.items():
            res[label].append((count(y) == k + 1).float().mean().item())
    return res


def compute_baselines(path="results/baselines.json"):
    # Load if saved
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    data = {
        "fig2": fig2_data({"Maximum Likelihood": lambda y: ml_two_sources(y, 10.0)}),
        "fig3": fig3_data({"Alternating Projections": lambda y: alternating_projection(y, 4, 25.0),
                           "Spatial smooth. + MUSIC": lambda y: ss_music(y, 4, 25.0),
                           "OMP": lambda y: omp(y, 4, 25.0)}, "A"),
        "fig6": fig6_data({"Alt. Proj.": lambda y: alternating_projection(y, 4, 25.0)}, "A"),
        "fig7": fig7_data({"Spatial smooth. + MDL": lambda y: ss_model_order(y)[0],
                           "Spatial smooth. + AIC": lambda y: ss_model_order(y)[1]}, "A"),
    }

    # Save
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def compute_baselines_wide(path="results/baselines_wide.json"):
    # Load if saved
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    # Figs. 3, 6, 7 on scenario W (FOV 120°)
    data = {
        "fig3": fig3_data({"Alternating Projections": lambda y: alternating_projection(y, 4, 60.0),
                           "Spatial smooth. + MUSIC": lambda y: ss_music(y, 4, 60.0),
                           "OMP": lambda y: omp(y, 4, 60.0)}, "W"),
        "fig6": fig6_data({"Alt. Proj.": lambda y: alternating_projection(y, 4, 60.0)}, "W"),
        "fig7": fig7_data({"Spatial smooth. + MDL": lambda y: ss_model_order(y)[0],
                           "Spatial smooth. + AIC": lambda y: ss_model_order(y)[1]}, "W"),
    }

    # Save
    with open(path, "w") as f:
        json.dump(data, f)
    return data


def dnn_doa(model, K):
    # Outputs are DOA / training half FOV
    return lambda y: dnn(model, y)[1][K - 1] * model.half_fov


def dnn_count(model):
    return lambda y: dnn(model, y)[0].argmax(1) + 1


def compute_models(models):
    # Every model in every figure
    fig2, fig3, fig6, fig7 = {}, {}, {}, {}
    for name, m in models.items():
        fig2[f"DNN {name}"] = dnn_doa(m["model"], 2)
        fig3[f"DNN {name}"] = dnn_doa(m["model"], 4)
        fig6[f"DNN {name}"] = dnn_doa(m["model"], 4)
        fig7[f"DNN {name}"] = dnn_count(m["model"])
    return {"fig2": fig2_data(fig2), "fig3": fig3_data(fig3, "A"), "fig6": fig6_data(fig6, "A"),
            "fig7": fig7_data(fig7, "A")}


def compute_models_wide(models):
    # Every model in Figs. 3, 6, 7 on scenario W
    fig3, fig6, fig7 = {}, {}, {}
    for name, m in models.items():
        fig3[f"DNN {name}"] = dnn_doa(m["model"], 4)
        fig6[f"DNN {name}"] = dnn_doa(m["model"], 4)
        fig7[f"DNN {name}"] = dnn_count(m["model"])
    return {"fig3": fig3_data(fig3, "W"), "fig6": fig6_data(fig6, "W"), "fig7": fig7_data(fig7, "W")}


def plot_curves(res, title, ylabel="RMSE [deg.]"):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, values in res.items():
        ax.plot(PAPER_SNRS, values, ls="--" if label.startswith("DNN") else "-", lw=1.6, label=label)
    ax.set(title=title, xlabel="SNR [dB]", ylabel=ylabel, xlim=(0, 40))
    ax.grid(alpha=0.35)
    ax.legend(fontsize=8)
    return ax


def plot_fig2(baselines, models):
    plot_curves(baselines["fig2"] | models["fig2"], "Fig. 2: two sources, FOV 20 deg, equal gains")
    plt.show()


def plot_fig3(baselines, models, fov):
    ax = plot_curves(baselines["fig3"] | models["fig3"], f"Fig. 3: four sources, FOV {fov} deg")
    ax.set_ylim(0, 4)
    plt.show()


def plot_fig6(baselines, models, fov):
    plot_curves(baselines["fig6"] | models["fig6"], f"Fig. 6: four sources, FOV {fov} deg, with impairments")
    plt.show()


def plot_fig7(baselines, models, fov):
    plot_curves(baselines["fig7"] | models["fig7"], f"Fig. 7: number of sources estimation, FOV {fov} deg",
                ylabel="Probability of correct number of sources")
    plt.show()
