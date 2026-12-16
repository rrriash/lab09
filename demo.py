import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from functions import BOUNDS, MINIMA, cross_in_tray
from run import LABELS, experiment, save_results


def plot_results(data, output_dir):
    output_dir = Path(output_dir)
    image_dir = output_dir / "img"
    image_dir.mkdir(parents=True, exist_ok=True)
    methods = list(LABELS)
    colors = ["#2455a4", "#d47720", "#27855d"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for method, color in zip(methods, colors):
        history = np.array(data["methods"][method]["trace"]["history"])
        errors = np.maximum(np.abs(history - data["f_star"]), 1e-16)
        ax.semilogy(np.arange(1, len(history) + 1), errors,
                    label=LABELS[method], color=color, linewidth=1.5)
    k = len(data["methods"]["hybrid"]["trace"]["snapshots"][0])
    if k < data["max_nfe"]:
        ax.axvline(k, color="#535861", linestyle=":", linewidth=1.5,
                   label=f"Архив заполнен (NFE = {k})")
    ax.axhline(data["threshold"], color="#777777", linestyle="--", linewidth=1,
               label="Порог успеха")
    ax.set(xlabel="NFE", ylabel=r"$e = |f_{best} - f^*|$",
           title=f"Сходимость, seed = {data['seeds'][0]}", xlim=(1, max(2, data["max_nfe"])))
    ax.set_xscale("log")
    ax.grid(alpha=0.2)
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    fig.savefig(image_dir / "convergence.png", dpi=180)
    plt.close(fig)

    axis = np.linspace(BOUNDS[0][0], BOUNDS[0][1], 501)
    xx, yy = np.meshgrid(axis, axis)
    zz = cross_in_tray(np.stack((xx, yy), axis=-1))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), layout="constrained")
    for ax, method, color in zip(axes, methods, colors):
        ax.contour(xx, yy, zz, levels=20, colors="#b8b8b8", linewidths=0.5)
        trace = data["methods"][method]["trace"]
        trajectory = np.asarray(trace["trajectory"])
        final = np.asarray(trace["snapshots"][-1])
        ax.scatter(final[:, 0], final[:, 1], s=9, alpha=0.55, color=color,
                   label="Конечный архив" if method != "sa" else "Конечное состояние")
        ax.plot(trajectory[:, 1], trajectory[:, 2], "o-", color=color,
                markersize=2.4, linewidth=1, label="Лучшее решение")
        ax.scatter(*trajectory[0, 1:3], marker="s", s=35, color=color, label="Старт")
        ax.scatter(*trajectory[-1, 1:3], marker="*", s=130, color=color,
                   edgecolor="black", linewidth=0.4, label="Найденный минимум", zorder=5)
        ax.scatter(MINIMA[:, 0], MINIMA[:, 1], marker="x", s=35,
                   color="black", linewidth=1, label="Известные минимумы")
        ax.set(xlabel=r"$x_1$", ylabel=r"$x_2$", title=LABELS[method],
               xlim=BOUNDS[0], ylim=BOUNDS[1], aspect="equal")
        ax.legend(fontsize=7, loc="lower left")
    fig.savefig(image_dir / "contour.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    errors = [np.maximum([row["error"] for row in data["methods"][method]["rows"]],
                         1e-16) for method in methods]
    boxes = ax.boxplot(errors, tick_labels=[LABELS[m] for m in methods], patch_artist=True)
    for patch, color in zip(boxes["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    ax.set_yscale("log")
    ax.axhline(data["threshold"], color="#777777", linestyle="--",
               linewidth=1, label="Порог успеха")
    ax.set(ylabel=r"$e = |f(x) - f^*|$", title=f"Ошибки, {len(data['seeds'])} запусков")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(fontsize=9)
    fig.savefig(image_dir / "boxplot.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--func", choices=["cross_in_tray"], default="cross_in_tray")
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--max-nfe", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--reuse", action="store_true", help="Построить графики по сохранённым результатам")
    args = parser.parse_args()
    if not 1 <= args.max_nfe <= 10000:
        parser.error("--max-nfe должен быть от 1 до 10 000")
    results_path = args.output / "results.json"
    if args.reuse:
        data = json.loads(results_path.read_text(encoding="utf-8"))
        if (data["func"] != args.func or data["max_nfe"] != args.max_nfe
                or data["seeds"] != list(range(args.seed, args.seed + args.runs))):
            parser.error("Сохранённые результаты не соответствуют параметрам запуска")
    else:
        data = experiment(args.func, args.runs, args.seed, args.max_nfe)
        data["environment"]["matplotlib"] = matplotlib.__version__
        save_results(data, results_path)
    plot_results(data, args.output)


if __name__ == "__main__":
    main()
