import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from functions import get_function
from optimizer import optimize, optimize_acor, optimize_sa


METHODS = {"hybrid": optimize, "acor": optimize_acor, "sa": optimize_sa}
LABELS = {"hybrid": "ACO_R + SA", "acor": "ACO_R", "sa": "SA"}
THRESHOLD = 1e-4


def run_once(method, func_name, seed, max_nfe):
    f, bounds, f_star = get_function(func_name)
    start = perf_counter()
    result = METHODS[method](f, bounds, max_nfe=max_nfe, seed=seed)
    elapsed = perf_counter() - start
    row = dict(seed=seed, x=result["x"].tolist(), f=result["f"],
               error=abs(result["f"] - f_star), time=elapsed, nfe=result["nfe"])
    return row, result


def summarize(rows):
    errors = np.array([row["error"] for row in rows])
    values = np.array([row["f"] for row in rows])
    return dict(best_f=float(values.min()), median_f=float(np.median(values)),
                worst_f=float(values.max()),
                mean_error=float(errors.mean()), median_error=float(np.median(errors)),
                median_lg_error=float(np.median(np.log10(np.maximum(errors, 1e-16)))),
                success_rate=float(np.mean(errors <= THRESHOLD)),
                above_threshold_rate=float(np.mean(errors > THRESHOLD)),
                mean_time=float(np.mean([row["time"] for row in rows])),
                mean_nfe=float(np.mean([row["nfe"] for row in rows])))


def experiment(func_name="cross_in_tray", runs=30, seed=1, max_nfe=10000):
    if runs < 1:
        raise ValueError("runs должен быть положительным")
    data = dict(func=func_name, max_nfe=max_nfe, seeds=list(range(seed, seed + runs)),
                threshold=THRESHOLD, f_star=get_function(func_name)[2],
                environment=dict(python=sys.version.split()[0], os=platform.platform(),
                                 processor=platform.processor(), numpy=np.__version__),
                methods={})
    for method in METHODS:
        rows = []
        first_result = None
        for run_seed in data["seeds"]:
            row, result = run_once(method, func_name, run_seed, max_nfe)
            rows.append(row)
            if first_result is None:
                first_result = result
        data["methods"][method] = dict(
            rows=rows, summary=summarize(rows),
            trace={key: first_result[key] for key in
                   ("history", "switches", "snapshots", "trajectory")})
        print(LABELS[method], json.dumps(data["methods"][method]["summary"], ensure_ascii=False))
    return data


def save_results(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                               default=lambda value: value.tolist()), encoding="utf-8")


def print_row(row):
    print(f"seed = {row['seed']}")
    print(f"x* = ({row['x'][0]:.12f}, {row['x'][1]:.12f})")
    print(f"f(x*) = {row['f']:.15f}")
    print(f"error = {row['error']:.8e}")
    print(f"NFE = {row['nfe']}")
    print(f"time = {row['time']:.6f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--func", choices=["cross_in_tray"], default="cross_in_tray")
    parser.add_argument("--method", choices=list(METHODS), default="hybrid")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--max-nfe", type=int, default=10000)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs должен быть положительным")
    if not 1 <= args.max_nfe <= 10000:
        parser.error("--max-nfe должен быть от 1 до 10 000")
    rows = []
    for seed in range(args.seed, args.seed + args.runs):
        row, _ = run_once(args.method, args.func, seed, args.max_nfe)
        rows.append(row)
        print_row(row)
    if len(rows) > 1:
        print(json.dumps(summarize(rows), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
