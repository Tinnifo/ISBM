"""Smoke test: the same mock run as forge_smoke_test.py, logged to MLflow instead of Forge.

A mock run, not an experiment, and nothing is trained. It logs exactly what the
Forge version logs, under the same names, so the two trackers can be compared
side by side:
  * a planted-cluster graph drawn with `generate_irm_graph` (toy data), shown
    as its adjacency matrix before and after sorting nodes by planted cluster;
  * a table of the planted cluster sizes;
  * a made-up curve `mock/loss` over 50 steps (a decaying exponential plus
    noise, fixed seed) so the line charts have something to draw.

It runs on this machine and writes to a local MLflow store (one SQLite file
plus an artifact folder): no account, no server and nothing billed.

    pip install mlflow                       # or: uv run --with mlflow ...
    python scripts/mlflow_smoke_test.py      # writes ./mlruns.db and ./mlartifacts/
    mlflow ui --backend-store-uri sqlite:///mlruns.db   # then open http://127.0.0.1:5000

To log to a shared MLflow server later, set MLFLOW_TRACKING_URI to its address.
"""

import argparse
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

EXPERIMENT = "isbm-research"  # same name as the Forge project
# MLflow sends usage telemetry by default; keep this run local.
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")


def adjacency_figure(X, z):
    """The adjacency matrix as drawn, and with nodes sorted by planted cluster."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import scienceplots  # noqa: F401  (must be imported before the style is used)

    blue = "#0b7bc2"
    sizes = np.bincount(z)
    rank = np.empty_like(sizes)
    rank[np.argsort(-sizes, kind="stable")] = np.arange(len(sizes))
    order = np.argsort(rank[z], kind="stable")  # largest cluster first
    edges = np.cumsum(np.sort(sizes)[::-1])[:-1]
    n = X.shape[0]

    with plt.style.context(["science", "no-latex"]):
        fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), constrained_layout=True,
                                 sharex=True, sharey=True)
        for ax, M, title, xlabel in (
            (axes[0], X, "As drawn", "Node (position)"),
            (axes[1], X[np.ix_(order, order)], "Sorted by planted cluster", "Node (sorted)"),
        ):
            ax.imshow(M, cmap="Greys", vmin=0, vmax=1, interpolation="nearest",
                      extent=(0, n, n, 0))
            ax.set_title(title, loc="left", fontsize=9)
            ax.set_xlabel(xlabel)
            ax.set_xticks([0, n // 2, n])
            ax.set_yticks([0, n // 2, n])
            ax.minorticks_off()
            ax.tick_params(direction="out", top=False, right=False)
        axes[0].set_ylabel("Node (position)")
        for e in edges:
            axes[1].axhline(e, color=blue, lw=0.6)
            axes[1].axvline(e, color=blue, lw=0.6)
    return fig


def main(n=100, steps=50, seed=0, alpha=2.0):
    import mlflow

    from isbm import generate_irm_graph

    t0 = time.perf_counter()
    root = Path.cwd()
    if "MLFLOW_TRACKING_URI" not in os.environ:
        mlflow.set_tracking_uri(f"sqlite:///{root / 'mlruns.db'}")
    if mlflow.get_experiment_by_name(EXPERIMENT) is None:
        mlflow.create_experiment(EXPERIMENT, artifact_location=(root / "mlartifacts").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    X, z = generate_irm_graph(N=n, alpha=alpha, seed=seed)
    sizes = np.bincount(z)

    with mlflow.start_run(
        run_name=f"smoke-local-N{n}-s{seed}",
        tags={
            "group": "smoke",
            "job_type": "mock",
            "smoke-test": "true",
            "mock": "true",
            "linear": "RES-23",
            "mlflow.note.content": "Mock run to compare MLflow with Forge. "
                                   "Toy planted graph; the loss curve is made up.",
        },
    ) as run:
        mlflow.log_params({
            "data": "generate_irm_graph (planted clusters, toy)",
            "n_nodes": n,
            "alpha_data": alpha,
            "seed": seed,
            "mock_steps": steps,
            "compute": "local",
        })

        # The same made-up curve as the Forge run: exp decay plus noise, fixed seed.
        rng = np.random.default_rng(seed)
        for step in range(1, steps + 1):
            mlflow.log_metric("mock/loss", float(np.exp(-step / 12) + 0.03 * rng.standard_normal()),
                              step=step)

        order = np.argsort(-sizes)
        mlflow.log_table(
            {"planted_cluster": [int(k) for k in order], "size": [int(sizes[k]) for k in order]},
            artifact_file="planted_clusters.json",
        )
        mlflow.log_figure(adjacency_figure(X, z), "adjacency.png")

        mlflow.log_metrics({
            "truth/n_clusters": int(len(sizes)),
            "data/edge_density": float(X.mean()),
            "time/wall_s": time.perf_counter() - t0,
            "mem/peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,  # KiB on Linux
        })
        print("MLflow run:", run.info.run_id, "experiment:", run.info.experiment_id)
        print("Tracking URI:", mlflow.get_tracking_uri())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    main(n=a.n, steps=a.steps, seed=a.seed)
