"""Smoke test: one tiny CPU job on Modal that logs to Forge (hosted Weights & Biases).

A mock run, not an experiment, and nothing is trained. It checks the plumbing:
Modal builds an image and starts a container, the isbm package imports there,
the container can reach the Forge hosts, and metrics, a table and a figure
arrive in Forge under entity `metagenomic`, project `isbm-research`.

What it logs:
  * a planted-cluster graph drawn with `generate_irm_graph` (toy data), shown
    as its adjacency matrix before and after sorting nodes by planted cluster;
  * a table of the planted cluster sizes;
  * a made-up curve `mock/loss` over 50 steps (a decaying exponential plus
    noise, fixed seed) so the line charts have something to draw.

Run from the repository root:

    pip install 'modal[api-proxy-support]'        # plain `modal` outside a proxy
    modal run scripts/forge_smoke_test.py

The job reads the Modal secret `wandb-secret`, which must exist and hold
`WANDB_API_KEY` (create it at https://modal.com/secrets). An empty key makes
wandb run offline. The key never goes into this file or the repository.
"""

import os
from pathlib import Path

import modal

ENTITY = "metagenomic"
PROJECT = "isbm-research"
SECRET_NAME = "wandb-secret"
# wandb >= 0.31 talks to api.forge.coreweave.com by default.
HOSTS = ("api.forge.coreweave.com", "forge.coreweave.com", "api.wandb.ai")

app = modal.App("isbm-forge-smoke")

image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "numpy", "scipy", "scikit-learn", "matplotlib", "SciencePlots", "wandb"
)
if modal.is_local():
    # Ship the package from this checkout; /root is on the container's import path.
    image = image.add_local_dir(
        Path(__file__).resolve().parent.parent / "src" / "isbm", remote_path="/root/isbm"
    )

# Defined the same way locally and in the container: a Modal object behind a
# condition that differs between the two breaks container start-up.
secrets = [modal.Secret.from_name(SECRET_NAME)]


def _reachable(host, timeout=10):
    """HTTP status of https://host/, or the error class when nothing answered."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"https://{host}/", timeout=timeout) as r:
            return f"HTTP {r.status}"
    except urllib.error.HTTPError as e:  # an HTTP error still means the host answered
        return f"HTTP {e.code}"
    except Exception as e:  # noqa: BLE001 - report whatever went wrong
        return f"no answer ({type(e).__name__})"


def _adjacency_figure(X, z, path):
    """The adjacency matrix as drawn, and with nodes sorted by planted cluster."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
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
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)


@app.function(image=image, secrets=secrets, cpu=1.0, memory=1024, timeout=300)
def smoke(n: int = 100, steps: int = 50, seed: int = 0, alpha: float = 2.0) -> dict:
    import resource
    import time

    import numpy as np
    import wandb

    from isbm import generate_irm_graph

    t0 = time.perf_counter()
    online = bool(os.environ.get("WANDB_API_KEY"))
    hosts = {h: _reachable(h) for h in HOSTS}

    X, z = generate_irm_graph(N=n, alpha=alpha, seed=seed)
    sizes = np.bincount(z)

    run = wandb.init(
        entity=ENTITY,
        project=PROJECT,
        name=f"smoke-modal-N{n}-s{seed}",
        group="smoke",
        job_type="mock",
        tags=["smoke-test", "mock", "modal", "RES-23"],
        notes="Mock run to check Modal and Forge. Toy planted graph; the loss curve is made up.",
        mode="online" if online else "offline",
        dir="/tmp",
        config={
            "data": "generate_irm_graph (planted clusters, toy)",
            "n_nodes": n,
            "alpha_data": alpha,
            "seed": seed,
            "mock_steps": steps,
            "compute": "modal cpu=1 memory=1024MiB",
        },
    )

    # A made-up curve so the charts have a line: exp decay plus noise, fixed seed.
    rng = np.random.default_rng(seed)
    for step in range(1, steps + 1):
        run.log({"mock/loss": float(np.exp(-step / 12) + 0.03 * rng.standard_normal())},
                step=step)

    table = wandb.Table(columns=["planted_cluster", "size"])
    for k in np.argsort(-sizes):
        table.add_data(int(k), int(sizes[k]))

    fig_path = "/tmp/smoke_adjacency.png"
    _adjacency_figure(X, z, fig_path)
    run.log({
        "planted_clusters": table,
        "adjacency": wandb.Image(
            fig_path,
            caption="Black = link. Right: nodes sorted by planted cluster (largest first); "
                    "blue lines are the cluster borders.",
        ),
    }, step=steps)

    summary = {
        "truth/n_clusters": int(len(sizes)),
        "data/edge_density": float(X.mean()),
        "time/wall_s": time.perf_counter() - t0,
        "mem/peak_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2,  # KiB on Linux
    }
    run.summary.update(summary)
    url = run.url if online else None
    run.finish()

    return {
        "online": online,
        "run_url": url,
        "wandb_version": wandb.__version__,
        "hosts": hosts,
        "summary": summary,
        "figure_png": Path(fig_path).read_bytes(),
    }


@app.local_entrypoint()
def main(n: int = 100, steps: int = 50, seed: int = 0, out: str = "smoke_out"):
    import json

    result = smoke.remote(n=n, steps=steps, seed=seed)
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smoke_adjacency.png").write_bytes(result.pop("figure_png"))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    print("Forge run:", result["run_url"] or "none (offline: no WANDB_API_KEY in the container)")
