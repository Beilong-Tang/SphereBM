"""Table 1: vMF mixtures on S^5, S^10, S^20; approximate DSM, SSM and SphereBM; 100k steps, 5 seeds (45 runs).

Run from toy/ (see the README for the environment):
    python scripts/run_table1.py --gpus 0 1 2 3 --per-gpu 4      # train + evaluate; finished runs are skipped
    python scripts/run_table1.py --collect                       # print the table
Each run writes results/sn_vmf/<overrides>/<seed>/run.log, whose last line "test/logp" is the model likelihood.
"""
import argparse
import glob
import itertools
import os
import queue
import re
import subprocess
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METHODS = {  # Table 1 row -> hydra overrides
    "Approx. DSM": ["model=rsgm"],                 # geodesic random walk; Varadhan / six-term heat kernel target
    "SSM": ["loss=ssm", "model=rsgm"],             # geodesic random walk; no target
    "SphereBM": ["model=exact_rsgm"],              # exact one-step sample and exact conditional score
}


def run_dir(root, method, n):
    """Hydra's override_dirname: sorted overrides without experiment and seed."""
    return os.path.join(root, "sn_vmf", ",".join(sorted([*METHODS[method], f"manifold.dim={n}"])))


def test_logp(log):
    v = re.findall(r"test/logp = (-?[\d.]+)", open(log).read()) if os.path.exists(log) else []
    return float(v[-1]) if v else None


def train(a):
    q = queue.Queue()
    for s, n, m in itertools.product(a.seeds, a.dims, a.methods):
        if test_logp(os.path.join(run_dir(a.results, m, n), str(s), "run.log")) is None:
            q.put((m, n, s))
    print(f"{q.qsize()} runs to do", flush=True)
    logs = os.path.join(a.results, "_stdout")
    os.makedirs(logs, exist_ok=True)
    failed = []

    def worker(gpu):
        while True:
            try:
                m, n, s = q.get_nowait()
            except queue.Empty:
                return
            cmd = ["python", "main.py", "experiment=sn_vmf", f"manifold.dim={n}", *METHODS[m], f"seed={s}",
                   f"paths.experiments={os.path.relpath(a.results, ROOT)}", *a.extra]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=ROOT, GEOMSTATS_BACKEND="jax",
                       XLA_PYTHON_CLIENT_PREALLOCATE="false")
            tag, t0 = f"{m.replace(' ', '')}_S{n}_seed{s}", time.time()
            with open(os.path.join(logs, tag + ".out"), "w") as f:
                rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
            if rc:
                failed.append(tag)
            print(f"[gpu {gpu}] {tag} rc={rc} {(time.time() - t0) / 60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(g,)) for g in a.gpus for _ in range(a.per_gpu)]
    for t in threads:
        t.start()
        time.sleep(5)       # stagger start-up; the first SphereBM run per dimension also builds ./cache tables
    for t in threads:
        t.join()
    if failed:
        raise SystemExit(f"failed: {failed}, see {logs}")


def collect(a):
    """KL(data || model) = E_data[log p_data] (exact density, 400k samples) - test/logp; mean +- std over seeds."""
    import numpy as np
    import jax
    from geomstats.geometry.hypersphere import Hypersphere
    import score_sde.models  # noqa: F401  (import order avoids a circular import)
    from riemannian_score_sde.datasets import vMFMixtureND

    H = {}
    for n in a.dims:
        ds = vMFMixtureND([400_000], jax.random.PRNGKey(123), Hypersphere(n))
        H[n] = float(ds.log_prob(next(ds)[0]).mean())
    print("| Method | " + " | ".join(f"S^{n}" for n in a.dims) + " |\n|---|" + "---|" * len(a.dims))
    for m in a.methods:
        cells = []
        for n in a.dims:
            lps = [test_logp(f) for f in sorted(glob.glob(os.path.join(run_dir(a.results, m, n), "*", "run.log")))]
            kl = H[n] - np.array([v for v in lps if v is not None])
            cells.append(f"{kl.mean():.3f} ± {kl.std():.3f} [{len(kl)}]" if len(kl) else "–")
        print(f"| {m} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", action="store_true")
    p.add_argument("--gpus", nargs="+", type=int, default=[0])
    p.add_argument("--per-gpu", type=int, default=4, help="concurrent runs per GPU")
    p.add_argument("--dims", nargs="+", type=int, default=[5, 10, 20])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    p.add_argument("--results", default=os.path.join(ROOT, "results"))
    p.add_argument("--extra", nargs="*", default=[], help="extra hydra overrides, e.g. steps=300000 (changes the run "
                                                          "directory, so use a separate --results)")
    a = p.parse_args()
    a.results = os.path.abspath(a.results)
    collect(a) if a.collect else train(a)
