"""Pre-registered analysis: results/final/*.json -> results/summary.{json,md}, results/accuracy.png."""
import json
from pathlib import Path

import numpy as np
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MARGIN = 1.0          # equivalence margin in percentage points (pre-registered)
ALPHA = 0.05
PAIRS = [(f + "_muon", f) for f in ("wht", "quat", "logmix", "maxplus", "dense")]   # confirmatory family (Holm over 5), Muon arm first
EXPLORATORY = [("wht", "dense"), ("quat", "dense"), ("logmix", "dense"), ("maxplus", "dense"), ("wht_muon", "dense_muon"), ("quat_muon", "dense_muon"), ("logmix_muon", "dense_muon"), ("maxplus_muon", "dense_muon")]
BASE = "baseline"


def load(arm, key="acc"):
    return np.array([json.loads(p.read_text())[key] for p in sorted((RES / "final").glob(f"{arm}_seed*.json"))])


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def compare(a, b):
    """a = treatment, b = baseline; difference in accuracy points (a - b), Welch."""
    na, nb = len(a), len(b)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = a.mean() - b.mean()
    se = np.sqrt(va / na + vb / nb)
    df = se**4 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
    tcrit = stats.t.ppf(1 - ALPHA / 2, df)
    sp = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    p = 2 * stats.t.sf(abs(diff / se), df)
    p_lo = stats.t.sf((diff + MARGIN) / se, df)       # H0: diff <= -margin
    p_hi = stats.t.cdf((diff - MARGIN) / se, df)      # H0: diff >= +margin
    return {"diff_pp": diff, "ci95": [diff - tcrit * se, diff + tcrit * se], "welch_t": diff / se, "df": df,
            "p_raw": p, "cohens_d": diff / sp, "p_tost": max(p_lo, p_hi),
            "equivalent_within_margin": bool(max(p_lo, p_hi) < ALPHA)}


def main():
    arms = sorted({p.name.split("_seed")[0] for p in (RES / "final").glob("*_seed*.json")})
    acc = {a: load(a) for a in arms}
    summary = {"margin_pp": MARGIN, "alpha": ALPHA, "arms": {}, "comparisons": {}}
    for a, x in acc.items():
        n = len(x)
        h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        secs = load(a, "train_seconds")
        summary["arms"][a] = {"n": n, "mean": x.mean(), "std": x.std(ddof=1), "ci95": [x.mean() - h, x.mean() + h],
                              "min": x.min(), "max": x.max(), "train_seconds_mean": secs.mean(),
                              "diverged": int(load(a, "diverged").sum())}
    comps = [f"{t}_vs_{b}" for t, b in PAIRS if t in acc and b in acc]
    res = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in PAIRS if t in acc and b in acc}
    adj = holm(np.array([res[c]["p_raw"] for c in comps])) if comps else []
    for c, p in zip(comps, adj):
        res[c]["p_holm"] = p
    summary["comparisons"] = res
    expl = {f"{t}_vs_{b}": compare(acc[t], acc[b]) for t, b in EXPLORATORY if t in acc and b in acc}
    summary["exploratory"] = expl

    # tuning summary
    tune = {}
    for a in arms:
        t = [json.loads(p.read_text()) for p in (RES / "tune").glob(f"{a}_trial*.json")]
        tune[a] = {"trials": len(t), "best_val": max(x["acc"] for x in t), "diverged": sum(x["diverged"] for x in t),
                   "median_val": float(np.median([x["acc"] for x in t]))}
    summary["tuning"] = tune
    (RES / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    lines = ["| Arm | n | Test acc. mean ± std (%) | 95% CI | Train s / run | Diverged | Tuning: best val / median val (12 trials) |", "|---|---|---|---|---|---|---|"]
    for a, s in summary["arms"].items():
        lines.append(f"| {a} | {s['n']} | {s['mean']:.2f} ± {s['std']:.2f} | [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}] | "
                     f"{s['train_seconds_mean']:.0f} | {s['diverged']} | {tune[a]['best_val']:.2f} / {tune[a]['median_val']:.2f} |")
    lines += ["", f"Treatment minus baseline (accuracy points; Welch; Holm over {len(comps)} comparisons; TOST margin ±{MARGIN} pp)", "",
              "| Arm | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (Holm) | p (TOST) | Equivalent? |", "|---|---|---|---|---|---|---|---|"]
    for c, r in res.items():
        lines.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | "
                     f"{r['p_raw']:.4f} | {r['p_holm']:.4f} | {r['p_tost']:.4f} | {'yes' if r['equivalent_within_margin'] else 'no'} |")
    lines += ["", "Exploratory comparisons (uncorrected; same columns except Holm)", "",
              "| Comparison | Δ (pp) | 95% CI | Cohen's d | p (raw) | p (TOST) | Equivalent? |", "|---|---|---|---|---|---|---|"]
    for c, r in expl.items():
        lines.append(f"| {c} | {r['diff_pp']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {r['cohens_d']:+.2f} | "
                     f"{r['p_raw']:.4f} | {r['p_tost']:.4f} | {'yes' if r['equivalent_within_margin'] else 'no'} |")
    (RES / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.boxplot([acc[a] for a in acc], tick_labels=list(acc))
    for i, a in enumerate(acc, 1):
        ax.scatter(np.full(len(acc[a]), i) + np.linspace(-.1, .1, len(acc[a])), acc[a], s=10, zorder=3)
    ax.set_ylabel("CIFAR-10 test accuracy (%)")
    fig.tight_layout(); fig.savefig(RES / "accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
