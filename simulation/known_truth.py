"""Known-truth simulation: a league whose true player values are set in advance.

No one knows a real player's true value, so no real-data test can say how much of a rating belongs to his teammates.
This script plants the values, simulates the games, runs each method blind on the simulated margins and compares
every rating with the value that was planted.

1. Lineups: the real stints of 2020-21 to 2023-24 in `data/stints/` (players, possessions, home court, score).
2. Planted values, per player and side (offense, defense), for each season S:
       value = base + z + e_S
   base: the player's real 4-year RAPM (2020-21 to 2023-24, possessions weighted .7 per season back, ridge 3,000);
   z ~ N(0, 1.5 / sqrt 2), the same in every season; e_S ~ N(0, .75 / sqrt 2), new each season.
   Net SDs: 1.5 for the lasting part, .75 for the season part.
3. Margins: each row's margin = offense five's offense values - defense five's defense values + context (home court,
   lead, lead in the fourth quarter; real 2023-24 coefficients) + noise N(0, kappa / possessions), with kappa (the
   variance of one possession's margin) from the real 2023-24 fit.
4. Methods, run on the simulated margins only, for 2023-24:
   - Par ± (held out; priors from the simulated 2020-21 to 2022-23)
   - HAPM one-year (Par ± shrunk toward the center; the other seasons' published Par ± set the center)
   - PI RAPM (one joint fit with the same priors, nobody held out)
   - RAPM 1-, 2-, 3- and 4-year (seasons n-k+1 to n, possessions x .7 per season back, ridge 3,000)
5. Scoring, for regulars (1,000+ possessions):
   - Credit split: rating = a x his own planted value + b x his teammates' planted average + constant.
     b / a = how many points of rating a 1-point edge in his teammates is worth, against a 1-point edge in himself.
     0 means teammates do not move his rating; lower is better.
   - RMSE: distance from the planted value (errors centered in each replicate, because the methods differ in level).
   Each replicate draws new planted values and new noise; results are averaged over replicates.

Two-season and time-decay HAPM need earlier seasons than `data/stints/` holds, so this script leaves them out.

Run from the repository root:
    python simulation/known_truth.py                  # 8 replicates, 4 at a time
    python simulation/known_truth.py --reps 48 --workers 8
Each replicate takes about 3 minutes on one core. Results: simulation/results/ (one CSV per replicate, and
summary.md). Finished replicates are kept and skipped on the next run.
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import held_out_estimation as H

H.DATA = ROOT / "data"
OUT = Path(__file__).resolve().parent / "results"
YEARS = [2021, 2022, 2023, 2024]  # season end years: 2020-21 to 2023-24
TARGET = 2024
Z_SD, E_SD = 1.5, 0.75  # net SDs of the lasting and the season part (each side gets SD / sqrt 2)
DECAY = 0.7  # possessions weight per season back, for the base values and k-year RAPM
SEED = 20261214
REGULAR = 1000
METHODS = {
    "par": "Par ±",
    "hapm1": "HAPM one-year",
    "joint": "PI RAPM",
    "rapm1": "RAPM 1-year",
    "rapm2": "RAPM 2-year",
    "rapm3": "RAPM 3-year",
    "rapm4": "RAPM 4-year",
}

W = {}  # the world: real lineups and the real fit's context and noise, built once per process


def build_world():
    real = {y: H.load_rows(y) for y in YEARS}
    players = H.players_in(*real.values())
    G, XwT = {}, {}
    for y, rows in real.items():  # the design does not change between replicates, only the margins
        X = H.design(rows, players)
        Xw = X.multiply(rows["w"][:, None]).tocsr()
        G[y] = (X.T @ Xw).toarray()
        XwT[y] = Xw.T.tocsr()
    W.update(real=real, players=players, G=G, XwT=XwT)
    base = rapm(TARGET, 4, {y: XwT[y] @ real[y]["y"] for y in YEARS})
    p = len(players)
    W["base_o"], W["base_d"] = base[:p], base[p : 2 * p]
    S = H.season_prior(TARGET)
    W["kappa"] = H.fit_kappa(S)
    Gh, rh, _ = S["history"]
    theta, _ = H.pi_rapm(S["G"], S["r"], W["kappa"], S["precision"], H.prior_means(S, Gh, rh))
    W["context"] = theta[-3:]
    W["par_real"] = H.load_par()
    W["load_rows"] = H.load_rows


def rapm(year, k, r):
    """k-year RAPM ending in `year`: offense coefficients, then defense, then context, on the world's player index."""
    seasons = [y for y in YEARS if year - k < y <= year]
    G = sum(DECAY ** (year - y) * W["G"][y] for y in seasons)
    rr = sum(DECAY ** (year - y) * r[y] for y in seasons)
    return H.ridge(G, rr, H.LAM)


def simulate(rows, value_o, value_d, rng):
    players = W["players"]
    o = np.searchsorted(players, rows["off"])
    d = np.searchsorted(players, rows["dfn"])
    expected = value_o[o].sum(axis=1) - value_d[d].sum(axis=1) + rows["ctx"] @ W["context"]
    noise = rng.normal(0, 1, len(expected)) * np.sqrt(W["kappa"] / rows["w"])
    return dict(rows, y=expected + noise)


def teammates_average(rows, pid, values):
    """Possession-weighted average, over his rows, of his four teammates' planted values."""
    players = W["players"]
    on_o = (rows["off"] == pid).any(axis=1)
    on_d = (rows["dfn"] == pid).any(axis=1)
    fives = np.r_[rows["off"][on_o], rows["dfn"][on_d]]
    w = np.r_[rows["w"][on_o], rows["w"][on_d]]
    v = values[np.searchsorted(players, fives)]
    own = values[np.searchsorted(players, pid)]
    return float(w @ ((v.sum(axis=1) - own) / 4) / w.sum())


def replicate(rep):
    if not W:
        build_world()
    players, p = W["players"], len(W["players"])
    rng = np.random.default_rng(SEED + rep)
    z_o = rng.normal(0, Z_SD / np.sqrt(2), p)
    z_d = rng.normal(0, Z_SD / np.sqrt(2), p)
    truth = {}
    for y in YEARS:
        e_o = rng.normal(0, E_SD / np.sqrt(2), p)
        e_d = rng.normal(0, E_SD / np.sqrt(2), p)
        truth[y] = (W["base_o"] + z_o + e_o, W["base_d"] + z_d + e_d)
    sim = {y: simulate(W["real"][y], *truth[y], rng) for y in YEARS}

    H.load_rows = lambda year: sim[year]  # every method below sees the simulated margins only
    try:
        table, S, kappa = H.par_season(TARGET)
        q = len(S["players"])
        Gh, rh, _ = S["history"]
        joint, _ = H.pi_rapm(S["G"], S["r"], kappa, S["precision"], H.prior_means(S, Gh, rh))
        joint = pd.Series(joint[:q] + joint[q : 2 * q], index=S["players"])
        r = {y: W["XwT"][y] @ sim[y]["y"] for y in YEARS}
        windows = {k: rapm(TARGET, k, r) for k in (1, 2, 3, 4)}
    finally:
        H.load_rows = W["load_rows"]

    # HAPM: the simulated Par ± in place of the target season; the other seasons' published Par ± set the center
    s = table[["poss_o", "poss_d", "par_o", "par_d", "par", "se"]].reset_index()
    s["season"], s["year"] = H.season_label(TARGET), TARGET
    s["poss"] = (s.poss_o + s.poss_d) / 2
    other = W["par_real"][W["par_real"].year != TARGET]
    shrunk = H.one_season(pd.concat([other, s], ignore_index=True), TARGET)

    value_o, value_d = truth[TARGET]
    net = value_o + value_d
    out = []
    for pid, row in table.iterrows():
        i = np.searchsorted(players, pid)
        h = shrunk.loc[pid]
        record = {
            "rep": rep,
            "pid": pid,
            "poss": (row.poss_o + row.poss_d) / 2,
            "truth": net[i],
            "teammates_truth": teammates_average(sim[TARGET], pid, net),
            "par": row.par,
            "se": row.se,
            "hapm1": h.center + h.B * (row.par - h.center),
            "joint": joint[pid],
        }
        for k, v in windows.items():
            record[f"rapm{k}"] = v[i] + v[p + i]
        out.append(record)
    pd.DataFrame(out).to_csv(OUT / f"rep_{rep:03d}.csv", index=False)
    return rep


def ols(y, *cols):
    X = np.column_stack([np.ones(len(y)), *cols])
    return np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]


def mean_se(v, fmt="{:.2f}"):
    v = np.asarray(v, float)
    if len(v) < 2:
        return fmt.format(v.mean())
    return f"{fmt.format(v.mean())} ({v.std(ddof=1) / np.sqrt(len(v)):.2f})"


def summarize():
    files = sorted(OUT.glob("rep_*.csv"))
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    split = {m: [] for m in METHODS}
    rmse = {m: [] for m in METHODS}
    for _, g in P.groupby("rep"):
        regular = (g.poss >= REGULAR).to_numpy()
        reg = g[regular]
        for m in METHODS:
            a, b = ols(reg[m], reg.truth, reg.teammates_truth)[1:]
            split[m].append(b / a)
            err = (g[m] - g.truth).to_numpy()
            err = err - np.average(err, weights=g.poss)
            rmse[m].append(np.sqrt(np.mean(err[regular] ** 2)))
    lines = [
        f"Known-truth simulation, 2023-24: {len(files)} replicates, regulars ({REGULAR:,}+ possessions).",
        "",
        "| Method | Teammate credit per point of own credit, b / a (lower is better) | RMSE vs planted value |",
        "|---|---|---|",
    ]
    for m in sorted(METHODS, key=lambda m: np.mean(split[m])):
        lines.append(f"| {METHODS[m]} | {mean_se(split[m])} | {mean_se(rmse[m])} |")
    gap = np.array(split["hapm1"]) - np.array(split["rapm1"])
    lines += [
        "",
        f"HAPM one-year minus RAPM 1-year, b / a, same replicates: {mean_se(gap, '{:+.2f}')}.",
        "In parentheses: standard error of the mean over replicates.",
    ]
    text = "\n".join(lines)
    (OUT / "summary.md").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reps", type=int, default=8, help="number of replicates (default 8)")
    ap.add_argument("--workers", type=int, default=4, help="replicates run at once (default 4)")
    ap.add_argument("--summary", action="store_true", help="only summarize the replicates already in results/")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not args.summary:
        todo = [r for r in range(args.reps) if not (OUT / f"rep_{r:03d}.csv").exists()]
        print(f"{len(todo)} replicates to run, {args.workers} at a time", flush=True)
        if args.workers > 1 and len(todo) > 1:
            with ProcessPoolExecutor(args.workers) as pool:
                for rep in pool.map(replicate, todo):
                    print(f"replicate {rep} done", flush=True)
        else:
            for rep in todo:
                replicate(rep)
                print(f"replicate {rep} done", flush=True)
    summarize()


if __name__ == "__main__":
    main()
