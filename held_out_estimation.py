# %% [markdown]
# # Held-out estimation, Par ± and HAPM
#
# A reference implementation of held-out estimation, Par ± and HAPM, as described in "Stabilization of NBA
# Plus-Minus Metrics and the Introduction of Three Context-Adjusted Alternatives" (Awoyemi, LUMA Basketball Research,
# 2026). Section numbers below refer to that paper. It rebuilds 1- to 4-year RAPM, Par ± and its standard error for
# 2023-24 from the stints in `data/stints/`, and HAPM for every season 1997-98 to 2025-26 from `data/par.csv`.
#
# All values are points per 100 possessions. Defense is positive when good.

# %%
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as sla
import scipy.sparse as sp

DATA = Path("data")

# Rows (data/README.md)
MIN_POSS = 0.3
MIN_SECONDS = 15
MARGIN_CAP = 40
LATE_START = 2160  # elapsed seconds when the fourth quarter starts

# RAPM (Appendix D, Table "RAPM (1-year) settings")
LAM = 3000.0
FREE = 1e-6  # precision on the context columns: effectively unpenalized
RAPM_DECAY = 0.7  # k-year RAPM: weight per season back

# PI RAPM prior (Appendix D, Table "PI RAPM settings")
PRIOR_SEASONS = 3
PRIOR_DECAY = 0.3  # weights 1, .3 and .09 from the most recent season back
SPREAD_SCALE = 0.8  # prior SD = 80% of the fitted spread
KAPPA_START = 16500.0

# Who gets a Par ± (possessions in the season)
MIN_OFF_POSS = 125
MIN_SIDE_POSS = 25

# HAPM (Section 8.3)
CENTER_MIN_POSS = 200
CENTER_BINS = 50
CENTER_FIRST = 2011  # 2010-11: seasons from here on fit their center on these seasons only
TAU2_FLOOR = 0.25
TWO_YEAR_DECAY = 0.5
TIME_DECAY = 2 ** (-1 / 1.5)  # half-life of 1.5 seasons: .63 per season back
# Games per team in shortened seasons (2019-20: 1,059 games over 30 teams, 70.6 each)
SEASON_GAMES = {1999: 50, 2012: 66, 2020: 1059 / 15, 2021: 72}


def season_label(year):
    return f"{year - 1}-{year % 100:02d}"


# %% [markdown]
# ## 1. Stints to rows
#
# Each stint gives two rows, one per offense. The target is the offense's points per 100 possessions above the
# league average; the weight is its possessions. Context: home court, the offense's lead when the stint starts, and
# that lead again in the fourth quarter and overtime.


# %%
def load_rows(year):
    s = pd.read_csv(DATA / "stints" / f"{season_label(year)}.csv.gz")
    home = s[[f"home_{i}" for i in range(1, 6)]].to_numpy()
    away = s[[f"away_{i}" for i in range(1, 6)]].to_numpy()
    n = len(s)

    points = np.r_[s.home_points, s.away_points].astype(float)
    w = np.r_[s.home_poss, s.away_poss]
    seconds = np.r_[s.seconds, s.seconds]
    lead = np.clip(np.r_[s.margin_start, -s.margin_start], -MARGIN_CAP, MARGIN_CAP)
    late = np.r_[s.elapsed_start, s.elapsed_start] >= LATE_START
    home_sign = np.r_[np.ones(n), -np.ones(n)]

    # League points per possession, before the short rows are dropped
    b = points[w > 0].sum() / w[w > 0].sum()
    keep = (w >= MIN_POSS) & (seconds >= MIN_SECONDS)
    return {
        "off": np.r_[home, away][keep],
        "dfn": np.r_[away, home][keep],
        "ctx": np.column_stack([home_sign, lead, lead * late])[keep],
        "y": 100 * (points[keep] - b * w[keep]) / w[keep],
        "w": w[keep],
    }


def players_in(*row_sets):
    return np.unique(np.concatenate([np.r_[r["off"].ravel(), r["dfn"].ravel()] for r in row_sets]))


def design(rows, players):
    """X: +1 in the offense five's O columns, -1 in the defense five's D columns, then the 3 context columns."""
    q = len(players)
    n = len(rows["y"])
    o = np.searchsorted(players, rows["off"])
    d = np.searchsorted(players, rows["dfn"])
    ctx_cols = np.tile(2 * q + np.arange(3), (n, 1))
    cols = np.hstack([o, q + d, ctx_cols])
    vals = np.hstack([np.ones((n, 5)), -np.ones((n, 5)), rows["ctx"]])
    return sp.csr_matrix((vals.ravel(), (np.repeat(np.arange(n), 13), cols.ravel())), shape=(n, 2 * q + 3))


def normal_equations(X, w, y):
    Xw = X.multiply(w[:, None]).tocsr()
    return (X.T @ Xw).toarray(), Xw.T @ y


# %% [markdown]
# ## 2. RAPM
#
# Each player's effect on team point margin per 100 possessions, estimated jointly for all players by ridge
# regression on the window's stints, with no prior. Ridge λ = 3,000 possessions on the player coefficients. The
# k-year version fits seasons n-k+1 to n together, each season back weighted .7.


# %%
def ridge(G, r, lam):
    penalty = np.full(len(r), lam)
    penalty[-3:] = FREE
    return sla.solve(G + np.diag(penalty), r, assume_a="pos")


def rapm(year, k):
    """O and D of every player in the window (DataFrame indexed by player id)."""
    seasons = {back: load_rows(year - back) for back in range(k)}
    players = players_in(*seasons.values())
    G, r = 0.0, 0.0
    for back, rows in seasons.items():
        Gs, rs = normal_equations(design(rows, players), rows["w"], rows["y"])
        G = G + RAPM_DECAY**back * Gs
        r = r + RAPM_DECAY**back * rs
    theta = ridge(G, r, LAM)
    q = len(players)
    return pd.DataFrame({"O": theta[:q], "D": theta[q : 2 * q]}, index=players)


# %% [markdown]
# ## 3. The prior for the other nine (PI RAPM, step one)
#
# PI RAPM (prior-informed RAPM) is RAPM with each player's coefficient pulled toward a prior from his three previous
# seasons. Step one sets that prior. Each player's rating comes from one ridge regression (λ = 3,000) on the stints of
# the three previous seasons, with possessions weighted 1, .3 and .09 from the most recent season back. That rating is
# multiplied by a factor that rises with his possessions in those seasons, from 0 for a player with none, and a
# playing-time term that also rises with those possessions is added. A player with no earlier seasons gets the
# playing-time term alone, about -2.9 per 100. The prior spread is narrower for players with more possessions in the
# three previous seasons, mostly on defense; on offense it levels off after a few hundred possessions.
#
# For one side (offense or defense), with n = his weighted offensive possessions in the three previous seasons:
#
#     mean = cmax · n / (n + k) · rating + c0 + c1 · log(1 + n)
#     SD²  = 0.8² · (δ² + v · k2 / (n + k2))
#
# The factor cmax · n / (n + k) can exceed 1: it is fitted to how well the three-season rating, which the ridge
# regression shrinks toward 0, predicts his Par ± (section 5). The constants c0, c1, cmax, k, δ², v and k2 are
# fitted out of sample, separately for offense and defense: each season from 2013-14 to 2025-26 uses a fit on the
# other twelve, and every other season uses the fit on all thirteen. They are stored in `data/prior_constants.json`;
# the fitting code is not part of this repository.


# %%
def load_prior_constants(year):
    constants = json.loads((DATA / "prior_constants.json").read_text())
    return constants.get(str(year), constants["all"])


def history_rows(year):
    """(weight, rows) for each of the three previous seasons with a stint file (1997-98 has none)."""
    seasons = []
    for back in range(1, PRIOR_SEASONS + 1):
        if (DATA / "stints" / f"{season_label(year - back)}.csv.gz").exists():
            seasons.append((PRIOR_DECAY ** (back - 1), load_rows(year - back)))
    return seasons


def history(seasons, players):
    """Weighted normal equations of the previous seasons, and each player's weighted offensive possessions n."""
    size = 2 * len(players) + 3
    G, r = np.zeros((size, size)), np.zeros(size)
    n = np.zeros(len(players))
    parts = []
    for weight, rows in seasons:
        X = design(rows, players)
        Gs, rs = normal_equations(X, rows["w"], rows["y"])
        G += weight * Gs
        r += weight * rs
        np.add.at(n, np.searchsorted(players, rows["off"]).ravel(), np.repeat(weight * rows["w"], 5))
        parts.append((weight, rows, X))
    return G, r, n, parts


def without_player(parts, pid):
    """The part of the history normal equations that comes from one player's rows."""
    Gi, ri = 0.0, 0.0
    for weight, rows, X in parts:
        his = (rows["off"] == pid).any(axis=1) | (rows["dfn"] == pid).any(axis=1)
        if his.any():
            Gs, rs = normal_equations(X[his], rows["w"][his], rows["y"][his])
            Gi = Gi + weight * Gs
            ri = ri + weight * rs
    return Gi, ri


def prior_mean(rating, n, c):
    return c["cmax"] * n / (n + c["k"]) * rating + c["c0"] + c["c1"] * np.log1p(n)


def prior_precision(n, c):
    sd2 = SPREAD_SCALE**2 * (c["delta2"] + c["v"] * c["k2"] / (n + c["k2"]))
    return 1 / sd2


# %% [markdown]
# ## 4. The season fit (PI RAPM, step two)
#
# A fit on the current season's stints pulls each of the nine toward the prior of step one. Each coefficient shrinks
# toward its prior mean, not toward 0. The prior precisions are in units of 1 / (points per 100)², so the season's
# normal equations are divided by κ, the variance of one possession's margin (points per 100, squared). κ is the
# mean squared weighted residual of the season fit, starting from 16,500, updated twice.


# %%
def pi_rapm(G, r, kappa, precision, mean):
    A = G / kappa + np.diag(precision)
    factor = sla.cho_factor(A)
    return sla.cho_solve(factor, r / kappa + precision * mean), factor


def season_prior(year):
    """Everything the season fit needs, with nobody held out."""
    rows = load_rows(year)
    earlier = history_rows(year)
    season_players = players_in(rows)
    index_players = players_in(rows, *[r for _, r in earlier])
    Gh, rh, n, parts = history(earlier, index_players)
    at = np.searchsorted(index_players, season_players)
    constants = load_prior_constants(year)
    precision = np.r_[prior_precision(n[at], constants["O"]), prior_precision(n[at], constants["D"]), np.full(3, FREE)]
    X = design(rows, season_players)
    G, r = normal_equations(X, rows["w"], rows["y"])
    return {
        "rows": rows,
        "players": season_players,
        "index_players": index_players,
        "at": at,
        "n": n,
        "constants": constants,
        "history": (Gh, rh, parts),
        "precision": precision,
        "X": X,
        "G": G,
        "r": r,
    }


def prior_means(S, Gh, rh):
    """Prior means of the season's players from a history fit (O columns, D columns, 0 for context)."""
    p = len(S["index_players"])
    rating = ridge(Gh, rh, LAM)
    O = prior_mean(rating[:p][S["at"]], S["n"][S["at"]], S["constants"]["O"])
    D = prior_mean(rating[p : 2 * p][S["at"]], S["n"][S["at"]], S["constants"]["D"])
    return np.r_[O, D, np.zeros(3)]


def fit_kappa(S):
    Gh, rh, _ = S["history"]
    mean = prior_means(S, Gh, rh)
    kappa = KAPPA_START
    for _ in range(2):
        theta, _ = pi_rapm(S["G"], S["r"], kappa, S["precision"], mean)
        residual = S["rows"]["y"] - S["X"] @ theta
        kappa = np.mean(S["rows"]["w"] * residual**2)
    return kappa


# %% [markdown]
# ## 5. Held-out estimation: Par ±
#
# Held-out estimation quantifies a player's impact as the difference between the margins his stints actually
# produced and the margins expected from the other nine players in them (rated without his data) with a neutral
# player (rated 0) in his place.
#
# 1. Hold out the measured player. Remove every stint the measured player was on the floor for.
# 2. Rate the other players. Rate every other player from the remaining stints.
# 3. Set the expected margin. For each of his stints, his four teammates' ratings minus the five opponents', with 0 in
#    his place, give the expected margin.
# 4. Compare with the actual margin. His value is the actual margin minus the expected margin, averaged over his
#    stints and weighted by possessions.
# 5. Repeat for every player.
#
# The expected margin also includes home court and the score at the start of the stint. A neutral player is rated 0;
# the average player on the court is rated higher, because players who play more are rated higher: +1.0 in 2023-24
# (possession-weighted). So five opponents take about 5 points off the expected margin for most players.
#
# His rows are left out of both fits: the history fit that sets the priors and the season fit. His own coefficient
# then has no rows, so it equals its prior mean, and it is taken out of the expected margin.
#
# Standard error, with W = his possessions on offense or defense, e = his possession-weighted average design row there
# (his own column set to 0), and A = G / κ + diag(precision), the season fit's matrix without his rows (A⁻¹ holds the
# uncertainty of the other players' ratings):
#
#     SE² = κ / W_off + κ / W_def + (e_off - e_def)ᵀ A⁻¹ (e_off - e_def)


# %%
def par(S, kappa, pid):
    rows, X, q = S["rows"], S["X"], len(S["players"])
    j = np.searchsorted(S["players"], pid)
    on_offense = (rows["off"] == pid).any(axis=1)
    on_defense = (rows["dfn"] == pid).any(axis=1)
    w_off, w_def = rows["w"][on_offense], rows["w"][on_defense]
    W_off, W_def = w_off.sum(), w_def.sum()
    if W_off < MIN_SIDE_POSS or W_def < MIN_SIDE_POSS:
        return None

    # Steps 1 and 2: his rows leave the history fit and the season fit
    Gh, rh, parts = S["history"]
    Gi, ri = without_player(parts, pid)
    mean = prior_means(S, Gh - Gi, rh - ri)
    his = on_offense | on_defense
    Gs, rs = normal_equations(X[his], rows["w"][his], rows["y"][his])
    theta, factor = pi_rapm(S["G"] - Gs, S["r"] - rs, kappa, S["precision"], mean)
    assert np.isclose(theta[j], mean[j]) and np.isclose(theta[q + j], mean[q + j])

    # Step 3: expected margin of each of his rows with 0 in his place, and the part of it from his four teammates
    X_off, X_def = X[on_offense], X[on_defense]
    expected_off = X_off @ theta - theta[j]
    expected_def = X_def @ theta + theta[q + j]
    teammates_off = X_off[:, :q] @ theta[:q] - theta[j]
    teammates_def = X_def[:, q : 2 * q] @ theta[q : 2 * q] + theta[q + j]

    # Step 4: possession-weighted averages over his rows (defense flips sign: positive = good)
    actual_o = w_off @ rows["y"][on_offense] / W_off
    actual_d = -(w_def @ rows["y"][on_defense]) / W_def
    expected_o = w_off @ expected_off / W_off
    expected_d = -(w_def @ expected_def) / W_def
    O, D = actual_o - expected_o, actual_d - expected_d
    teammates = w_off @ teammates_off / W_off - w_def @ teammates_def / W_def

    e_off = np.asarray(X_off.T @ w_off).ravel() / W_off
    e_def = np.asarray(X_def.T @ w_def).ravel() / W_def
    e_off[j] = 0
    e_def[q + j] = 0
    v_off, v_def = sla.cho_solve(factor, e_off), sla.cho_solve(factor, e_def)
    se2 = kappa / W_off + kappa / W_def + (e_off - e_def) @ (v_off - v_def)
    return {
        "pid": pid,
        "poss_o": W_off,
        "poss_d": W_def,
        "par_o": O,
        "par_d": D,
        "par": O + D,
        "se": np.sqrt(se2),
        "se_o": np.sqrt(kappa / W_off + e_off @ v_off),
        "se_d": np.sqrt(kappa / W_def + e_def @ v_def),
        "actual": actual_o + actual_d,
        "expected": expected_o + expected_d,
        "expected_teammates": teammates,
        "theta": theta,
        "mean": mean,
    }


def par_season(year):
    S = season_prior(year)
    kappa = fit_kappa(S)
    rows = S["rows"]
    off_poss = pd.Series(np.repeat(rows["w"], 5)).groupby(rows["off"].ravel()).sum()
    measured = off_poss.index[off_poss >= MIN_OFF_POSS]
    results = [par(S, kappa, pid) for pid in measured]
    table = pd.DataFrame([{k: v for k, v in r.items() if k not in ("theta", "mean")} for r in results if r])
    return table.set_index("pid"), S, kappa


def teammates_rated(S, kappa, pid, teammates):
    """Prior and rating (O + D) of chosen teammates with one player held out (Section 8.2's worked example)."""
    result = par(S, kappa, pid)
    q = len(S["players"])
    at = np.searchsorted(S["players"], teammates)
    return pd.DataFrame(
        {
            "prior": result["mean"][at] + result["mean"][q + at],
            "rating": result["theta"][at] + result["theta"][q + at],
        },
        index=teammates,
    )


# %% [markdown]
# ## 6. HAPM
#
# HAPM (held-out adjusted plus-minus) is Par ± shrunk toward a prior value. HAPM pulls each measured player's value
# toward a chosen prior, more strongly the greater its uncertainty, trading bias for decreased variance and increased
# stability.
#
# 1. Take his Par ± and its standard error for each season.
# 2. Choose the seasons. Use the current season's Par ± alone, or pool several of his seasons, weighting each by its
#    recency and by the inverse of its squared standard error.
# 3. Choose the prior. This paper uses a center set by playing time: the average Par ± of players with the same number
#    of possessions in the other seasons.
# 4. Shrink. HAPM is the prior plus a weight times (Par ± - prior). The weight is larger when Par ± has a smaller
#    standard error.
#
# One-year HAPM shrinks the current season's Par ±. Time-decay HAPM pools every season of his Par ±, weighting each
# .63 per season back (a half-life of 1.5 seasons), and shrinks the pooled value. Two-season HAPM pools this season's
# and last season's Par ±, last season weighted .5.
#
# The center: the other seasons' Par ± (players with 200+ possessions) against log possessions, in 50 equal-count bins,
# made non-decreasing, read at the player's possessions. A player's possessions here are the average of his offensive
# and defensive possessions; in shortened seasons they are read at full-season pace. The paper's HAPM values use
# centers fit on 2010-11 to 2025-26, so seasons from 2010-11 on use only the other seasons in that range; earlier
# seasons use every other season.
#
# The weight on Par ± is B = τ² / (τ² + SE²), where τ² is the spread of true values: among the season's players with
# 200+ possessions, the possession-weighted squared deviation from the center minus the average SE², at least .25.
# The two-season and time-decay versions use the current season's center and τ², with the pooled value and its SE.
# Offense and defense are shrunk the same way, toward side centers: the binned offensive and defensive Par ± means,
# shifted equally so they add up to the net center. Par ± starts in 1997-98, so the pools start there too.


# %%
def load_par():
    table = pd.read_csv(DATA / "par.csv")
    table["year"] = table.season.str[:4].astype(int) + 1
    table["poss"] = (table.poss_o + table.poss_d) / 2
    return table


def non_decreasing(values, counts):
    """Weighted pool-adjacent-violators: the closest non-decreasing curve."""
    blocks = []
    for v, c in zip(values, counts):
        blocks.append([v, c, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, c2, k2 = blocks.pop()
            v1, c1, k1 = blocks.pop()
            blocks.append([(v1 * c1 + v2 * c2) / (c1 + c2), c1 + c2, k1 + k2])
    return np.concatenate([np.full(k, v) for v, _, k in blocks])


def center_curves(table, year):
    """Bin positions (log possessions) and the net, offense and defense centers of the other seasons."""
    first = CENTER_FIRST if year >= CENTER_FIRST else table.year.min()
    other = table[(table.year >= first) & (table.year != year) & (table.poss >= CENTER_MIN_POSS)]
    order = np.lexsort((other.pid, other.year, other.poss.round(2)))  # ties: earlier season, then player id
    other = other.iloc[order]
    edges = np.linspace(0, len(other), CENTER_BINS + 1).astype(int)
    bins = [other.iloc[a:b] for a, b in itertools.pairwise(edges)]
    x = np.array([np.median(np.log(b.poss)) for b in bins])
    net = non_decreasing([b.par.mean() for b in bins], np.diff(edges))
    O = np.array([b.par_o.mean() for b in bins])
    D = np.array([b.par_d.mean() for b in bins])
    return x, net, O, D


def one_season(table, year):
    """Center, side centers, tau² and weight B for every player in one season."""
    s = table[table.year == year].copy()
    x, net, O, D = center_curves(table, year)
    pace = 82 / SEASON_GAMES.get(year, 82)
    at = np.log(np.maximum(s.poss * pace, 1))
    s["center"] = np.interp(at, x, net)
    center_o, center_d = np.interp(at, x, O), np.interp(at, x, D)
    gap = s.center - center_o - center_d  # the net center is monotone, the side curves are not
    s["center_o"], s["center_d"] = center_o + gap / 2, center_d + gap / 2

    big = s[s.poss >= CENTER_MIN_POSS]
    tau2 = (big.poss @ (big.par - big.center) ** 2 - big.poss @ big.se**2) / big.poss.sum()
    s["tau2"] = max(tau2, TAU2_FLOOR)
    s["B"] = s.tau2 / (s.tau2 + s.se**2)
    return s.set_index("pid")


def pooled(history, decay):
    """Par ± pooled over seasons: weights decay^(seasons back) / SE²."""
    weight = decay ** (history.year.max() - history.year) / history.se**2
    total = weight.sum()
    return {
        "par": weight @ history.par / total,
        "par_o": weight @ history.par_o / total,
        "par_d": weight @ history.par_d / total,
        "se2": weight**2 @ history.se**2 / total**2,
        "share": weight / total,
    }


def shrink(s, value, se2):
    B = s.tau2 / (s.tau2 + se2)
    return {
        "hapm": s.center + B * (value["par"] - s.center),
        "hapm_o": s.center_o + B * (value["par_o"] - s.center_o),
        "hapm_d": s.center_d + B * (value["par_d"] - s.center_d),
    }


def hapm(table, year):
    """One-year, two-season and time-decay HAPM for every player in one season."""
    s = one_season(table, year)
    careers = table[table.year <= year].groupby("pid")
    out = []
    for pid, row in s.iterrows():
        his = careers.get_group(pid)
        two = pooled(his[his.year >= year - 1], TWO_YEAR_DECAY)
        decay = pooled(his, TIME_DECAY)
        values = {"pid": pid, "season": row.season, "center": row.center, "B": row.B}
        for name, value, se2 in (
            ("one_year", row, row.se**2),
            ("two_season", two, two["se2"]),
            ("time_decay", decay, decay["se2"]),
        ):
            for k, v in shrink(row, value, se2).items():
                values[f"{name}_{k}"] = v
        out.append(values)
    return pd.DataFrame(out).set_index("pid")


# %% [markdown]
# ## 7. Results
#
# Par ± for every 2023-24 player, then the paper's Denver numbers: 1- to 4-year RAPM, the tables "Denver's 2023-24
# starters, rated with Jokić held out and with Caldwell-Pope held out" and "Par ± for Nikola Jokić and Kentavious
# Caldwell-Pope" (Section 8.2), and "HAPM for Nikola Jokić and Kentavious Caldwell-Pope" (Section 8.3). The four
# starters' summed rating (+3.17 with Jokić held out) differs from the teammates' part of his expected margin (+1.34):
# the second is averaged over all his stints, with whoever was on the floor.

# %%
if __name__ == "__main__":
    names = pd.read_csv(DATA / "players.csv", index_col="pid").name.rename_axis(None)
    jokic, kcp, gordon, porter, murray = 203999, 203484, 203932, 1629008, 1627750

    computed, S, kappa = par_season(2024)
    published = load_par().query("season == '2023-24'").set_index("pid")
    gap = (computed.par - published.par).abs().max()
    print(f"Par ± 2023-24: {len(computed)} players; largest gap to data/par.csv {gap:.4f}")

    season_hapm = hapm(load_par(), 2024)
    top = computed.join(season_hapm).sort_values("time_decay_hapm", ascending=False).head(10)
    shown = ["poss_o", "par", "se", "one_year_hapm", "time_decay_hapm"]
    top = top[shown].rename(index=names).rename_axis(None)
    print("\nTop 10 by time-decay HAPM\n" + top.round(2).to_string())

    pair_rapm = {f"{k}-year": rapm(2024, k).loc[[jokic, kcp]].sum(axis=1) for k in range(1, 5)}
    pair_rapm = pd.DataFrame(pair_rapm).rename(index=names)
    print("\nRAPM, offense + defense\n" + pair_rapm.round(2).to_string())

    for held_out, others in ((jokic, [kcp, gordon, porter, murray]), (kcp, [jokic, gordon, porter, murray])):
        rated = teammates_rated(S, kappa, held_out, others).rename(index=names)
        print(f"\n{names[held_out]} held out\n{rated.round(2)}\nThe other four, summed: {rated.rating.sum():+.2f}")

    pair = computed.loc[[jokic, kcp]]
    margins = pd.DataFrame(
        {
            "actual": pair.actual,
            "expected": pair.expected,
            "from teammates on the floor": pair.expected_teammates,
            "from the opponents, home court and score": pair.expected - pair.expected_teammates,
            "par": pair.par,
            "se": pair.se,
        }
    )
    print("\nExpected: with a neutral player (rated 0) in his place")
    print(margins.rename(index=names).rename_axis(None).round(2).to_string())

    shown = ["center", "B", "one_year_hapm", "two_season_hapm", "time_decay_hapm"]
    print("\n" + season_hapm.loc[[jokic, kcp], shown].rename(index=names).rename_axis(None).round(3).to_string())
