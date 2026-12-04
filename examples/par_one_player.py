"""Par ± for one 2023-24 player, built from his stints (about 10 seconds).

Run from the repository root:
    python examples/par_one_player.py "Nikola Jokić"
"""

import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main file sits one folder up
import held_out_estimation as H

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # names such as Jokić on a Windows console

YEAR = 2024  # 2023-24: the shipped stints cover it and the three seasons before it


def plain(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


name = sys.argv[1] if len(sys.argv) > 1 else "Nikola Jokić"
table = H.load_par()
match = table[(table.year == YEAR) & (table.name.map(plain) == plain(name))]
if match.empty:
    sys.exit(f"No 2023-24 Par ± for {name}")
pid, name = match.pid.iloc[0], match.name.iloc[0]

S = H.season_prior(YEAR)
kappa = H.fit_kappa(S)
result = H.par(S, kappa, pid)

# His four most-used teammates, by possessions shared on the court
rows = S["rows"]
on_offense = (rows["off"] == pid).any(axis=1)
on_defense = (rows["dfn"] == pid).any(axis=1)
on_court = np.r_[rows["off"][on_offense], rows["dfn"][on_defense]]  # his five, on each of his rows
w = np.r_[rows["w"][on_offense], rows["w"][on_defense]]
shared = pd.Series(np.repeat(w, 5)).groupby(on_court.ravel()).sum()
teammates = shared.drop(pid).nlargest(4).index
names = pd.read_csv(H.DATA / "players.csv", index_col="pid").name
rated = H.teammates_rated(S, kappa, pid, teammates).rename(index=names)

print(f"{name}, 2023-24 (per 100 possessions)\n")
print("His four most-used teammates, rated without any of his stints")
print("(prior: from the three previous seasons; rating: after the 2023-24 stints)")
print(rated.round(2).to_string())

print(f"\nHis stints: {result['poss_o']:,.0f} possessions on offense, {result['poss_d']:,.0f} on defense")
print(f"  Actual margin                                 {result['actual']:+7.2f}")
print(f"  Expected with a neutral player (rated 0)      {result['expected']:+7.2f}")
print(f"    from his teammates on the floor             {result['expected_teammates']:+7.2f}")
print(f"    from the opponents, home court and score    {result['expected'] - result['expected_teammates']:+7.2f}")
print(f"  Par ± (actual minus expected)                 {result['par']:+7.2f}  (SE {result['se']:.2f})")
print(f"    offense {result['par_o']:+.2f}, defense {result['par_d']:+.2f}")
print("  (The teammates' part averages over all his stints, with whoever was on the floor.)")

values = H.hapm(table, YEAR).loc[pid]
print(f'\nHAPM from his Par ± (steps: python examples/hapm_one_player.py "{name}" 2023-24)')
print(
    f"  one-year {values.one_year_hapm:+.2f}, two-season {values.two_season_hapm:+.2f}, "
    f"time decay {values.time_decay_hapm:+.2f}"
)
