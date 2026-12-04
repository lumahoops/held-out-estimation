"""HAPM for one player and season, step by step from his Par ± (any season 1997-98 to 2025-26; a few seconds).

Run from the repository root:
    python examples/hapm_one_player.py "Nikola Jokić" 2023-24
"""

import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main file sits one folder up
import held_out_estimation as H

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # names such as Jokić on a Windows console


def plain(text):
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()


def show_pool(title, value, history, s):
    B = s.tau2 / (s.tau2 + value["se2"])
    print(f"\n{title}")
    for i, row in history.sort_values("year", ascending=False).iterrows():
        print(f"  {row.season}  Par ± {row.par:+6.2f}  (SE {row.se:.2f})  share of the pool {value['share'][i]:4.0%}")
    print(f"  Pooled Par ± {value['par']:+.2f} (SE {value['se2'] ** 0.5:.2f}); weight {B:.3f}")
    print(
        f"  HAPM = {s.center:.2f} + {B:.3f} x ({value['par']:.2f} - {s.center:.2f}) = {H.shrink(s, value, value['se2'])['hapm']:+.2f}"
    )


name = sys.argv[1] if len(sys.argv) > 1 else "Nikola Jokić"
season = sys.argv[2] if len(sys.argv) > 2 else "2023-24"
table = H.load_par()
match = table[(table.season == season) & (table.name.map(plain) == plain(name))]
if match.empty:
    sys.exit(f"No Par ± for {name} in {season} (write seasons like 2023-24)")
pid, name, year = match.pid.iloc[0], match.name.iloc[0], match.year.iloc[0]

s = H.one_season(table, year).loc[pid]
print(f"{name}, {season} (per 100 possessions)")
print(f"Par ± {s.par:+.2f} (SE {s.se:.2f}) on {s.poss:,.0f} possessions (average of offense and defense)")
if year in H.SEASON_GAMES:
    print(f"{season} had {H.SEASON_GAMES[year]:.0f} games per team: his possessions are read at an 82-game pace")
print(f"Center: the average Par ± of players with his playing time in the other seasons  {s.center:+.2f}")
print(f"Spread of true values this season (tau^2)                                       {s.tau2:.2f}")

print("\nOne-year HAPM: his Par ± this season")
print(f"  Weight = tau^2 / (tau^2 + SE^2) = {s.tau2:.2f} / ({s.tau2:.2f} + {s.se:.2f}^2) = {s.B:.3f}")
print(f"  HAPM = {s.center:.2f} + {s.B:.3f} x ({s.par:.2f} - {s.center:.2f}) = {H.shrink(s, s, s.se**2)['hapm']:+.2f}")

his = table[(table.pid == pid) & (table.year <= year)]
recent = his[his.year >= year - 1]
show_pool("Two-season HAPM: this season and last, last weighted .5", H.pooled(recent, H.TWO_YEAR_DECAY), recent, s)
show_pool("Time-decay HAPM: every season, each weighted .63 per season back", H.pooled(his, H.TIME_DECAY), his, s)

values = H.hapm(table, year).loc[pid]
print("\nOffense and defense: each side is shrunk the same way, toward its own center")
for version in ("one_year", "two_season", "time_decay"):
    o, d = values[f"{version}_hapm_o"], values[f"{version}_hapm_d"]
    print(f"  {version.replace('_', '-'):10s}  offense {o:+.2f}, defense {d:+.2f}, net {o + d:+.2f}")
