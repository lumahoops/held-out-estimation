# held-out-estimation

[![tests](https://github.com/lumahoops/held-out-estimation/actions/workflows/tests.yml/badge.svg)](https://github.com/lumahoops/held-out-estimation/actions/workflows/tests.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey.svg)](LICENSE-DATA)
[![Paper](https://img.shields.io/badge/paper-lumahoops.org-B5577A.svg)](https://lumahoops.org/research/stabilization-of-nba-plus-minus-metrics)
[![HAPM site](https://img.shields.io/badge/HAPM-hapm.github.lumahoops.org-B5577A.svg)](https://hapm.github.lumahoops.org)

A reference implementation of held-out estimation, Par ± and HAPM, as described in [Stabilization of NBA Plus-Minus
Metrics and the Introduction of Three Context-Adjusted Alternatives](https://lumahoops.org/research/stabilization-of-nba-plus-minus-metrics)
(Awoyemi, LUMA Basketball Research, 2026).

One annotated file, [`held_out_estimation.py`](held_out_estimation.py), follows the paper's sections. It builds Par ± for 2023-24 from stints,
and HAPM for every season from 1997-98 to 2025-26 from the published Par ±. `pytest` checks both against the paper.
[`held_out_estimation.ipynb`](held_out_estimation.ipynb) is the same file as a notebook, with its results printed.

- **Held-out estimation**: a player's value is the margin of his stints minus the margin expected from the other nine
  players, rated without his stints, with a neutral player (rated 0) in his place.
- **Par ±**: held-out estimation over one season, with the other nine rated by prior-informed RAPM.
- **HAPM** (held-out adjusted plus-minus): Par ± shrunk toward a center set by playing time; one-year, two-season
  and time-decay versions.

This code is HAPM 1.0, the paper's version. The [HAPM site](https://hapm.github.lumahoops.org) uses HAPM 1.2: the same
Par ±, shrunk with a Student t prior (5 degrees of freedom once a player has about a full season of possessions, closer
to the normal prior with fewer), and a center fit on earlier seasons only.

All values are points per 100 possessions.

## Run

Python 3.10 or later.

```
pip install -r requirements.txt
python held_out_estimation.py     # about 3 minutes
pytest                            # about 40 seconds
```

Run both from the repository root.

## Examples

```
python examples/par_one_player.py "Nikola Jokić"              # about 10 seconds
python examples/hapm_one_player.py "Nikola Jokić" 2023-24     # a few seconds
```

- [`par_one_player.py`](examples/par_one_player.py): Par ± for any 2023-24 player, built from his stints. It shows his four most-used teammates
  rated without his stints, his actual margin, the expected margin with a neutral player in his place, and the
  difference.
- [`hapm_one_player.py`](examples/hapm_one_player.py): HAPM for any player and season from 1997-98 to 2025-26, step by step from his Par ±: the
  center for his playing time, the weight, and the one-year, two-season and time-decay values.

## Use from Python

```python
import held_out_estimation as H

H.hapm(H.load_par(), 2024).to_csv("hapm_2023-24.csv")  # every 2023-24 player, all three versions
par, S, kappa = H.par_season(2024)  # Par ± for every 2023-24 player, from stints
```

Seasons are passed by end year (2024 for 2023-24).

## What reproduces

| Result | From | Time |
|---|---|---|
| Par ± and its standard error, every player of 2023-24 | `data/stints/` | About 3 minutes |
| The worked example: Denver's 2023-24 starters with Jokić or Caldwell-Pope held out, and their actual and expected margins | `data/stints/` | Seconds |
| HAPM (one-year, two-season, time decay), every player-season 1997-98 to 2025-26 | `data/par.csv` | About 25 seconds |

`pytest` checks each against the published values: Jokić 2023-24 Par ± +16.43 (SE 3.45), Caldwell-Pope +4.92 (SE 3.54),
the worked example exactly, and every HAPM value within .001.

## Method

- Each stint gives two rows, one per offense, weighted by the offense's possessions.
- The target is the offense's points per 100 possessions above the league average.
- Context columns: home court, the offense's lead at the start of the stint, and that lead again in the fourth quarter
  and overtime. They are unpenalized; there is no intercept.
- The other nine are rated in two fits, and neither uses the measured player's stints: a ridge regression on the
  three previous seasons sets each player's prior, then a fit on the current season pulls each player toward it.

Terms:

- Stint: a stretch of a game with the same ten players on the court.
- Neutral player: a player rated 0, the baseline Par ± is measured against. The average player on the court is
  rated higher (+1.0 in 2023-24), because players who play more are rated higher.
- RAPM (regularized adjusted plus-minus): every player's effect on the margin, estimated jointly by ridge regression
  on stints.
- PI RAPM (prior-informed RAPM): RAPM with each player's coefficient pulled toward a prior from his three previous
  seasons.
- Center: the average Par ± of players with the same playing time in the other seasons; HAPM shrinks toward it.
- B: the weight on Par ± in the shrink, τ² / (τ² + SE²).
- τ²: the spread of true values among the season's players.
- κ: the variance of one possession's margin, which scales the season fit.

## Known-truth simulation

[`simulation/known_truth.py`](simulation/known_truth.py) tests how much of each method's rating comes from a player's
teammates. No real player's true value is known, so the script plants one: it keeps the real 2020-21 to 2023-24
lineups, gives every player a true offense and defense value, simulates every stint's margin from those values plus
noise the size of real game noise, runs each method blind on the simulated margins and compares each rating with the
planted value.

```
python simulation/known_truth.py                       # 8 replicates, about 10 minutes on 4 cores
python simulation/known_truth.py --reps 48 --workers 8
```

- Methods: Par ±, one-year HAPM, PI RAPM, and RAPM over 1, 2, 3 and 4 seasons, all for 2023-24. Two-season and
  time-decay HAPM need seasons before 2020-21, so they are left out.
- Teammate credit (b / a): each regular's rating (1,000+ possessions) is regressed on his own planted value (a) and
  his teammates' planted average (b). b / a is how much a 1-point edge in his teammates moves his rating, against a
  1-point edge in himself. 0 means teammates do not move it.
- RMSE: distance from the planted value.

Results go to `simulation/results/`. [`simulation/results/summary.md`](simulation/results/summary.md) is the 8-replicate
run with the default seed. Each replicate draws new values and new noise, so results move by a few hundredths with
more replicates.

## Data

| File | Contents |
|---|---|
| `data/stints/<season>.csv.gz` | Stints, 2020-21 to 2023-24 (2023-24 and the three seasons its prior needs) |
| `data/par.csv` | Par ±, its standard error and possessions, every rated player, 1997-98 to 2025-26 |
| `data/prior_constants.json` | The constants of the prior for the other nine, per season and side |
| `data/players.csv` | NBA player id and name |

Columns and rules for each file: [`data/README.md`](data/README.md). To compute Par ± for another season, build its stints and the three
before it in that format and call `par_season(year)`, where `year` is the season's end year (2024 for 2023-24).

## License and credit

Code: MIT ([`LICENSE`](LICENSE)). Data: CC BY 4.0 ([`LICENSE-DATA`](LICENSE-DATA)). © Court Share LLC. Credit: LUMA Basketball Research. Cite with
[`CITATION.cff`](CITATION.cff).
