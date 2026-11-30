# Data

## Stints

A stint is a stretch of a game with the same ten players on the court. Each row of `stints/<season>.csv.gz` is one
stint, built from the NBA play-by-play. Regular season only. This repository does not include a play-by-play parser;
the rules below define how the stints are built.

| Column | Meaning |
|---|---|
| `game_id` | NBA game id |
| `stint` | Order within the game, from 0 |
| `home_1`..`home_5`, `away_1`..`away_5` | NBA player ids on the court |
| `seconds` | Length in game seconds |
| `elapsed_start` | Game seconds elapsed at the start (regulation ends at 2,880) |
| `margin_start` | Home score minus away score at the start |
| `home_points`, `away_points` | Points each team scored in the stint |
| `home_poss`, `away_poss` | Possessions each team used on offense in the stint |

Rules:

- A stint ends at each substitution. Substitutions at the same clock time are one change.
- Possessions = FGA + 0.44 × FTA + TOV − OREB, with a minimum of 0. Dead-ball rebounds are not counted as OREB.
- Points are the sum of made shots and free throws. In a few stints one team's points differ from the scoreboard
  change, usually because a free throw is listed in the next stint: 101 times in 2020-21, 15 in 2021-22, 18 in 2022-23
  and 10 in 2023-24.

Model rows: each stint gives two rows, one per offense.

- Weight: the offense's possessions.
- Target: 100 × (points − b × possessions) / possessions, where b is the season's points per possession over all rows
  with possessions above 0.
- Rows under 0.3 possessions or 15 seconds are dropped, after b is computed.
- Context: home (+1 or −1), the offense's lead at the start (capped at ±40), and that lead again for stints starting in
  the fourth quarter or overtime (`elapsed_start` ≥ 2,160).

| Season | Games | Stints |
|---|---|---|
| 2020-21 | 1,049 of 1,080 | 32,276 |
| 2021-22 | 1,230 of 1,230 | 36,985 |
| 2022-23 | 1,228 of 1,230 | 36,925 |
| 2023-24 | 1,230 of 1,230 | 36,342 |

Missing games could not be parsed into stints that match the scoreboard.

### Stints for other seasons

This repository ships the four seasons that Par ± for 2023-24 needs. For another season, build its stints and the
three seasons before it from the NBA play-by-play, in the columns and rules above, save them as
`stints/<season>.csv.gz` (for example `stints/2018-19.csv.gz`), and call `par_season(year)` with the season's end year.

- [pbpstats](https://github.com/dblackrun/pbpstats) parses NBA play-by-play into possessions and the players on the
  court.
- [nba_api](https://github.com/swar/nba_api) downloads the raw play-by-play and box scores from NBA.com.

Check each game's stint points against its final score, as above, before fitting.

## Par ±

`par.csv` has one row per player-season, 1997-98 to 2025-26, for every player with 125 or more offensive possessions
in the season and 25 or more on each side.

| Column | Meaning |
|---|---|
| `season` | Season, such as 2023-24 |
| `pid`, `name` | NBA player id and name |
| `team` | The team he played the most offensive possessions for |
| `poss_o`, `poss_d` | His possessions on offense and on defense |
| `par_o`, `par_d`, `par` | Par ± on offense, on defense (positive = good) and the sum, per 100 possessions |
| `se`, `se_o`, `se_d` | Standard errors of `par`, `par_o` and `par_d` |

## Prior constants

`prior_constants.json` holds the constants of the prior for the other nine (section 2 of `held_out_estimation.py`):
c0, c1, cmax, k, delta2, v and k2 for each season and side (`O`, `D`). Seasons are keyed by end year (`"2024"` is
2023-24). `rows` and `fit_seasons` give the number of player-seasons and the seasons each fit used. Seasons without
an entry use `"all"`.

`players.csv` maps NBA player ids to names.
