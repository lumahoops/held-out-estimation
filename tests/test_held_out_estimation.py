"""Pins every number the paper prints from this method. Run from the repository root: `pytest`."""

import numpy as np
import pandas as pd
import pytest

import held_out_estimation as H

JOKIC, KCP, GORDON, PORTER, MURRAY = 203999, 203484, 203932, 1629008, 1627750


@pytest.fixture(scope="module")
def season():
    S = H.season_prior(2024)
    return S, H.fit_kappa(S)


def test_rows_weights_are_possessions():
    rows = H.load_rows(2024)
    assert len(rows["y"]) == 64434
    assert rows["w"].min() >= H.MIN_POSS
    assert abs(np.average(rows["y"], weights=rows["w"])) < 1  # net of the league average, before short rows are dropped


@pytest.mark.parametrize(("k", "O", "D"), [(1, 3.722, 1.515), (2, 5.039, 1.808), (3, 5.894, 2.645), (4, 6.132, 2.175)])
def test_rapm(k, O, D):
    jokic = H.rapm(2024, k).loc[JOKIC]
    assert jokic.O == pytest.approx(O, abs=5e-4)
    assert jokic.D == pytest.approx(D, abs=5e-4)


def test_kappa(season):
    assert season[1] == pytest.approx(13305.17, abs=0.01)


@pytest.mark.parametrize(("pid", "value", "se"), [(JOKIC, 16.431, 3.451), (KCP, 4.921, 3.541)])
def test_par(season, pid, value, se):
    result = H.par(*season, pid)
    assert result["par"] == pytest.approx(value, abs=5e-4)
    assert result["se"] == pytest.approx(se, abs=5e-4)
    assert result["par"] == pytest.approx(result["par_o"] + result["par_d"])


def test_worked_example(season):
    """Section 8.2, Table "Denver's 2023-24 starters, rated with Jokic held out and with Caldwell-Pope held out"."""
    jokic_out = H.teammates_rated(*season, JOKIC, [KCP, GORDON, PORTER, MURRAY]).round(2)
    assert jokic_out.prior.tolist() == [0.34, 2.08, 0.91, -0.09]
    assert jokic_out.rating.tolist() == [0.95, 2.12, 0.69, -0.59]
    kcp_out = H.teammates_rated(*season, KCP, [JOKIC, GORDON, PORTER, MURRAY]).round(2)
    assert kcp_out.prior.tolist() == [6.99, 5.52, 3.10, 0.95]
    assert kcp_out.rating.tolist() == [7.74, 5.50, 2.19, 0.90]


@pytest.mark.parametrize(
    ("pid", "actual", "expected", "teammates", "rest"),
    [(JOKIC, 11.11, -5.32, 1.34, -6.66), (KCP, 11.33, 6.41, 12.97, -6.56)],
)
def test_actual_and_expected(season, pid, actual, expected, teammates, rest):
    """Section 8.2, Table "Par ± for Nikola Jokic and Kentavious Caldwell-Pope, Denver 2023-24"."""
    result = H.par(*season, pid)
    assert round(result["actual"], 2) == actual
    assert round(result["expected"], 2) == expected
    assert round(result["expected_teammates"], 2) == teammates
    assert round(result["expected"] - result["expected_teammates"], 2) == rest
    assert result["par"] == pytest.approx(result["actual"] - result["expected"])


def test_his_points_never_rate_the_others(season, monkeypatch):
    """Changing the points of Jokic's stints moves only his own value, in this season and in the three before it."""
    S, kappa = season
    before = H.par(S, kappa, JOKIC)
    load = H.load_rows

    def shifted(year):
        rows = load(year)
        his_offense = (rows["off"] == JOKIC).any(axis=1)
        rows["y"] = np.where(his_offense, rows["y"] + 50, rows["y"])
        return rows

    monkeypatch.setattr(H, "load_rows", shifted)
    after = H.par(H.season_prior(2024), kappa, JOKIC)
    assert np.allclose(before["theta"], after["theta"])
    assert after["par"] == pytest.approx(before["par"] + 50)


def test_hapm_every_season():
    table = H.load_par()
    result = pd.concat([H.hapm(table, year) for year in sorted(table.year.unique())]).reset_index()
    expected = pd.read_csv("tests/expected_hapm.csv")
    both = expected.merge(result, on=["season", "pid"], suffixes=("", "_computed"))
    assert len(both) == len(expected) == len(table)
    for column in expected.columns[2:]:
        assert np.abs(both[column] - both[f"{column}_computed"]).max() < 1e-3, column


def test_hapm_worked_example():
    """Section 8.3, Table "HAPM for Nikola Jokic and Kentavious Caldwell-Pope, Denver 2023-24"."""
    result = H.hapm(H.load_par(), 2024)
    jokic, kcp = result.loc[JOKIC], result.loc[KCP]
    assert (round(jokic.center, 1), round(jokic.B, 3), round(jokic.one_year_hapm, 1)) == (5.1, 0.515, 10.9)
    assert (round(kcp.center, 1), round(kcp.B, 3), round(kcp.one_year_hapm, 1)) == (3.9, 0.503, 4.4)
    assert (round(jokic.time_decay_hapm, 1), round(kcp.time_decay_hapm, 1)) == (12.3, 2.8)
