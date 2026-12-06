# Тесты чистых функций репозитория (не требуют данных и моделей).
import numpy as np
import pytest

from analysis.bh_adjust import p_from_z, bh_qvalues
from analysis.sensitivity import rv, e_value, e_values_win


# ---------- BH ----------
def test_p_from_z_critical_value():
    # z = 1.96 -> двустороннее p ~ 0.05
    assert abs(p_from_z(1.959964) - 0.05) < 1e-4

def test_p_from_z_zero():
    assert p_from_z(0.0) == pytest.approx(1.0)

def test_p_from_z_symmetric():
    assert p_from_z(2.5) == pytest.approx(p_from_z(-2.5))

def test_bh_q_ge_p():
    p = np.array([0.001, 0.005, 0.01, 0.04, 0.3, 0.6, 0.9])
    q = bh_qvalues(p)
    assert np.all(q >= p - 1e-12)

def test_bh_q_monotone_in_sorted_p():
    p = np.sort(np.array([0.001, 0.005, 0.01, 0.04, 0.3, 0.6, 0.9]))
    q = bh_qvalues(p)
    assert np.all(np.diff(q) >= -1e-12)

def test_bh_q_max_one():
    p = np.array([0.2, 0.9, 0.99])
    q = bh_qvalues(p)
    assert np.all(q <= 1.0 + 1e-12)

def test_bh_nan_preserved():
    p = np.array([np.nan, 0.01, np.nan, 0.5])
    q = bh_qvalues(p)
    assert np.isnan(q[0]) and np.isnan(q[2])
    assert q[1] <= 1.0 and q[3] <= 1.0


# ---------- Robustness value / E-value ----------
def test_rv_zero_statistic():
    assert rv(0.0, dof=100) == 0.0

def test_rv_positive_and_bounded():
    v = rv(3.0, dof=100)
    assert 0.0 < v <= 1.0

def test_rv_monotone_in_t():
    assert rv(1.5, dof=100) < rv(4.0, dof=100)

def test_e_value_symmetric():
    assert e_value(3.0) == pytest.approx(e_value(1 / 3))

def test_e_value_unity():
    assert e_value(1.0) == pytest.approx(1.0)

def test_e_values_win_out_of_range():
    # p1 = p0 + ate выходит из (0,1) -> NaN
    assert np.isnan(e_values_win(0.9, 0.85, 0.95, p0=0.5)[0])

def test_e_values_win_zero_effect():
    # нулевой эффект: RR = 1 -> E-value 1, CI включает ноль -> ev_ci = 1
    ev, ev_ci = e_values_win(0.0, -0.01, 0.01, p0=0.5)
    assert ev == pytest.approx(1.0)
    assert ev_ci == pytest.approx(1.0)
