"""Input layer of version 1.1 of the specification (no Gurobi needed).

Every expected outcome comes from spec/spec.tex: "Input Specification" (the key ``eligible``, the keys
``allow_repair`` and ``allow_replacement``, the paragraph "Off-mission increments" in "Increment Profiles
and the Phase Lookup"), "Consistency Checks" (the eligibility check by maximum flow, the off-mission
checks, the list "Repair and replacement flags", the Gamma rate ``gamma_beta_off``) and Eq. rf_bsupport.

Inputs are small mappings written inline: F = 4 vehicles, M = 2 missions, L = 2 components, H = [2, 3].
"""

import re
import warnings

import numpy as np
import pytest

from fleet_management.config import CANONICAL_KEYS, OFF_KEYS, load_config, off_profile

F, M, L, H1, H2 = 4, 2, 2, 2, 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _gauss(**changes):
    """A Gaussian fleet; ``changes`` replace keys, the value ``None`` removes one."""
    data = {"F": F, "M": M, "L": L, "H": [H1, H2], "model": "gaussian", "tau": 1.0,
            "epsilon": 0.1, "rho": 0.5, "mu_0": 0.1, "v_0": 0.0, "mu": 0.05, "v": 0.0001,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    return _update(data, changes)


def _gamma(**changes):
    data = {"F": F, "M": M, "L": L, "H": [H1, H2], "model": "gamma", "tau": 1.0,
            "epsilon": 0.1, "rho": 0.5, "mu_0": 0.1, "mu": 0.05, "gamma_beta": 20.0,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    return _update(data, changes)


def _rainflow(bound, **changes):
    data = {"F": F, "M": M, "L": L, "H": [H1, H2], "model": "rainflow", "bound_method": bound,
            "tau": 1.0, "epsilon": 0.1, "rho": 0.5, "mu_0": 0.1, "mu": 0.05,
            "C_M": 1.0, "C_R": 2.0, "C_rep": 3.0, "C_D": 0.0}
    if bound in ("cantelli", "bernstein"):
        data["v"] = 0.0001
    if bound in ("hoeffding", "bernstein"):
        data["support"] = 0.05
    if bound == "chernoff":
        data.update(cgf=0.3, s_chernoff=5.0)
    return _update(data, changes)


def _update(data, changes):
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    return data


def _refuse(data, *words):
    """load_config raises ValueError, and its message contains every word."""
    with pytest.raises(ValueError) as info:
        load_config(data)
    for word in words:
        assert word in str(info.value), f"{word!r} not in {str(info.value)!r}"
    return str(info.value)


def _quiet(data):
    """load_config with every warning turned into an error: an input that must pass in silence."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return load_config(data)


# ---------------------------------------------------------------------------
# Defaults and key tables
# ---------------------------------------------------------------------------
def test_defaults_without_the_new_keys():
    cfg = load_config(_gauss())
    assert cfg.eligible.shape == (F, M) and cfg.eligible.dtype == bool and cfg.eligible.all()
    for key in ("allow_repair", "allow_replacement"):
        flags = getattr(cfg, key)
        assert flags.shape == (F, L) and flags.dtype == bool and flags.all()
    for key in OFF_KEYS:
        profile = getattr(cfg, key)
        assert profile.shape == (F, L, H2) and not profile.any()
        assert getattr(cfg, f"{key}_trans") is None
    assert cfg.gamma_beta_off.shape == (F, L) and np.isnan(cfg.gamma_beta_off).all()
    for key in OFF_KEYS:
        assert off_profile(cfg, key).shape == (F, L, H1 + H2)


def test_new_keys_are_canonical_and_unknown_keys_still_fail():
    for key in ("eligible", "allow_repair", "allow_replacement", "gamma_beta_off",
                *OFF_KEYS, *(f"{k}_trans" for k in OFF_KEYS)):
        assert key in CANONICAL_KEYS
    _refuse(_gauss(mu_offf=0.0), "unknown key")
    _refuse(_gauss(eligibl=True), "unknown key")


# ---------------------------------------------------------------------------
# eligible
# ---------------------------------------------------------------------------
def test_eligible_flag_and_matrix():
    cfg = load_config(_gauss(eligible=True))
    assert cfg.eligible.all() and cfg.eligible.shape == (F, M)
    matrix = [[True, True], [True, False], [False, True], [True, True]]
    cfg = load_config(_gauss(eligible=matrix))
    assert (cfg.eligible == np.array(matrix)).all() and cfg.eligible.dtype == bool


@pytest.mark.parametrize("value", [[True, True], [[True] * M] * (F - 1), [[[True]] * M] * F])
def test_eligible_wrong_shape(value):
    _refuse(_gauss(eligible=value), "'eligible'", "shape")


@pytest.mark.parametrize("value", [1, "yes", [[1, 0]] * F, [[True, None]] * F])
def test_eligible_entries_are_flags(value):
    _refuse(_gauss(eligible=value), "'eligible'", "true or false")


def test_eligibility_by_maximum_flow_beats_the_count():
    # F = 4 > 2 vehicles needed, but only vehicle 0 may serve either mission: the flow is 1 < 2.
    eligible = [[True, True], [False, False], [False, False], [False, False]]
    msg = _refuse(_gauss(eligible=eligible), "'eligible'", "day k=1", "maximum flow 1 < 2")
    assert re.search(r"j=\[\d(, \d)*\]", msg)


def test_eligibility_names_the_first_failing_day_and_the_missions():
    # Vehicles 1 and 2 may serve mission 1 only; vehicle 0 both. Day 2 needs two vehicles for mission 2.
    eligible = [[True, True], [True, False], [True, False], [False, False]]
    data = _gauss(eligible=eligible, vehicles_per_mission=[[1, 0, 1], [1, 2, 1]])
    msg = _refuse(data, "day k=2", "maximum flow 1 < 2")
    assert "j=[2]" in msg
    # The same eligibility with a feasible demand passes.
    load_config(_gauss(eligible=eligible, vehicles_per_mission=[[1, 1, 1], [1, 1, 1]]))


def test_eligibility_check_runs_on_the_transitory_demand():
    eligible = [[True, True], [True, False], [True, False], [False, False]]
    data = _gauss(eligible=eligible, vehicles_per_mission=[[1, 1, 1], [1, 1, 1]],
                  vehicles_per_mission_trans=[[0, 0], [2, 2]])
    _refuse(data, "day k=1", "j=[2]")


# ---------------------------------------------------------------------------
# allow_repair, allow_replacement
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["allow_repair", "allow_replacement"])
def test_flag_shapes(key):
    cfg = load_config(_gauss(**{key: False}))
    assert not getattr(cfg, key).any() and getattr(cfg, key).shape == (F, L)
    cfg = load_config(_gauss(**{key: [True, False]}))
    assert (getattr(cfg, key) == np.array([[True, False]] * F)).all()
    cells = [[True, False], [False, True], [True, True], [False, False]]
    cfg = load_config(_gauss(**{key: cells}))
    assert (getattr(cfg, key) == np.array(cells)).all()
    assert getattr(cfg, key).dtype == bool


@pytest.mark.parametrize("key", ["allow_repair", "allow_replacement"])
def test_flag_errors(key):
    _refuse(_gauss(**{key: [True, False, True]}), f"'{key}'", "shape")
    _refuse(_gauss(**{key: [[True, False]] * (F - 1)}), f"'{key}'", "shape")
    _refuse(_gauss(**{key: "no"}), f"'{key}'", "true or false")
    _refuse(_gauss(**{key: [1, 0]}), f"'{key}'", "true or false")


def test_replacement_checks_run_at_the_cells_where_the_flag_is_true():
    # replacement_v < 0 at component 1 only; the flag is false there.
    cfg = load_config(_gauss(replacement_v=[0.0, -0.5], allow_replacement=[True, False]))
    assert not cfg.allow_replacement[:, 1].any()
    msg = _refuse(_gauss(replacement_v=[0.0, -0.5], allow_replacement=[True, True]),
                  "replacement_v", "l=1")
    assert "i=0" in msg
    # the support constant ignores support_new where the flag is false
    data = _rainflow("bernstein", support_new=[0.4, 0.4], v=0.0001)
    on = load_config(dict(data, allow_replacement=[True, False]))
    assert on.support_const[0, 0] == pytest.approx(0.4)
    assert on.support_const[0, 1] == pytest.approx(0.05)


def test_replacement_as_new_and_ranges_follow_the_cell_flag():
    # replacement_mu is out of range at component 1 only
    data = _gauss(replacement_mu=[0.0, 5.0])
    _refuse(data, "replacement_mu")
    load_config(dict(data, allow_replacement=[True, False]))


# ---------------------------------------------------------------------------
# Off-mission profiles: shapes, expansion
# ---------------------------------------------------------------------------
def test_off_profile_shapes_expand_to_F_L_H2():
    per_l = [0.01, 0.02]
    per_fl = np.arange(F * L).reshape(F, L) / 1000.0
    per_lh = np.arange(L * H2).reshape(L, H2) / 1000.0
    per_flh = np.arange(F * L * H2).reshape(F, L, H2) / 1000.0
    cases = [(0.01, np.full((F, L, H2), 0.01)),
             (per_l, np.broadcast_to(np.array(per_l)[None, :, None], (F, L, H2))),
             (per_fl, np.broadcast_to(per_fl[:, :, None], (F, L, H2))),
             (per_lh, np.broadcast_to(per_lh[None], (F, L, H2))),
             (per_flh, per_flh)]
    for value, expected in cases:
        cfg = load_config(_gauss(mu_off=np.asarray(value).tolist(), v_off=0.0))
        assert cfg.mu_off.shape == (F, L, H2) and cfg.mu_off.dtype == float
        assert np.array_equal(cfg.mu_off, expected)


def test_off_profile_transitory_shapes_expand_to_F_L_H1():
    per_lh = (np.arange(L * H1).reshape(L, H1) + 1) / 1000.0
    cfg = load_config(_gauss(mu_off=0.01, mu_off_trans=per_lh.tolist()))
    assert cfg.mu_off_trans.shape == (F, L, H1)
    assert np.array_equal(cfg.mu_off_trans, np.broadcast_to(per_lh[None], (F, L, H1)))
    cfg = load_config(_gauss(mu_off=0.01, mu_off_trans=0.02))
    assert np.array_equal(cfg.mu_off_trans, np.full((F, L, H1), 0.02))


@pytest.mark.parametrize("key, value", [
    ("mu_off", [0.01] * 3), ("mu_off", [[0.01] * 4] * 2), ("mu_off", np.zeros((F, L, H1)).tolist()),
    ("mu_off_trans", np.zeros((L, H2)).tolist()), ("mu_off_trans", np.zeros((F, L, H2)).tolist())])
def test_off_profile_wrong_shape(key, value):
    _refuse(_gauss(**dict({"mu_off": 0.01}, **{key: value})), f"'{key}'", "shape")


@pytest.mark.parametrize("key", OFF_KEYS)
def test_transitory_off_profile_needs_the_operating_one(key):
    data = _gauss(**{f"{key}_trans": 0.0})
    _refuse(data, f"'{key}_trans' needs the operating profile '{key}'")


def test_transitory_off_profile_needs_the_operating_one_also_where_the_key_does_not_apply():
    _refuse(_gamma(v_off_trans=0.0), "'v_off_trans' needs the operating profile 'v_off'")


def test_off_profiles_are_read_where_the_key_applies():
    # v_off applies at Gaussian cells; at the Gamma cells of a mixed fleet it is ignored
    data = _gauss(model=["gaussian", "gamma"], gamma_beta=20.0, mu_off=0.01, v_off=0.00001,
                  gamma_beta_off=20.0)
    cfg = load_config(data)
    assert (cfg.v_off[:, 0] == 0.00001).all() and not cfg.v_off[:, 1].any()
    assert (cfg.mu_off == 0.01).all()


def test_off_profile_given_cell_by_cell_where_it_does_not_apply_warns():
    data = _gauss(model=["gaussian", "gamma"], gamma_beta=20.0, mu_off=0.01, gamma_beta_off=20.0,
                  v_off=[[0.00001, 0.00001]] * F)
    with pytest.warns(UserWarning, match="v_off"):
        cfg = load_config(data)
    assert not cfg.v_off[:, 1].any()


def test_off_profile_null_and_infinite_entries():
    _refuse(_gauss(mu_off=[0.01, None]), "'mu_off'", "null", "l=1")
    _refuse(_gauss(mu_off=[0.01, float("inf")]), "'mu_off'", "finite")
    _refuse(_gauss(mu_off=[0.01, "a"]), "'mu_off'", "number")


# ---------------------------------------------------------------------------
# off_profile: the phase lookup
# ---------------------------------------------------------------------------
def test_off_profile_without_a_transitory_profile():
    values = np.array([0.01, 0.02, 0.03])
    cfg = load_config(_gauss(mu_off=np.tile(values, (L, 1)).tolist(), v_off=0.0))
    out = off_profile(cfg, "mu_off")
    assert out.shape == (F, L, H1 + H2)
    # days 1..H1 repeat the operating profile cyclically, days H1+1..T are the operating profile
    expected = np.concatenate([values[np.arange(H1) % H2], values])
    assert np.array_equal(out[2, 1], expected)


def test_off_profile_with_a_transitory_profile():
    values = np.array([0.01, 0.02, 0.03])
    trans = np.array([0.04, 0.05])
    cfg = load_config(_gauss(mu_off=np.tile(values, (L, 1)).tolist(),
                             mu_off_trans=np.tile(trans, (L, 1)).tolist()))
    out = off_profile(cfg, "mu_off")
    assert np.array_equal(out[0, 0], np.concatenate([trans, values]))
    assert out.base is None or out is not cfg.mu_off          # a new array, not a view of the field


def test_off_profile_of_an_absent_key_is_zero_and_unknown_key_fails():
    cfg = load_config(_gauss())
    assert not off_profile(cfg, "support_off").any()
    with pytest.raises(ValueError, match="not an off-mission profile"):
        off_profile(cfg, "mu")


# ---------------------------------------------------------------------------
# Off-mission checks
# ---------------------------------------------------------------------------
def test_mu_off_range():
    _refuse(_gauss(mu_off=-0.01), "'mu_off'", "0 <= mu_off < tau", "cell (i=0, l=0)")
    _refuse(_gauss(mu_off=1.0), "'mu_off'", "0 <= mu_off < tau")
    _refuse(_gauss(mu_off=0.01, mu_off_trans=1.2), "'mu_off_trans'", "0 <= mu_off < tau")
    load_config(_gauss(mu_off=0.999, v_off=0.0))


def test_mu_off_range_names_the_cell():
    values = np.zeros((F, L, H2))
    values[2, 1, 1] = -0.5
    _refuse(_gauss(mu_off=values.tolist()), "cell (i=2, l=1)", "mu_off")


@pytest.mark.parametrize("key, data", [
    ("v_off", _gauss(mu_off=0.01)),
    ("support_off", _rainflow("hoeffding", mu_off=0.01)),
    ("cgf_off", _rainflow("chernoff", mu_off=0.01))])
def test_spread_off_must_be_nonnegative(key, data):
    _refuse(dict(data, **{key: -0.001}), f"'{key}'", ">= 0")
    _refuse(dict(data, **{key: 0.0001, f"{key}_trans": -0.001}), f"'{key}_trans'", ">= 0")


def test_spread_off_is_zero_where_mu_off_is_zero():
    _refuse(_gauss(v_off=0.0001), "'v_off'", "must be 0 where the mean increment 'mu_off' is 0")
    _refuse(_rainflow("hoeffding", support_off=0.01), "'support_off'", "'mu_off' is 0")
    # zero in the transitory phase only: the lookup is what counts
    data = _gauss(mu_off=[[0.05] * 3] * L, v_off=[[0.0001] * 3] * L,
                  mu_off_trans=0.0, v_off_trans=0.0001)
    _refuse(data, "'v_off'", "'mu_off' is 0")
    load_config(_gauss(mu_off=[[0.05] * 3] * L, v_off=[[0.0001] * 3] * L, mu_off_trans=0.0,
                       v_off_trans=0.0))


def test_gaussian_off_mission_mean_covers_three_sigma():
    _refuse(_gauss(mu_off=0.01, v_off=0.0002), "'v_off'", "mu_off >= 3*sqrt(v_off)")
    load_config(_gauss(mu_off=0.03, v_off=0.0001))       # mu = 3 sqrt(v) passes
    # it is read in the transitory phase too
    _refuse(_gauss(mu_off=0.03, v_off=0.0001, mu_off_trans=0.01, v_off_trans=0.0002), "'v_off'")


def test_bernstein_off_mission_variance_bound():
    ok = _rainflow("bernstein", mu_off=0.01, v_off=0.0001, support_off=0.03)
    load_config(ok)
    _refuse(dict(ok, v_off=0.0003), "'v_off'", "v_off <= support_off^2/4")
    _refuse(dict(ok, support_off=0.01), "'v_off'", "support_off^2/4")


def test_chernoff_off_mission_cgf_bound():
    ok = _rainflow("chernoff", mu_off=0.01, cgf_off=0.06)
    load_config(ok)
    _refuse(dict(ok, cgf_off=0.04), "'cgf_off'", "cgf_off >= s_chernoff*mu_off")


# ---------------------------------------------------------------------------
# gamma_beta_off
# ---------------------------------------------------------------------------
def test_gamma_beta_off_is_required_where_mu_off_is_positive():
    _refuse(_gamma(mu_off=0.01), "'gamma_beta_off'", "given, finite and > 0")
    _refuse(_gamma(mu_off=0.01, gamma_beta_off=0.0), "'gamma_beta_off'", "> 0")
    _refuse(_gamma(mu_off=0.01, gamma_beta_off=-1.0), "'gamma_beta_off'", "> 0")
    _refuse(_gamma(mu_off=0.01, gamma_beta_off=float("inf")), "'gamma_beta_off'", "finite")
    cfg = load_config(_gamma(mu_off=0.01, gamma_beta_off=[10.0, 20.0]))
    assert np.array_equal(cfg.gamma_beta_off, np.tile([10.0, 20.0], (F, 1)))


def test_gamma_beta_off_is_not_needed_where_mu_off_is_zero():
    cfg = load_config(_gamma())
    assert np.isnan(cfg.gamma_beta_off).all()
    # positive at component 1 only: the component 0 needs no rate
    mu_off = np.zeros((F, L, H2))
    mu_off[:, 1, :] = 0.01
    _refuse(_gamma(mu_off=mu_off.tolist()), "gamma_beta_off", "cell (i=0, l=1)")
    load_config(_gamma(mu_off=mu_off.tolist(), gamma_beta_off=[None, 20.0]))


def test_gamma_replacement_cap_reads_the_off_mission_rate():
    # A small off-mission rate lowers the cap on replacement_mu (Eq. gm_betastar).
    base = _gamma(replacement_mu=0.5, gamma_beta_new=20.0, mu_off=0.01, gamma_beta_off=20.0)
    load_config(base)
    _refuse(dict(base, gamma_beta_off=0.5), "replacement_mu", "Gamma cap")


# ---------------------------------------------------------------------------
# Repair and replacement flags: the loop check
# ---------------------------------------------------------------------------
def _no_loss(**changes):
    """A fleet whose cells cannot lose damage: no replacement, no repair."""
    return _gauss(allow_replacement=False, allow_repair=False, **changes)


def test_cell_that_cannot_lose_damage_with_positive_mu_off_is_refused():
    msg = _refuse(_no_loss(mu_off=0.01, v_off=0.0), "cell (i=0, l=0)", "'mu_off'", "k=3",
                  "loop rows")
    assert "operating phase" in msg
    # only the transitory phase has mu_off > 0: no error
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        load_config(_no_loss(mu_off=0.0, mu_off_trans=0.01, v_off=0.0, v_off_trans=0.0))


def test_the_loop_check_is_per_cell():
    # component 0 cannot lose damage and has mu_off > 0 on one day; component 1 can
    mu_off = np.zeros((F, L, H2))
    mu_off[1, 0, 2] = 0.01
    data = _gauss(mu_off=mu_off.tolist(), allow_replacement=[False, True], allow_repair=False)
    _refuse(data, "cell (i=1, l=0)", "k=5")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        load_config(dict(data, allow_replacement=True))


def test_repair_that_can_lose_damage():
    kw = dict(allow_replacement=False, mu_off=0.01, v_off=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        load_config(_gauss(allow_repair=True, **kw))                       # ARD-inf, not Wiener
        load_config(_gauss(allow_repair=True, repair_model="ard1", rho=1.0, **kw))
    _refuse(_gauss(allow_repair=True, repair_model="ard1", **kw), "'mu_off'", "loop rows")
    wiener = dict(model="wiener", sigma=0.01, **kw)
    _refuse(_gauss(allow_repair=True, v=None, **wiener), "'mu_off'", "loop rows")


def test_warning_when_a_cell_that_cannot_lose_damage_may_serve_a_mission():
    with pytest.warns(UserWarning, match=r"cannot lose damage.*cell \(i=0, l=0\)"):
        load_config(_no_loss())
    # no warning where the cell can lose damage
    _quiet(_gauss())
    _quiet(_gauss(allow_replacement=False))                                # repair, ARD-inf
    # no warning without a mission with mu > 0 in the operating phase
    _quiet(_no_loss(mu=0.0, v=0.0))
    # a vehicle without eligible missions cannot serve one: only the other vehicles warn
    eligible = [[False, False], [False, False], [False, False], [True, True]]
    with pytest.warns(UserWarning, match=r"2 cell\(s\).*\(i=3, l=0\)") as record:
        load_config(_no_loss(eligible=eligible, mu=[0.05, 0.0], v=[0.0001, 0.0],
                             vehicles_per_mission=[[1, 1, 1], [0, 0, 0]]))
    assert len(record) >= 1


def test_no_warning_when_the_demand_of_the_missions_with_mu_is_zero():
    data = _no_loss(mu=[0.05, 0.0], v=[0.0001, 0.0], vehicles_per_mission=[[0, 0, 0], [1, 1, 1]])
    _quiet(data)


# ---------------------------------------------------------------------------
# Bernstein support constant
# ---------------------------------------------------------------------------
def test_support_const_includes_the_off_mission_width():
    data = _rainflow("bernstein", support_0=0.01)
    assert load_config(data).support_const[0, 0] == pytest.approx(0.05)
    with_off = dict(data, mu_off=0.01, v_off=0.0001, support_off=0.08)
    assert load_config(with_off).support_const[0, 0] == pytest.approx(0.08)
    # the maximum runs over the days of both phases: a transitory width counts
    with_trans = dict(data, mu_off=0.01, v_off=0.0001, support_off=0.02,
                      mu_off_trans=0.01, v_off_trans=0.0001, support_off_trans=0.07)
    assert load_config(with_trans).support_const[0, 0] == pytest.approx(0.07)
    # a width below the mission widths changes nothing
    low = dict(data, mu_off=0.01, v_off=0.0001, support_off=0.02)
    assert load_config(low).support_const[0, 0] == pytest.approx(0.05)


def test_off_mission_width_enters_the_bernstein_constant_check():
    # tau > 2 ln(1/epsilon) b / 3 fails once b is large enough
    data = _rainflow("bernstein", tau=0.1, mu=0.001, mu_0=0.01, v=0.0000001,
                     mu_off=0.001, v_off=0.0000001, support_off=0.001)
    load_config(data)
    _refuse(dict(data, support_off=0.1, v_off=0.0), "'tau'", "support constant")


def test_support_const_is_nan_off_the_bernstein_cells():
    cfg = load_config(_gauss(mu_off=0.01, v_off=0.0))
    assert np.isnan(cfg.support_const).all()
