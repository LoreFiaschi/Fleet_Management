"""Run option ``relaxation_row_set`` (version 2.4 of the specification).

Every expected outcome comes from spec/spec.tex: the run option table and the paragraph "Relaxation rows".
The option is a subset of {"v1", "v2", "v3"} (default all three); it needs relaxation_rows = true.
The cell is the one of ``tests/test_spec_v21.py``. The tests that build a model need ``gurobipy``.
"""

import pytest

from fleet_management.config import load_config
from test_spec_v21 import _build, _data, _names


def _row_names(ctx):
    return {name: _names(ctx, name + "_") for name in ("v1", "v2", "v3")}


# ---------------------------------------------------------------------------
# The option
# ---------------------------------------------------------------------------
def test_the_default_is_all_three():
    assert load_config(_data()).options["relaxation_row_set"] == ("v1", "v2", "v3")


@pytest.mark.parametrize("value, expected", [
    (["v3"], ("v3",)),
    ("v1,v2", ("v1", "v2")),
    ("v3, v1", ("v1", "v3")),
    (("v2",), ("v2",)),
    (["v1", "v2", "v3"], ("v1", "v2", "v3")),
])
def test_the_values_are_accepted(value, expected):
    cfg = load_config(_data(relaxation_rows=True, relaxation_row_set=value))
    assert cfg.options["relaxation_row_set"] == expected


@pytest.mark.parametrize("value", [[], "", "v4", ["v1", "x"], ["v1", 2], 3, None, True])
def test_other_values_are_refused(value):
    with pytest.raises(ValueError, match="relaxation_row_set"):
        load_config(_data(relaxation_rows=True, relaxation_row_set=value))


@pytest.mark.parametrize("flag", [False, None])
def test_a_set_without_the_relaxation_rows_is_refused(flag):
    changes = {} if flag is None else {"relaxation_rows": flag}
    with pytest.raises(ValueError, match="relaxation_rows"):
        load_config(_data(relaxation_row_set=["v3"], **changes))


def test_the_default_without_the_relaxation_rows_is_accepted():
    assert load_config(_data(relaxation_rows=False)).options["relaxation_row_set"] == ("v1", "v2", "v3")


# ---------------------------------------------------------------------------
# The rows
# ---------------------------------------------------------------------------
def test_the_default_set_gives_the_old_rows():
    _, default = _build(_data(relaxation_rows=True))
    _, explicit = _build(_data(relaxation_rows=True, relaxation_row_set="v1,v2,v3"))
    names = _row_names(default)
    assert all(names[v] for v in ("v1", "v2", "v3"))
    assert names == _row_names(explicit)
    assert default.model.NumConstrs == explicit.model.NumConstrs
    assert default.model.NumVars == explicit.model.NumVars
    default.model.dispose()
    explicit.model.dispose()


@pytest.mark.parametrize("form", ["plus", "drop"])
def test_v3_alone_has_the_v3_rows_and_no_v1_or_v2_rows(form):
    _, full = _build(_data(relaxation_rows=True, v3_form=form))
    _, only = _build(_data(relaxation_rows=True, v3_form=form, relaxation_row_set=["v3"]))
    names = _row_names(only)
    assert names["v1"] == [] and names["v2"] == []
    assert names["v3"] == _row_names(full)["v3"] != []
    only.model.dispose()
    full.model.dispose()


def test_v1_and_v2_have_no_v3_rows():
    _, full = _build(_data(relaxation_rows=True))
    _, part = _build(_data(relaxation_rows=True, relaxation_row_set=["v1", "v2"]))
    names = _row_names(part)
    assert names["v3"] == []
    assert names["v1"] == _row_names(full)["v1"] != []
    assert names["v2"] == _row_names(full)["v2"] != []
    part.model.dispose()
    full.model.dispose()


def test_v2_alone_has_only_the_v2_rows():
    _, full = _build(_data(relaxation_rows=True))
    _, only = _build(_data(relaxation_rows=True, relaxation_row_set=["v2"]))
    names = _row_names(only)
    assert names["v1"] == [] and names["v3"] == []
    assert names["v2"] == _row_names(full)["v2"] != []
    only.model.dispose()
    full.model.dispose()


def test_without_v1_the_carry_row_of_the_mean_is_kept():
    _, only = _build(_data(relaxation_rows=True, relaxation_row_set=["v3"]))
    assert _names(only, "mu_carry_") != []
    only.model.dispose()
