"""Monte Carlo replay validator for every degradation model (spec, "Monte Carlo replay validator").

The saved schedule stays fixed. In each run, the initial damage, every mission increment, every
off-mission term and every replacement draw of a cell are independent draws from the law that
the model of the cell assumes. The sampled damage follows the repair law of the cell and the
replacements of the schedule. A run fails if a sampled damage exceeds the threshold ``tau`` of
its cell after some day. The observed failure rate of the worst day of a cell is compared with
the ``epsilon`` of the cell.

Laws of the terms (mean ``a``, variance ``w``; the inputs of the model sections):

====================  =======================================================================
Gaussian              ``N(a, w)``; initial damage ``N(mu_0, v_0)``, replacement ``N(mu_new, v_new)``
Inverse Gaussian      ``IG(a, a / eta)``; a replacement draw likewise
Wiener                the mean is deterministic (it follows the repair law); the noise starts as
                      ``N(0, v_0)``, gains ``N(0, sigma^2)`` on a mission day, is not changed by a
                      repair and restarts as ``N(0, v_new)`` at a replacement
Gamma                 ``Gamma(beta a, beta)`` (the validator of ``gamma_stochastic_validator``)
Rainflow, Cantelli    ``Gamma`` with the mean and the variance of the term (non-negative, A0)
and Bernstein
Rainflow, Markov,     refused: the input holds the mean and the width, or a CGF at one point, not
Hoeffding, Chernoff   one law, and the input holds no samples of the increments
====================  =======================================================================

Under ARD1 the initial damage splits at the starting anchor: two independent terms (Gaussian,
Gamma and Gamma-matched rainflow) or the fractions ``g/s`` and ``1 - g/s`` of one draw (inverse
Gaussian). The replacement draw is the new anchor. The repair law of a sampled damage is
``D <- (1 - rho) D`` (ARDinf) or ``D <- g + (1 - rho)(D - g)``, ``g <- D`` (ARD1). A cell of a model
that is refused is excluded from the report (``excluded_cells`` with the reason), or raises
``ValueError`` with ``on_unsupported="raise"``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.stats import beta as beta_distribution

from fleet_management.config import FleetConfig, _integer, _number
from fleet_management.degradation_model.gamma_utils.gamma_replay_validator import (
    _binary,
    _check_tolerance,
    _finish,
    cell_days,
    cell_event,
    gamma_cycle_data,
)
from fleet_management.greedy_warm_start import _profiles
from fleet_management.validation.tolerance import (
    binary_tolerance,
    report_tolerance,
    resolve_tolerance,
)

SUPPORTED = ("gaussian", "inverse_gaussian", "wiener", "gamma", "rainflow")
_RAINFLOW_BOUNDS = ("cantelli", "bernstein")


class UnsupportedCell(ValueError):
    """A cell whose model has no sampling law (its message gives the reason)."""


def _upper(failures: int, repetitions: int, confidence_level: float) -> float:
    """One-sided Clopper--Pearson upper bound of a binomial rate."""
    if failures >= repetitions:
        return 1.0
    return float(beta_distribution.ppf(confidence_level, failures + 1, repetitions - failures))


def _lower(failures: int, repetitions: int, confidence_level: float) -> float:
    """One-sided Clopper--Pearson lower bound of a binomial rate."""
    if failures <= 0:
        return 0.0
    return float(beta_distribution.ppf(1.0 - confidence_level, failures,
                                       repetitions - failures + 1))


# ---------------------------------------------------------------------------
# Laws of a term
# ---------------------------------------------------------------------------
def _gamma_term(rng, mean: float, rate: float, size: int) -> np.ndarray:
    """Gamma draws of mean ``mean`` and rate ``rate``; a zero mean gives zeros, no rate a constant."""
    if mean <= 0.0:
        return np.zeros(size)
    if math.isnan(rate):
        return np.full(size, float(mean))
    return rng.gamma(shape=mean * rate, scale=1.0 / rate, size=size)


def _moment_gamma_term(rng, mean: float, variance: float, size: int) -> np.ndarray:
    """Gamma draws with the given mean and variance; a zero variance gives the constant."""
    if mean <= 0.0:
        return np.zeros(size)
    if not variance > 0.0:
        return np.full(size, float(mean))
    return rng.gamma(shape=mean * mean / variance, scale=variance / mean, size=size)


def _normal_term(rng, mean: float, variance: float, size: int) -> np.ndarray:
    """Normal draws; a zero variance gives the constant."""
    if not variance > 0.0:
        return np.full(size, float(mean))
    return rng.normal(float(mean), math.sqrt(variance), size)


def _ig_term(rng, mean: float, eta: float, size: int) -> np.ndarray:
    """``IG(mean, mean / eta)`` draws (the shape is ``mean / eta``); a zero mean gives zeros."""
    if mean <= 0.0:
        return np.zeros(size)
    return rng.wald(float(mean), float(mean) / eta, size)


class _CellLaw:
    """The sampler of one cell: initial damage, replacement, mission and off-mission terms.

    ``initial`` and ``replacement`` return ``(state, latch, noise)``; ``increment`` and ``off``
    return ``(d_state, d_noise)``, ``d_noise`` is ``None`` except for a Wiener cell, whose
    ``noise`` is the part of the damage that a repair does not change.
    """

    def __init__(self, cfg: FleetConfig, i: int, l: int, profiles: dict):
        self.i, self.l = i, l
        model = str(cfg.model[i, l])
        bound = str(cfg.bound_method[i, l])
        self.model = model
        self.ard1 = str(cfg.repair_model[i, l]) == "ard1"
        self.rho = float(cfg.rho[i, l])
        self.tau = float(cfg.tau[i, l])
        self.epsilon = float(cfg.epsilon[i, l])
        self.mu_0 = float(cfg.mu_0[i, l])
        self.g_0 = float(cfg.anchor_mu_0[i, l]) if self.ard1 else 0.0
        self.mu_new = float(cfg.replacement_mu[i, l])
        self.mu_inc = profiles["mu"][i, l]                    # (M, T)
        self.mu_off = profiles["mu_off"][i, l]                # (T,)
        self.wiener = model == "wiener"
        if model not in SUPPORTED:
            raise UnsupportedCell(f"the model {model!r} has no sampling law")
        if model == "rainflow" and bound not in _RAINFLOW_BOUNDS:
            raise UnsupportedCell(
                f"the rainflow bound {bound!r} gives the mean and the width of an increment, "
                "or a CGF at one point, not one law, and the input holds no samples of the "
                "increments; use the bound 'cantelli' or 'bernstein' (mean and variance) to "
                "sample with a Gamma law of that mean and variance")
        if model == "gamma":
            self.beta_inc = profiles["gamma_beta"][i, l]
            self.beta_off = float(cfg.gamma_beta_off[i, l])
            self.beta_0 = float(cfg.gamma_beta_0[i, l])
            self.beta_new = float(cfg.gamma_beta_new[i, l])
        elif model in ("gaussian", "rainflow"):
            self.v_inc = profiles["v"][i, l]
            self.v_off = profiles["v_off"][i, l]
            self.v_0 = float(cfg.v_0[i, l])
            self.v_new = float(cfg.replacement_v[i, l])
            self.g_v0 = float(cfg.anchor_v_0[i, l]) if self.ard1 else 0.0
        elif model == "inverse_gaussian":
            self.eta = float(cfg.eta[i, l])
        else:                                                 # wiener
            self.sigma2 = float(cfg.sigma[i, l]) ** 2
            self.v_0 = float(cfg.v_0[i, l])
            self.v_new = float(cfg.replacement_v[i, l])

    # -- terms of the damage ------------------------------------------------
    def _two_terms(self, rng, mean: float, anchor: float, variance: float, anchor_variance: float,
                   size: int):
        """The damage ``N(mean, variance)`` (or its law of the model) and its latch under ARD1."""
        if self.model == "gamma":
            rate = self.beta_0
            if not self.ard1:
                return _gamma_term(rng, mean, rate, size), np.zeros(size)
            latch = _gamma_term(rng, anchor, rate, size)
            return latch + _gamma_term(rng, mean - anchor, rate, size), latch
        if self.model == "inverse_gaussian":
            state = _ig_term(rng, mean, self.eta, size)
            latch = state * (anchor / mean) if self.ard1 and mean > 0.0 else np.zeros(size)
            return state, latch
        term = _normal_term if self.model == "gaussian" else _moment_gamma_term
        if not self.ard1:
            return term(rng, mean, variance, size), np.zeros(size)
        latch = term(rng, anchor, anchor_variance, size)
        return latch + term(rng, mean - anchor, variance - anchor_variance, size), latch

    def initial(self, rng, size: int):
        if self.wiener:
            noise = _normal_term(rng, 0.0, self.v_0, size)
            return np.full(size, self.mu_0), np.full(size, self.g_0), noise
        variance = getattr(self, "v_0", 0.0)
        state, latch = self._two_terms(rng, self.mu_0, self.g_0, variance,
                                       getattr(self, "g_v0", 0.0), size)
        return state, latch, np.zeros(size)

    def replacement(self, rng, size: int):
        if self.wiener:
            noise = _normal_term(rng, 0.0, self.v_new, size)
            state = np.full(size, self.mu_new)
            return state, state.copy(), noise
        if self.model == "gamma":
            state = _gamma_term(rng, self.mu_new, self.beta_new, size)
        elif self.model == "inverse_gaussian":
            state = _ig_term(rng, self.mu_new, self.eta, size)
        elif self.model == "gaussian":
            state = _normal_term(rng, self.mu_new, self.v_new, size)
        else:
            state = _moment_gamma_term(rng, self.mu_new, self.v_new, size)
        return state, state.copy(), np.zeros(size)

    def increment(self, rng, size: int, j: int, k: int):
        mean = float(self.mu_inc[j, k])
        if self.model == "gamma":
            return _gamma_term(rng, mean, float(self.beta_inc[j, k]), size), None
        if self.model == "inverse_gaussian":
            return _ig_term(rng, mean, self.eta, size), None
        if self.wiener:
            return np.full(size, mean), _normal_term(rng, 0.0, self.sigma2, size)
        variance = float(self.v_inc[j, k])
        if self.model == "gaussian":
            return _normal_term(rng, mean, variance, size), None
        return _moment_gamma_term(rng, mean, variance, size), None

    def off(self, rng, size: int, k: int):
        mean = float(self.mu_off[k])
        if self.model == "gamma":
            return _gamma_term(rng, mean, self.beta_off, size), None
        if self.model == "inverse_gaussian":
            return _ig_term(rng, mean, self.eta, size), None
        if self.wiener:
            return np.full(size, mean), None
        variance = float(self.v_off[k])
        if self.model == "gaussian":
            return _normal_term(rng, mean, variance, size), None
        return _moment_gamma_term(rng, mean, variance, size), None


def validate_replay_mc(
    cfg: FleetConfig,
    result: dict,
    *,
    repetitions: int = 100_000,
    random_seed: int = 20260908,
    maximum_schedule_failure_rate: float | None = None,
    confidence_level: float = 0.95,
    batch_size: int = 20_000,
    tolerance: float | None = None,
    models: tuple[str, ...] | None = None,
    on_unsupported: str = "exclude",
    check_epsilon: bool = True,
    raise_on_failure: bool = False,
    _validator_name: str = "Monte Carlo replay validator",
    _reason: str = "no sampling law is specified for the model",
) -> dict[str, Any]:
    """Replay one fixed schedule under independent draws of the law of each cell's model.

    ``models`` limits the cells to those models (default: every supported one). A cell whose
    model is refused (``UnsupportedCell``) is excluded, with the reason in ``excluded_cells``,
    or, with ``on_unsupported="raise"``, raises ``ValueError``; if no cell is left the call raises
    ``ValueError``. The report holds, per cell, the failure rate of the schedule and of the worst
    day with the Clopper--Pearson bounds, and the comparison of the worst day with ``epsilon``:
    ``epsilon_met`` (the observed rate is at most ``epsilon``) and
    ``epsilon_exceeded_with_confidence`` (the lower confidence bound is above ``epsilon``).
    With ``check_epsilon`` (default) ``valid`` is also false when some cell exceeds ``epsilon``
    with confidence. The tolerance only decides whether the saved binaries are binary (the
    polish of the validators rounds them, so nothing else is read from the saved states).
    """
    repetitions = _integer(repetitions, "repetitions")
    random_seed = _integer(random_seed, "random_seed")
    batch_size = _integer(batch_size, "batch_size")
    confidence_level = _number(confidence_level, "confidence_level")
    if maximum_schedule_failure_rate is not None:
        maximum_schedule_failure_rate = _number(
            maximum_schedule_failure_rate, "maximum_schedule_failure_rate")
    if random_seed < 0:
        raise ValueError("random_seed must be a non-negative integer.")
    if repetitions <= 0:
        raise ValueError("repetitions must be positive.")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if not 0.0 < confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1).")
    if maximum_schedule_failure_rate is not None and not (
        0.0 <= maximum_schedule_failure_rate <= 1.0
    ):
        raise ValueError("maximum_schedule_failure_rate must lie in [0, 1].")
    if on_unsupported not in ("exclude", "raise"):
        raise ValueError("on_unsupported must be 'exclude' or 'raise'.")
    _check_tolerance(tolerance)
    single = resolve_tolerance(cfg, tolerance)
    tol_binary = binary_tolerance(cfg, single)

    started = time.perf_counter()
    F, M, L, T = cfg.F, cfg.M, cfg.L, cfg.T
    states = (F, L, T)
    names = result.get("model")
    names = np.asarray(cfg.model).astype(str) if names is None else np.asarray(names).astype(str)
    if names.shape != (F, L) or (names != np.asarray(cfg.model).astype(str)).any():
        raise ValueError("result 'model' differs from the input.")
    allowed = SUPPORTED if models is None else tuple(models)
    profiles = _profiles(cfg)
    laws: dict[tuple[int, int], _CellLaw] = {}
    excluded_cells = []
    for i in range(F):
        for l in range(L):
            model = str(names[i, l])
            reason = None
            if model not in allowed:
                reason = _reason
            else:
                try:
                    laws[i, l] = _CellLaw(cfg, i, l, profiles)
                except UnsupportedCell as error:
                    if on_unsupported == "raise":
                        raise ValueError(f"cell (i={i}, l={l}): {error}.") from error
                    reason = str(error)
            if reason is not None:
                excluded_cells.append({"i": i, "l": l, "component": cfg.component_names[l],
                                       "model": model, "reason": reason})
    cells = list(laws)
    if not cells:
        raise ValueError("no cell of the configuration has a model that can be sampled"
                         + (f" ({excluded_cells[0]['reason']})" if excluded_cells else "") + ".")

    x = _binary(result, "x", (F, M + 1, T), tol_binary)
    m = _binary(result, "m", states, tol_binary)
    r = _binary(result, "r", states, tol_binary, optional=True)
    data = gamma_cycle_data(cfg, result, cells, tol_binary)
    days = {cell: cell_days(cfg, *cell, data) for cell in cells}

    rng = np.random.default_rng(random_seed)
    schedule_failures = 0
    cell_failure_counts = {cell: 0 for cell in cells}
    step_failure_counts = {cell: np.zeros(len(days[cell]), dtype=np.int64) for cell in cells}
    maximum_damage = {cell: 0.0 for cell in cells}
    maximum_excess = {cell: 0.0 for cell in cells}

    for first in range(0, repetitions, batch_size):
        size = min(batch_size, repetitions - first)
        batch_failed = np.zeros(size, dtype=bool)

        for i, l in cells:
            law = laws[i, l]
            state, latch, noise = law.initial(rng, size)
            cell_failed = np.zeros(size, dtype=bool)
            remaining = max(0.0, 1.0 - law.rho)

            for step, (k, c) in enumerate(days[i, l]):
                event = cell_event(x, m, r, data, i, l, k, c)
                if event == "replacement":
                    state, latch, noise = law.replacement(rng, size)
                elif event == "repair":
                    state = (latch + remaining * (state - latch) if law.ard1
                             else remaining * state)
                    if law.ard1:
                        latch = state.copy()
                elif event == "mission":
                    for j0 in np.flatnonzero(x[i, 1:, k]):
                        d_state, d_noise = law.increment(rng, size, int(j0), k)
                        state = state + d_state
                        if d_noise is not None:
                            noise = noise + d_noise
                else:                                 # idle: the off-mission term
                    d_state, d_noise = law.off(rng, size, k)
                    state = state + d_state
                    if d_noise is not None:
                        noise = noise + d_noise

                damage = state + noise
                failed = damage > law.tau
                step_failure_counts[i, l][step] += int(np.count_nonzero(failed))
                cell_failed |= failed
                batch_failed |= failed
                maximum_damage[i, l] = max(maximum_damage[i, l], float(np.max(damage)))
                maximum_excess[i, l] = max(
                    maximum_excess[i, l], max(0.0, float(np.max(damage - law.tau))))

            cell_failure_counts[i, l] += int(np.count_nonzero(cell_failed))

        schedule_failures += int(np.count_nonzero(batch_failed))

    schedule_rate = schedule_failures / repetitions
    schedule_upper = _upper(schedule_failures, repetitions, confidence_level)
    target = maximum_schedule_failure_rate
    observed_target_met = target is None or schedule_rate <= target
    confidence_target_met = target is None or schedule_upper <= target

    cell_results = []
    for i, l in cells:
        law = laws[i, l]
        step_rates = step_failure_counts[i, l] / repetitions
        worst_step = int(np.argmax(step_rates))
        failures = cell_failure_counts[i, l]
        worst_failures = int(step_failure_counts[i, l][worst_step])
        worst_k, worst_c = days[i, l][worst_step]
        lower = _lower(worst_failures, repetitions, confidence_level)
        cell_results.append({
            "i": i,
            "l": l,
            "component": cfg.component_names[l],
            "repair_model": str(cfg.repair_model[i, l]),
            "threshold": law.tau,
            "analytical_epsilon": law.epsilon,
            "failed_replays": failures,
            "failure_rate": failures / repetitions,
            "failure_rate_upper_confidence_bound": _upper(failures, repetitions, confidence_level),
            "worst_time_step": worst_k,
            "worst_step_failures": worst_failures,
            "worst_step_failure_rate": float(step_rates[worst_step]),
            "worst_step_upper_confidence_bound": _upper(worst_failures, repetitions,
                                                        confidence_level),
            "maximum_sampled_damage": maximum_damage[i, l],
            "maximum_threshold_excess": maximum_excess[i, l],
        })
        if check_epsilon:
            cell_results[-1].update({
                "model": law.model,
                "worst_step_lower_confidence_bound": lower,
                "epsilon_met": bool(step_rates[worst_step] <= law.epsilon),
                "epsilon_exceeded_with_confidence": bool(lower > law.epsilon),
            })
        if data is not None and (i, l) in data["multi"]:
            cell_results[-1]["worst_cycle"] = worst_c      # 1-based; None in the transitory phase

    epsilon_ok = not (check_epsilon and any(c["epsilon_exceeded_with_confidence"]
                                            for c in cell_results))
    report = {
        "validator": _validator_name,
        "mode": "stochastic",
        "valid": bool(observed_target_met and epsilon_ok),
        "repetitions": repetitions,
        "random_seed": random_seed,
        "maximum_schedule_failure_rate": target,
        "confidence_level": confidence_level,
        "batch_size": batch_size,
        "tolerance": report_tolerance(cfg, single),
        "scope": "Gamma cells only" if allowed == ("gamma",) else
                 "cells of the models: " + ", ".join(sorted({laws[c].model for c in cells})),
        "complete_fleet_validation": not excluded_cells,
        "excluded_cells": excluded_cells,
        "schedule": {
            "failed_replays": schedule_failures,
            "failure_rate": schedule_rate,
            "failure_rate_upper_confidence_bound": schedule_upper,
            "maximum_failure_rate": target,
            "observed_target_met": bool(observed_target_met),
            "confidence_qualified_target_met": bool(confidence_target_met),
        },
        "cells": cell_results,
        "timing": {"validation_wall_seconds": time.perf_counter() - started},
    }
    return _finish(report, None, raise_on_failure)
