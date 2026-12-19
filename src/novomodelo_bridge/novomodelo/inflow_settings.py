"""The ``config.json`` settings that decide what the inflow scenarios mean."""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping

SCHEMES = ("in_sample", "out_of_sample", "external", "historical")
SELECTIONS = ("sampled", "enumerated", "replay")
RESIDUAL_DISTRIBUTIONS = ("normal", "lognormal_3p")


@dataclasses.dataclass(frozen=True)
class InflowScenarioSettings:
    """The inflow scenario scheme of the simulation, its selection, the residual
    distribution and the estimation window of the history.

    ``history_years`` is the inclusive ``(from, to)`` window, ``None`` when the
    whole history file is used.
    """

    scheme: str
    selection: str
    residual_distribution: str
    history_years: tuple[int, int] | None

    @property
    def comparison_valid(self) -> bool:
        """Whether the synthetic side is independent of the history it is
        compared with: ``historical`` and ``external`` replay the history or
        outside scenarios. ``in_sample`` holds with a caveat, the sample being
        limited to the openings of the training."""
        return self.scheme in ("in_sample", "out_of_sample")


def _section(config: Mapping[str, object], *keys: str) -> Mapping[str, object] | None:
    """The object at *keys*, ``None`` when a key on the way is absent."""
    node = config
    for depth, key in enumerate(keys):
        if key not in node:
            return None
        child = node[key]
        if not isinstance(child, Mapping):
            raise ValueError(f"{'.'.join(keys[: depth + 1])} is not a JSON object")
        node = child
    return node


def _choice(
    config: Mapping[str, object],
    keys: tuple[str, ...],
    allowed: Collection[str],
    default: str,
) -> str:
    section = _section(config, *keys[:-1])
    value = default if section is None else section.get(keys[-1], default)
    path = ".".join(keys)
    if not isinstance(value, str):
        raise ValueError(f"{path} is not a string")
    if value not in allowed:
        raise ValueError(f"{path} is {value!r}, not one of {', '.join(allowed)}")
    return value


def _history_years(config: Mapping[str, object]) -> tuple[int, int] | None:
    window = _section(config, "estimation", "history_years")
    if window is None:
        return None
    years: list[int] = []
    for key in ("from", "to"):
        year = window.get(key)
        if not isinstance(year, int) or isinstance(year, bool):
            raise ValueError(f"estimation.history_years.{key} is not an integer")
        years.append(year)
    first, last = years
    if first > last:
        raise ValueError(
            "estimation.history_years.from is after estimation.history_years.to"
        )
    return first, last


def inflow_scenario_settings(config: Mapping[str, object]) -> InflowScenarioSettings:
    """The inflow scenario settings of a parsed ``config.json``.

    A key the config leaves out has novomodelo's default: ``in_sample``,
    ``sampled``, ``normal`` and no history window. The simulation inherits
    ``training.scenario_source`` as a whole when it has no
    ``simulation.scenario_source``, so one without an ``inflow`` entry means
    ``in_sample`` and not the training scheme, as novomodelo resolves it.

    Raises:
        ValueError: Naming the key. A section on the way to it is not an object,
            a value is not a string (an integer, for the years), a value is not
            one of :data:`SCHEMES`, :data:`SELECTIONS` or
            :data:`RESIDUAL_DISTRIBUTIONS`, or the window has ``from`` after ``to``.
    """
    source = (
        "simulation"
        if _section(config, "simulation", "scenario_source") is not None
        else "training"
    )
    return InflowScenarioSettings(
        scheme=_choice(
            config,
            (source, "scenario_source", "inflow", "scheme"),
            SCHEMES,
            "in_sample",
        ),
        selection=_choice(
            config, ("simulation", "selection", "method"), SELECTIONS, "sampled"
        ),
        residual_distribution=_choice(
            config,
            ("modeling", "inflow_residual", "distribution"),
            RESIDUAL_DISTRIBUTIONS,
            "normal",
        ),
        history_years=_history_years(config),
    )
