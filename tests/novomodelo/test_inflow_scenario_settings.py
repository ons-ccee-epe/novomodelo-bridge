"""Tests for :func:`inflow_scenario_settings`, the inflow scenario settings of a
parsed ``config.json``."""

from __future__ import annotations

import pytest

from novomodelo_bridge.novomodelo.inflow_scenarios import (
    RESIDUAL_DISTRIBUTIONS,
    SCHEMES,
    SELECTIONS,
    InflowScenarioSettings,
    inflow_scenario_settings,
)


def _scheme(scheme: str) -> dict:
    return {"inflow": {"scheme": scheme}}


class TestInflowScenarioSettings:
    def test_empty_config_takes_the_novomodelo_defaults(self) -> None:
        settings = inflow_scenario_settings({})

        assert settings == InflowScenarioSettings(
            scheme="in_sample",
            selection="sampled",
            residual_distribution="normal",
            history_years=None,
        )
        assert settings.comparison_valid is True

    def test_constants_hold_the_accepted_values(self) -> None:
        assert SCHEMES == ("in_sample", "out_of_sample", "external", "historical")
        assert SELECTIONS == ("sampled", "enumerated", "replay")
        assert RESIDUAL_DISTRIBUTIONS == ("normal", "lognormal_3p")

    @pytest.mark.parametrize(
        ("scheme", "valid"),
        [
            ("in_sample", True),
            ("out_of_sample", True),
            ("external", False),
            ("historical", False),
        ],
    )
    def test_comparison_with_the_history_is_valid_only_for_a_synthetic_scheme(
        self, scheme: str, valid: bool
    ) -> None:
        config = {"training": {"scenario_source": _scheme(scheme)}}

        assert inflow_scenario_settings(config).comparison_valid is valid

    def test_the_training_scheme_applies_without_a_simulation_scenario_source(
        self,
    ) -> None:
        config = {"training": {"scenario_source": _scheme("historical")}}

        settings = inflow_scenario_settings(config)

        assert settings.scheme == "historical"
        assert settings.comparison_valid is False

    def test_the_simulation_scenario_source_replaces_the_training_one(self) -> None:
        config = {
            "training": {"scenario_source": _scheme("historical")},
            "simulation": {
                "scenario_source": {"seed": 1, **_scheme("out_of_sample")},
            },
        }

        assert inflow_scenario_settings(config).scheme == "out_of_sample"

    def test_a_simulation_scenario_source_without_inflow_does_not_inherit(
        self,
    ) -> None:
        config = {
            "training": {"scenario_source": _scheme("historical")},
            "simulation": {"scenario_source": {"seed": 1}},
        }

        assert inflow_scenario_settings(config).scheme == "in_sample"

    def test_selection_distribution_and_history_years_are_read(self) -> None:
        config = {
            "modeling": {"inflow_residual": {"distribution": "lognormal_3p"}},
            "simulation": {"selection": {"method": "enumerated"}},
            "estimation": {"history_years": {"from": 1931, "to": 2020}},
        }

        settings = inflow_scenario_settings(config)

        assert settings.residual_distribution == "lognormal_3p"
        assert settings.selection == "enumerated"
        assert settings.history_years == (1931, 2020)

    def test_a_single_year_window_is_accepted(self) -> None:
        config = {"estimation": {"history_years": {"from": 2000, "to": 2000}}}

        assert inflow_scenario_settings(config).history_years == (2000, 2000)

    @pytest.mark.parametrize(
        ("config", "key"),
        [
            (
                {"modeling": {"inflow_residual": {"distribution": "gamma"}}},
                "modeling.inflow_residual.distribution",
            ),
            (
                {"simulation": {"selection": {"method": "exhaustive"}}},
                "simulation.selection.method",
            ),
            (
                {"training": {"scenario_source": _scheme("bootstrap")}},
                "training.scenario_source.inflow.scheme",
            ),
            (
                {"simulation": {"scenario_source": _scheme("bootstrap")}},
                "simulation.scenario_source.inflow.scheme",
            ),
        ],
    )
    def test_a_value_outside_the_accepted_ones_is_refused_by_key(
        self, config: dict, key: str
    ) -> None:
        with pytest.raises(ValueError, match=key):
            inflow_scenario_settings(config)

    @pytest.mark.parametrize(
        ("config", "key"),
        [
            ({"modeling": {"inflow_residual": {"distribution": 3}}}, "distribution"),
            ({"simulation": {"selection": {"method": None}}}, "method"),
            (
                {"training": {"scenario_source": {"inflow": {"scheme": ["x"]}}}},
                "scheme",
            ),
        ],
    )
    def test_a_value_that_is_not_a_string_is_refused_by_key(
        self, config: dict, key: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"{key} is not a string"):
            inflow_scenario_settings(config)

    @pytest.mark.parametrize(
        ("config", "key"),
        [
            ({"modeling": []}, "modeling"),
            ({"modeling": {"inflow_residual": "normal"}}, "modeling.inflow_residual"),
            ({"simulation": None}, "simulation"),
            ({"simulation": {"selection": []}}, "simulation.selection"),
            (
                {"simulation": {"scenario_source": "in_sample"}},
                "simulation.scenario_source",
            ),
            (
                {"training": {"scenario_source": {"inflow": 1}}},
                "training.scenario_source.inflow",
            ),
            (
                {"estimation": {"history_years": [1931, 2020]}},
                "estimation.history_years",
            ),
        ],
    )
    def test_a_section_that_is_not_an_object_is_refused_by_key(
        self, config: dict, key: str
    ) -> None:
        with pytest.raises(ValueError, match=rf"{key} is not a JSON object"):
            inflow_scenario_settings(config)

    @pytest.mark.parametrize(
        ("history_years", "key"),
        [
            ({"from": 2000, "to": 1990}, "estimation.history_years.from"),
            ({"from": "1931", "to": 2020}, "estimation.history_years.from"),
            ({"from": 1931.5, "to": 2020}, "estimation.history_years.from"),
            ({"from": True, "to": 2020}, "estimation.history_years.from"),
            ({"from": 1931, "to": None}, "estimation.history_years.to"),
            ({"from": 1931}, "estimation.history_years.to"),
            ({"to": 2020}, "estimation.history_years.from"),
        ],
    )
    def test_a_history_window_that_is_not_an_ordered_year_pair_is_refused(
        self, history_years: dict, key: str
    ) -> None:
        config = {"estimation": {"history_years": history_years}}

        with pytest.raises(ValueError, match=key):
            inflow_scenario_settings(config)
