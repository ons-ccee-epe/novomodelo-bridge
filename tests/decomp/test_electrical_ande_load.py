"""Tests for taking the ANDE load out of the load terms of the electrical
cards: idecomp-shaped frames -> ``read_libs_electrical`` -> ``net_ande_load``
-> ``build_generic_outputs`` (tier 1, no ``novomodelo`` import)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import pytest

from novomodelo_bridge.core import diagnostics as dx
from novomodelo_bridge.core.electrical_language import MalformedElectricalExpression
from novomodelo_bridge.core.electrical_translate import EntityTables
from novomodelo_bridge.core.errors import UnsupportedSourceError
from novomodelo_bridge.decomp.converters.electrical_constraints import (
    GenericOutputs,
    build_generic_outputs,
    net_ande_load,
)
from novomodelo_bridge.decomp.converters.libs_electrical import (
    LibsElectricalModel,
    read_libs_electrical,
)
from tests.decomp.conftest import (
    alias,
    alias_valor,
    expressao,
    habilita,
    re_formula,
    re_formula_per_pat,
    re_inequacao,
    re_inequacao_per_pat,
    re_lim_formula,
    regra,
    spelled,
    weekly_calendar,
)

if TYPE_CHECKING:
    import pandas as pd

    type Frames = dict[str, pd.DataFrame]

_CALENDAR = [replace(stage, block_hours=(84.0, 84.0)) for stage in weekly_calendar(2)]

# Submarket codes 1 and 7 both name bus 0, the bus that carries the ANDE load.
_TABLES = EntityTables(
    code_map={"hydros": {6: 0}, "submarkets": {1: 0, 7: 0, 4: 1}},
    machine_sets={},
    contract_kinds={},
    lines=frozenset({(0, 1)}),
    idle={},
)

_ANDE = {"carga_ande": {cell: 3000.0 for cell in [(0, 0), (0, 1), (1, 0), (1, 1)]}}

_ANDE_SUBMARKETS = frozenset({1, 7})


def _model(frames: Frames) -> LibsElectricalModel:
    model = read_libs_electrical(spelled(frames, short=False), _CALENDAR)
    assert model is not None
    return model


def _outputs(model: LibsElectricalModel) -> GenericOutputs:
    return build_generic_outputs(
        model,
        _CALENDAR,
        _TABLES,
        _ANDE,
        reserved=frozenset(),
        taken=frozenset(),
        default_penalty=51000.0,
    )


def _netted(frames: Frames) -> GenericOutputs:
    return _outputs(net_ande_load(_model(frames), _ANDE_SUBMARKETS))


def test_the_load_of_the_ande_bus_excludes_the_ande_load() -> None:
    outputs = _netted(
        {
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", ">=", "0.05*(val_demanda(1) + val_demanda(4))"),
                (102, "ger_usih(6)", "<=", "val_demanda(7)"),
            ),
        }
    )

    assert [record["expression"] for record in outputs.constraints] == [
        "hydro_generation(0) >= 0.05 * ((bus_load_value(0) - @carga_ande) "
        "+ bus_load_value(1))",
        "hydro_generation(0) <= (bus_load_value(0) - @carga_ande)",
    ]


def test_the_system_load_excludes_the_ande_load_in_a_rule_and_a_side() -> None:
    outputs = _netted(
        {
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", "<=", "0.01*val_demanda_sin()"),
            ),
            "restricao_eletrica_regra_ativacao": regra(
                (201, "demanda_sin > 82000 & demanda(1) <= 40000 & demanda(4) > 0")
            ),
            "restricao_eletrica_habilita": habilita((101, 201)),
        }
    )

    (record,) = outputs.constraints
    assert record["expression"] == (
        "hydro_generation(0) <= 0.01 * ((bus_load_value(0) + bus_load_value(1)) "
        "- @carga_ande)"
    )
    assert record["active_when"] == (
        "((bus_load_value(0) + bus_load_value(1)) - @carga_ande) > 82000 "
        "and (bus_load_value(0) - @carga_ande) <= 40000 and bus_load_value(1) > 0"
    )


def test_the_ande_load_is_a_parameter_over_the_cells_that_read_it() -> None:
    outputs = _netted(
        {
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", "<=", "val_demanda(1)"),
            ),
        }
    )

    assert outputs.parameters == [
        {
            "name": "carga_ande",
            "kind": "per_stage_block",
            "block_values": [
                [stage, block, 3000.0] for stage in range(2) for block in range(2)
            ],
        }
    ]


def test_expressions_and_overrides_are_netted() -> None:
    outputs = _netted(
        {
            "expressao_eletrica": expressao((1, "LOAD_SE", "val_demanda(1)")),
            "restricao_eletrica_formula": re_formula((101, "ger_usih(6) - LOAD_SE")),
            "restricao_eletrica_limite_formula_periodo_patamar": re_lim_formula(
                (101, 1, 2, None, -1e31, 100.0)
            ),
            "restricao_eletrica_formula_periodo_patamar": re_formula_per_pat(
                (101, 2, 2, 1, "ger_usih(6) - val_demanda(1)")
            ),
            "restricao_eletrica_inequacao_periodo_patamar": re_inequacao_per_pat(
                (102, 1, 2, 2, "ger_usih(6)", "<=", "val_demanda(1)")
            ),
        }
    )

    # A named expression that reads the load varies by scenario, so it is an
    # expression, not a parameter.
    assert outputs.expressions == [
        {"name": "LOAD_SE", "expression": "(bus_load_value(0) - @carga_ande)"}
    ]
    assert [entry["name"] for entry in outputs.parameters] == ["carga_ande"]
    assert {record["expression"] for record in outputs.constraints} == {
        "hydro_generation(0) - @LOAD_SE",
        "hydro_generation(0) - (bus_load_value(0) - @carga_ande)",
        "hydro_generation(0) <= (bus_load_value(0) - @carga_ande)",
    }


def test_a_demand_term_outside_a_condition_is_netted_and_still_reported() -> None:
    with dx.collect() as sink:
        outputs = _netted(
            {
                "restricao_eletrica_inequacao": re_inequacao(
                    (101, "ger_usih(6)", "<=", "demanda(1)"),
                ),
            }
        )

    assert [record["expression"] for record in outputs.constraints] == [
        "hydro_generation(0) <= (bus_load_value(0) - @carga_ande)"
    ]
    [warning] = [d for d in sink if d.code == "decomp-electrical-demand-in-cmo"]
    assert warning.table is not None
    assert [list(row) for row in warning.table.rows] == [[101, "demanda(1)"]]


def test_a_text_without_the_ande_load_is_kept_verbatim() -> None:
    model = _model(
        {
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", "<=", "2*val_demanda(4)  + 1"),
            ),
        }
    )

    assert net_ande_load(model, _ANDE_SUBMARKETS) == model


def test_without_the_ande_load_the_model_is_unchanged() -> None:
    model = _model(
        {
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", "<=", "val_demanda(1) + val_demanda_sin"),
            ),
        }
    )

    assert net_ande_load(model, frozenset()) is model


@pytest.mark.parametrize(
    "load", ["val_demanda(1, 2)", "val_demanda_sin(2)"], ids=["submarket", "system"]
)
def test_a_load_of_the_ande_bus_at_a_named_block_fails(load: str) -> None:
    model = _model(
        {
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", "<=", load)
            ),
        }
    )

    with pytest.raises(
        MalformedElectricalExpression, match="wrong number of arguments"
    ):
        _outputs(net_ande_load(model, _ANDE_SUBMARKETS))


_KEPT = re_inequacao((101, "ger_usih(6)", "<=", "val_demanda(1)"))


@pytest.mark.parametrize(
    ("frames", "where"),
    [
        (
            {
                "restricao_eletrica_inequacao": re_inequacao(
                    (102, "ger_usih(6)", "<=", "val_demanda(1) +")
                ),
            },
            "restriction 102",
        ),
        (
            {
                "expressao_eletrica": expressao((1, "LOAD_SE", "val_demanda(1) +")),
                "restricao_eletrica_inequacao": _KEPT,
            },
            "expression LOAD_SE",
        ),
        (
            {
                "restricao_eletrica_inequacao": _KEPT,
                "restricao_eletrica_regra_ativacao": regra((201, "demanda_sin >")),
                "restricao_eletrica_habilita": habilita((101, 201)),
            },
            "activation rule 201",
        ),
    ],
    ids=["restriction", "expression", "rule"],
)
def test_a_text_that_does_not_parse_names_where_it_is_written(
    frames: Frames, where: str
) -> None:
    model = _model(frames)

    with pytest.raises(
        MalformedElectricalExpression, match=f"^{where}: electrical expression "
    ):
        net_ande_load(model, _ANDE_SUBMARKETS)


_DECLARED_CARGA_ANDE = {
    "alias": {
        "alias_eletrico": alias((1, "carga_ande")),
        "alias_eletrico_valor_periodo_patamar": alias_valor((1, 1, 2, None, 10.0)),
    },
    "expression": {"expressao_eletrica": expressao((1, "carga_ande", "ger_usih(6)"))},
}


@pytest.mark.parametrize("kind", list(_DECLARED_CARGA_ANDE))
def test_a_netted_load_beside_a_declared_carga_ande_is_not_converted_yet(
    kind: str,
) -> None:
    model = _model(
        {**_DECLARED_CARGA_ANDE[kind], "restricao_eletrica_inequacao": _KEPT}
    )

    with pytest.raises(
        UnsupportedSourceError,
        match=rf"^restriction 101: .* carga_ande as an {kind}\. .* not converted yet",
    ):
        net_ande_load(model, _ANDE_SUBMARKETS)


def test_a_declared_carga_ande_is_read_where_no_load_is_netted() -> None:
    outputs = _netted(
        {
            **_DECLARED_CARGA_ANDE["alias"],
            "restricao_eletrica_inequacao": re_inequacao(
                (101, "ger_usih(6)", "<=", "val_demanda(4) + carga_ande"),
            ),
        }
    )

    assert [record["expression"] for record in outputs.constraints] == [
        "hydro_generation(0) <= bus_load_value(1) + @carga_ande"
    ]
    assert [entry["block_values"] for entry in outputs.parameters] == [
        [[stage, block, 10.0] for stage in range(2) for block in range(2)]
    ]
