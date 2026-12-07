"""Unit tests for the source model initial-conditions converter."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from novomodelo_bridge.core.diagnostics import Severity, collect
from novomodelo_bridge.newave.id_map import NewaveIdMap
from tests.conftest import make_case, make_nw_files, modif_mock
from tests.newave.conftest import (
    _make_confhd_df,
    _make_hidr_cadastro,
    _make_hydro_dger_mock,
    _make_ne_cadastro,
    _make_ne_confhd_df,
    _make_ne_exph_mock,
    _ne_filling_id_map,
)

# ---------------------------------------------------------------------------
# Initial conditions conversion
# ---------------------------------------------------------------------------


class TestConvertInitialConditions:
    def _make_id_map(self) -> NewaveIdMap:
        return NewaveIdMap(
            subsystem_ids=[1],
            hydro_codes=[1, 2],
            thermal_codes=[],
        )

    def test_returns_storage_and_filling_storage(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(_ic_case(tmp_path), self._make_id_map())
        assert "storage" in result
        assert "filling_storage" in result

    def test_storage_values_converted_from_percentage(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(_ic_case(tmp_path), self._make_id_map())
        # New formula: (pct / 100) * (vol_max - vol_min) + vol_min
        # USINA_A: pct=50%, vol_min=100, vol_max=1000
        #   -> (0.50) * (1000 - 100) + 100 = 450 + 100 = 550 hm3.
        # USINA_B: pct=75%, vol_min=50, vol_max=500
        #   -> (0.75) * (500 - 50) + 50 = 337.5 + 50 = 387.5 hm3.
        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        assert storage[0] == pytest.approx(550.0)
        assert storage[1] == pytest.approx(387.5)

    def test_storage_sorted_by_hydro_id(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(_ic_case(tmp_path), self._make_id_map())
        ids = [s["hydro_id"] for s in result["storage"]]
        assert ids == sorted(ids)

    def test_out_of_range_percentage_clamped(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        # Should not raise; pct is clamped to 100.
        result = convert_initial_conditions(
            _ic_case(tmp_path, pct_b=120.0), self._make_id_map()
        )
        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        # pct clamped to 100 -> vol_max=500 -> 500.0 hm3.
        assert storage[1] == pytest.approx(500.0)

    def test_filling_storage_is_empty(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(_ic_case(tmp_path), self._make_id_map())
        assert result["filling_storage"] == []

    def test_storage_uses_volmin_adjusted_min(self, tmp_path) -> None:
        """Initial-% is of the operational useful (vol_max − VOLMIN), not raw.

        A modif.dat VOLMIN override raises the operational minimum; the source model
        takes ``volume_inicial_percentual`` of the VOLMIN-adjusted useful range
        (verified against pmo.dat "VOLUME ARMAZENADO INICIAL" for I. SOLTEIRA). The
        initial storage must use the same min the bounds converter uses. Regression for
        the I. Solteira initial-storage bug.
        """
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        # USINA_A (code 1): raw vol_min=100, vol_max=1000, pct=50%. A VOLMIN=400
        # override makes the operational useful 1000−400 = 600.
        volmin_rec = MagicMock()
        type(volmin_rec).__name__ = "VOLMIN"
        volmin_rec.volume = 400.0
        mock_modif = modif_mock((1, [volmin_rec]))

        mock_hidr = MagicMock()
        mock_hidr.cadastro = _make_hidr_cadastro()
        mock_confhd = MagicMock()
        mock_confhd.usinas = _make_confhd_df(modified=[1])
        case = make_case(tmp_path, hidr=mock_hidr, confhd=mock_confhd, modif=mock_modif)

        result = convert_initial_conditions(case, self._make_id_map())
        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        # operational base: 0.50 * (1000 − 400) + 400 = 700 (NOT the raw-min 550).
        assert storage[0] == pytest.approx(700.0)

    def test_run_of_river_S_initial_anchored_to_volref(self, tmp_path) -> None:
        """``tipo_regulacao='S'`` initial storage is pinned to volume_referencia.

        The bounds converter collapses 'S' (fio-d'água) storage to
        ``volume_referencia``; the initial condition must match so it stays inside
        the collapsed [min,max] range. The ``volume_inicial_percentual`` (50% here)
        is ignored for 'S' plants, and the anchor is the reference volume, not
        Vmin.
        """
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        # USINA_A: Vmin 100, Vmax 1000. Use a Vref (700) distinct from both Vmin
        # and the percentual formula result (0.50*(1000-100)+100 = 550) so the
        # assertion pins down volume_referencia specifically.
        cadastro = _make_hidr_cadastro()
        cadastro.loc[1, "tipo_regulacao"] = "S"
        cadastro.loc[1, "volume_referencia"] = 700.0
        mock_hidr = MagicMock()
        mock_hidr.cadastro = cadastro
        mock_confhd = MagicMock()
        mock_confhd.usinas = _make_confhd_df()
        case = make_case(tmp_path, hidr=mock_hidr, confhd=mock_confhd)

        result = convert_initial_conditions(case, self._make_id_map())
        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        # 'S' plant anchored to volume_referencia (700), NOT Vmin (100) nor the
        # percentual 550.
        assert storage[0] == pytest.approx(700.0)

    def _ne_filling_ic_case(
        self,
        tmp_path,
        *,
        volume_morto: float = 0.0,
        duracao: int = 1,
        filling_start: str | None = None,
        study_months: int | None = None,
        post_study_months: int | None = None,
    ):
        """A ``NewaveCase`` with JURUENA (NE+filling) for IC routing tests.

        Two EX plants (codes 1, 2) plus JURUENA (code 309, ``NE``,
        ``volume_minimo == 2.93``) admitted via its exph filling row, on a
        Sep-2024 deck of 28 study months and one post-study year. JURUENA's
        filling starts at stage 1 unless *filling_start* moves it.
        """
        exph = _make_ne_exph_mock(duracao=duracao, volume_morto=volume_morto)
        if filling_start is not None:
            exph.expansoes.loc[0, "data_inicio_enchimento"] = pd.Timestamp(
                filling_start
            )
        return make_case(
            tmp_path,
            hidr=MagicMock(cadastro=_make_ne_cadastro()),
            confhd=MagicMock(usinas=_make_ne_confhd_df()),
            exph=exph,
            dger=_make_hydro_dger_mock(
                start_year=2024, start_month=9, num_anos=3, num_anos_pos=1
            ),
            study_months=study_months,
            post_study_months=post_study_months,
        )

    def test_ne_plant_routed_to_filling_storage(self, tmp_path) -> None:
        """A filling ``NE`` plant is seeded into ``filling_storage``, not ``storage``.

        JURUENA (code 309 → novomodelo id 2) has ``volume_morto == 0`` and
        ``volume_minimo == 2.93``, so its seed is ``0.00 × 2.93 == 0.0``.
        """
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(
            self._ne_filling_ic_case(tmp_path), _ne_filling_id_map()
        )
        assert result["filling_storage"] == [{"hydro_id": 2, "value_hm3": 0.0}]

    def test_ne_plant_excluded_from_storage(self, tmp_path) -> None:
        """The filling plant must NOT appear in ``storage`` (novomodelo rejects in-both).

        The two EX plants (novomodelo ids 0, 1) stay in ``storage``; JURUENA (id 2) is
        absent from it.
        """
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(
            self._ne_filling_ic_case(tmp_path), _ne_filling_id_map()
        )
        storage_ids = {s["hydro_id"] for s in result["storage"]}
        assert 2 not in storage_ids
        assert {0, 1} <= storage_ids

    def test_filling_seed_scales_with_volume_morto(self, tmp_path) -> None:
        """The seed is ``(volume_morto / 100) × volume_minimo``.

        With a synthetic ``volume_morto == 50`` and ``volume_minimo == 2.93``,
        the seed is ``0.50 × 2.93 == 1.465`` hm³.
        """
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(
            self._ne_filling_ic_case(tmp_path, volume_morto=50.0),
            _ne_filling_id_map(),
        )
        seed = {s["hydro_id"]: s["value_hm3"] for s in result["filling_storage"]}
        assert seed[2] == pytest.approx(1.465)

    def test_dead_volume_full_starts_in_storage_with_the_clamp_reported(
        self, tmp_path
    ) -> None:
        """A ``volume_morto`` above 100 is clamped to a full dead volume and reported.

        The plant has no filling block, so it starts in ``storage`` at the whole
        ``volume_minimo == 2.93`` hm³ and is absent from ``filling_storage``.
        """
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        with collect() as found:
            result = convert_initial_conditions(
                self._ne_filling_ic_case(tmp_path, volume_morto=150.0),
                _ne_filling_id_map(),
            )
        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        assert storage[2] == pytest.approx(2.93)
        assert 2 not in {s["hydro_id"] for s in result["filling_storage"]}
        [clamped] = [d for d in found if d.code == "initial-storage-clamped"]
        assert clamped.table is not None
        [row] = clamped.table.rows
        assert (row[2], row[3], row[4]) == ("exph.dat dead volume", 150.0, 100.0)

    def test_dead_volume_exactly_full_starts_in_storage_without_a_clamp(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        with collect() as found:
            result = convert_initial_conditions(
                self._ne_filling_ic_case(tmp_path, volume_morto=100.0),
                _ne_filling_id_map(),
            )
        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        assert storage[2] == pytest.approx(2.93)
        assert 2 not in {s["hydro_id"] for s in result["filling_storage"]}
        assert not any(d.code == "initial-storage-clamped" for d in found)

    @pytest.mark.parametrize(
        ("volume_morto", "seed_hm3", "clamped_to"),
        [(0.0, 0.0, None), (50.0, 1.465, None), (150.0, 2.93, 100.0)],
        ids=["empty-dead-volume", "half-dead-volume", "out-of-range-dead-volume"],
    )
    @pytest.mark.parametrize(
        "filling_start",
        ["2025-09-01", "2025-10-01"],
        ids=["starting-at-the-transition", "starting-after-it"],
    )
    def test_filling_not_started_is_seeded_at_its_dead_volume_fraction(
        self,
        tmp_path,
        filling_start: str,
        volume_morto: float,
        seed_hm3: float,
        clamped_to: float | None,
    ) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        with collect() as found:
            result = convert_initial_conditions(
                self._ne_filling_ic_case(
                    tmp_path,
                    volume_morto=volume_morto,
                    duracao=14,
                    filling_start=filling_start,
                    study_months=12,
                ),
                _ne_filling_id_map(),
            )

        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        assert storage[2] == pytest.approx(seed_hm3)
        assert result["filling_storage"] == []
        rows = [
            (row[2], row[3], row[4])
            for d in found
            if d.code == "initial-storage-clamped" and d.table is not None
            for row in d.table.rows
        ]
        assert rows == (
            []
            if clamped_to is None
            else [("exph.dat dead volume", volume_morto, clamped_to)]
        )

    @pytest.mark.parametrize(
        ("filling_start", "post_study_months"),
        [("2027-01-01", 0), ("2028-01-01", 24)],
        ids=["cut-months", "added-months"],
    )
    def test_filling_cut_by_the_post_study_months_is_seeded_in_storage(
        self, tmp_path, filling_start: str, post_study_months: int
    ) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(
            self._ne_filling_ic_case(
                tmp_path,
                volume_morto=50.0,
                duracao=14,
                filling_start=filling_start,
                post_study_months=post_study_months,
            ),
            _ne_filling_id_map(),
        )

        storage = {s["hydro_id"]: s["value_hm3"] for s in result["storage"]}
        assert storage[2] == pytest.approx(1.465)
        assert result["filling_storage"] == []

    @pytest.mark.parametrize(
        "filling_start",
        ["2024-10-01", "2025-08-01"],
        ids=["early-in-the-study", "in-the-last-study-stage"],
    )
    def test_filling_in_progress_keeps_its_filling_seed(
        self, tmp_path, filling_start: str
    ) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(
            self._ne_filling_ic_case(
                tmp_path,
                volume_morto=50.0,
                duracao=14,
                filling_start=filling_start,
                study_months=12,
            ),
            _ne_filling_id_map(),
        )

        assert result["filling_storage"] == [{"hydro_id": 2, "value_hm3": 0.5 * 2.93}]
        assert 2 not in {s["hydro_id"] for s in result["storage"]}

    @pytest.mark.parametrize(
        ("filling_start", "study_months"),
        [("2025-10-01", None), ("2027-01-01", None), ("2027-01-01", 28)],
        ids=[
            "not-started-without-the-option",
            "starting-in-the-deck-post-study",
            "starting-in-the-deck-post-study-at-the-deck-length",
        ],
    )
    def test_full_horizon_keeps_the_filling_seed(
        self, tmp_path, filling_start: str, study_months: int | None
    ) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        result = convert_initial_conditions(
            self._ne_filling_ic_case(
                tmp_path,
                volume_morto=50.0,
                duracao=14,
                filling_start=filling_start,
                study_months=study_months,
            ),
            _ne_filling_id_map(),
        )

        assert result["filling_storage"] == [{"hydro_id": 2, "value_hm3": 0.5 * 2.93}]
        assert 2 not in {s["hydro_id"] for s in result["storage"]}


def _ic_case(tmp_path, pct_b: float = 75.0, conft: object | None = None):
    """Build a NewaveCase with hidr/confhd (and *conft*) readers pre-cached for
    IC tests."""
    mock_hidr = MagicMock()
    mock_hidr.cadastro = _make_hidr_cadastro()

    df = _make_confhd_df().copy()
    df.loc[df["codigo_usina"] == 2, "volume_inicial_percentual"] = pct_b
    mock_confhd = MagicMock()
    mock_confhd.usinas = df

    # A dger with a concrete study start so the windowed anticipated-commitment
    # dates resolve (study stage k -> month (2024-01) + k).
    mock_dger = MagicMock()
    mock_dger.ano_inicio_estudo = 2024
    mock_dger.mes_inicio_estudo = 1

    readers = {} if conft is None else {"conft": conft}
    return make_case(
        tmp_path, hidr=mock_hidr, confhd=mock_confhd, dger=mock_dger, **readers
    )


class TestAnticipatedCommitmentSeeding:
    """``convert_initial_conditions`` writes real adterm MW, clamped to bounds.

    Novomodelo (>= 0.7.0) honours non-zero pre-horizon seeds, so the committed MW is
    passed through; only out-of-bounds values are clamped.
    """

    def _id_map(self) -> NewaveIdMap:
        return NewaveIdMap(
            subsystem_ids=[1],
            hydro_codes=[1, 2],
            thermal_codes=[86],
        )

    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.thermal_generation_bounds"
    )
    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.read_anticipated_dispatch"
    )
    def test_in_range_values_pass_through(
        self, mock_read, mock_bounds, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.anticipated import AnticipatedDispatch
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        mock_read.return_value = {
            86: AnticipatedDispatch(lead_stages=2, values_mw=[204.5647, 0.0])
        }
        mock_bounds.return_value = {86: (0.0, 481.27)}

        with collect() as found:
            result = convert_initial_conditions(_ic_case(tmp_path), self._id_map())

        # Windowed records (novomodelo 0.14): one contiguous monthly window per
        # leading delivery stage, zero-MW stages written explicitly.
        assert result["past_anticipated_commitments"] == [
            {
                "thermal_id": 0,
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
                "value_mw": 204.5647,
            },
            {
                "thermal_id": 0,
                "start_date": "2024-02-01",
                "end_date": "2024-03-01",
                "value_mw": 0.0,
            },
        ]
        assert found == []

    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.thermal_generation_bounds"
    )
    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.read_anticipated_dispatch"
    )
    def test_out_of_range_values_clamped_and_reported(
        self, mock_read, mock_bounds, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.anticipated import AnticipatedDispatch
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        # 600 > max 481.27 -> clamp to 481.27; -5 < min 0 -> clamp to 0.
        mock_read.return_value = {
            86: AnticipatedDispatch(lead_stages=2, values_mw=[600.0, -5.0])
        }
        mock_bounds.return_value = {86: (0.0, 481.27)}
        conft = MagicMock()
        conft.usinas = pd.DataFrame({"codigo_usina": [86], "nome_usina": ["TERMO 86"]})

        with collect() as found:
            result = convert_initial_conditions(
                _ic_case(tmp_path, conft=conft), self._id_map()
            )

        commitments = result["past_anticipated_commitments"]
        assert [c["value_mw"] for c in commitments] == pytest.approx([481.27, 0.0])
        assert commitments[0]["start_date"] == "2024-01-01"
        assert commitments[0]["end_date"] == "2024-02-01"
        [clamped] = [d for d in found if d.code == "anticipated-commitment-clamped"]
        assert clamped.table is not None
        assert clamped.table.rows == [
            [86, "TERMO 86", "stage 0", 600.0, 0.0, 481.27, 481.27],
            [86, "TERMO 86", "stage 1", -5.0, 0.0, 481.27, 0.0],
        ]

    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.thermal_generation_bounds"
    )
    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.read_anticipated_dispatch"
    )
    def test_code_absent_from_id_map_skipped(
        self, mock_read, mock_bounds, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.anticipated import AnticipatedDispatch
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        mock_read.return_value = {
            999: AnticipatedDispatch(lead_stages=1, values_mw=[100.0])
        }
        mock_bounds.return_value = {999: (0.0, 500.0)}

        with collect() as found:
            result = convert_initial_conditions(_ic_case(tmp_path), self._id_map())

        # Unknown thermal -> skipped, so no commitments key is emitted.
        assert "past_anticipated_commitments" not in result
        [undeclared] = found
        assert undeclared.code == "adterm-thermal-undeclared"
        assert undeclared.table is not None
        assert undeclared.table.rows == [[999]]

    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.thermal_generation_bounds"
    )
    @patch(
        "novomodelo_bridge.newave.converters.initial_conditions.read_anticipated_dispatch"
    )
    def test_non_gnl_case_skips_bounds_computation(
        self, mock_read, mock_bounds, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.initial_conditions import (
            convert_initial_conditions,
        )

        mock_read.return_value = {}

        result = convert_initial_conditions(_ic_case(tmp_path), self._id_map())

        assert "past_anticipated_commitments" not in result
        mock_bounds.assert_not_called()

    def test_delivery_window_year_and_december_wrap(self) -> None:
        """The windowed-commitment dates wrap the year at December correctly."""
        from novomodelo_bridge.newave.converters.initial_conditions import (
            _delivery_window,
        )

        # Study starts Nov 2024.
        assert _delivery_window(2024, 11, 0) == ("2024-11-01", "2024-12-01")
        # k=1 is December -> exclusive end rolls into the next year.
        assert _delivery_window(2024, 11, 1) == ("2024-12-01", "2025-01-01")
        # k=2 crosses into the new year.
        assert _delivery_window(2024, 11, 2) == ("2025-01-01", "2025-02-01")
        # A multi-year lead stays aligned.
        assert _delivery_window(2024, 11, 14) == ("2026-01-01", "2026-02-01")


class TestReadAnticipatedDispatchHorizonTruncation:
    """``read_anticipated_dispatch`` has no post-horizon surface.

    Evidence for the twin-track decision recorded in
    ``decomp/anticipated.py``: adterm.dat commits dispatch only through the
    study horizon, so a lag beyond it is truncated and reported, never carried
    past the horizon as a post-study surface (unlike the DECOMP GNL model's
    já-comandada/signaled post-horizon windows).
    """

    def test_lag_beyond_horizon_truncated_and_reported(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.anticipated import (
            read_anticipated_dispatch,
        )

        adterm_path = tmp_path / "adterm.dat"
        adterm_path.touch()
        files = make_nw_files(tmp_path, adterm=adterm_path)

        mock_dger = MagicMock()
        mock_dger.despacho_antecipado_gnl = 1
        mock_dger.ano_inicio_estudo = 2024
        mock_dger.mes_inicio_estudo = 1
        mock_dger.num_anos_estudo = 1
        mock_dger.num_anos_pos_estudo = 0  # 12-stage horizon, no post-study tail

        mock_patamar = MagicMock()
        mock_patamar.numero_patamares = 1
        mock_patamar.duracao_mensal_patamares = None

        mock_adterm = MagicMock()
        mock_adterm.despachos = pd.DataFrame(
            {
                "codigo_usina": [86, 86],
                "lag": [1, 15],
                "patamar": [1, 1],
                "valor": [50.0, 999.0],
            }
        )

        case = make_case(
            files, dger=mock_dger, patamar=mock_patamar, adterm=mock_adterm
        )

        with collect() as found:
            result = read_anticipated_dispatch(case)

        # lag=15 exceeds the 12-stage horizon -> truncated to it; the source
        # model surfaces nothing beyond the study horizon.
        assert result[86].lead_stages == 12
        assert len(result[86].values_mw) == 12
        assert result[86].values_mw[0] == pytest.approx(50.0)
        [truncated] = found
        assert truncated.code == "adterm-lag-beyond-horizon"
        assert truncated.table is not None
        assert truncated.table.rows == [[86, 15]]


class TestReadAnticipatedDispatchFileAbsent:
    def test_switched_on_without_adterm_warns_and_anticipates_nothing(
        self, tmp_path
    ) -> None:
        from novomodelo_bridge.newave.converters.anticipated import (
            read_anticipated_dispatch,
        )

        mock_dger = MagicMock()
        mock_dger.despacho_antecipado_gnl = 1
        case = make_case(make_nw_files(tmp_path, adterm=None), dger=mock_dger)

        with collect() as found:
            result = read_anticipated_dispatch(case)

        assert result == {}
        [absent] = found
        assert absent.code == "adterm-file-absent"
        assert absent.severity is Severity.WARNING
        assert absent.remediation is not None

    def test_switched_off_without_adterm_reports_nothing(self, tmp_path) -> None:
        from novomodelo_bridge.newave.converters.anticipated import (
            read_anticipated_dispatch,
        )

        mock_dger = MagicMock()
        mock_dger.despacho_antecipado_gnl = 0
        case = make_case(make_nw_files(tmp_path, adterm=None), dger=mock_dger)

        with collect() as found:
            assert read_anticipated_dispatch(case) == {}
        assert found == []
