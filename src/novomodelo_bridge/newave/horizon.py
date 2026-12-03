"""Canonical the source model study-horizon arithmetic — the single source of truth.

Every per-stage table the pipeline emits (inflows, loads, bounds, penalties,
constraints) is sized against the study horizon, and the study/post-study
boundary drives post-study extrapolation. Every converter and comparator takes
that arithmetic from this module, so they agree by construction.

The source model conventions encoded here:

- The study runs ``study_months`` stages from ``mes_inicio_estudo`` of
  ``ano_inicio_estudo``. Without the study-months option that is the deck's
  ``(13 - start_month) + (num_anos - 1) * 12`` stages, through December of
  ``ano_inicio_estudo + num_anos_estudo - 1``.
- The post-study follows from stage ``study_months``: the deck's
  ``num_anos_pos_estudo`` years of 12 stages each, or the post-study-months
  option, for ``total_stages`` in all.
- Seasonal records for the post-study (static final) period are tagged with the
  sentinel year ``9999`` (:data:`POST_STUDY_YEAR`).
- ``99990`` and above is the source model's "big-M" sentinel meaning "no limit / restore
  default" in bound records (:data:`BIG_M`).
"""

from __future__ import annotations

from collections.abc import Callable, Container, Iterable
from dataclasses import dataclass
from datetime import date

from inewave.newave import Dger

from novomodelo_bridge.core.errors import StudyMonthsError
from novomodelo_bridge.core.tolerances import BIG_M

POST_STUDY_YEAR = 9999

# Floor of the study-months option, enforced by its parser; `study_horizon` does not
# check it, so a deck shorter than this still converts whole.
MIN_STUDY_MONTHS = 12


def _same_month_before(anchor: int, stage_id: int) -> int | None:
    source = anchor - 12 + (stage_id - anchor) % 12
    return source if source >= 0 else None


@dataclass(frozen=True)
class StudyHorizon:
    """Resolved study-horizon dimensions for a source-model case.

    Build with :func:`study_horizon`; every field is a plain count/index so the
    object is cheap to pass around and compare.
    """

    start_year: int
    start_month: int
    num_anos: int
    """Number of study years (``num_anos_estudo``)."""
    pos_months: int
    """Number of post-study stages: the deck's 12 × ``num_anos_pos_estudo``, or the
    post-study-months option when given."""
    study_months: int
    """Number of study stages: the deck's, or the study-months option when given."""
    total_stages: int
    """Number of stages overall (study + post-study)."""
    deck_study_months: int
    """Number of study stages the deck defines, whatever the option."""
    deck_pos_months: int
    """Number of post-study stages the deck defines, 12 × ``num_anos_pos_estudo``,
    whatever the option."""

    @property
    def last_study_stage(self) -> int:
        """0-based index of the final study stage (the freeze point)."""
        return self.study_months - 1

    @property
    def first_year_stages(self) -> int:
        """Number of stages in the (partial) first calendar year."""
        return 13 - self.start_month

    @property
    def is_shortened(self) -> bool:
        """True when the study ends before the deck's study does."""
        return self.study_months < self.deck_study_months

    @property
    def post_study_changed(self) -> bool:
        """True when the post-study length is not the deck's."""
        return self.pos_months != self.deck_pos_months

    @property
    def differs_from_deck(self) -> bool:
        """True when the horizon is resized: shortened, or another post-study length."""
        return self.is_shortened or self.post_study_changed

    @property
    def cutoff_stage(self) -> int:
        """First stage no longer dated by the deck: the study's end when shortened,
        else the end of the shorter of the case and the deck."""
        if self.is_shortened:
            return self.study_months
        return min(self.total_stages, self.deck_total_stages)

    @property
    def leaves_out_deck_stages(self) -> bool:
        """True when a resized horizon ends before the deck's last stage."""
        return self.differs_from_deck and self.cutoff_stage < self.deck_total_stages

    @property
    def calendar_years(self) -> int:
        """Number of calendar years the stages touch."""
        return (self.start_month - 1 + self.total_stages - 1) // 12 + 1

    @property
    def deck_total_stages(self) -> int:
        """Number of stages the deck defines (its study + post-study)."""
        return self.deck_study_months + self.deck_pos_months

    def is_post_study(self, stage_id: int) -> bool:
        """True if ``stage_id`` (0-based) falls in the post-study tail."""
        return stage_id >= self.study_months

    def after_transition(self, stage_id: int) -> bool:
        """True if ``stage_id`` is dated after the end of a shortened study."""
        return self.is_shortened and stage_id >= self.study_months

    def after_cutoff(self, stage_id: int) -> bool:
        """True if ``stage_id`` is at or past the cutoff of a resized horizon."""
        return self.differs_from_deck and stage_id >= self.cutoff_stage

    def drops_record(self, year: int, month: int) -> bool:
        """True if a deck record dated ``(year, month)`` is left out: dated at or
        after the cutoff, except a year-9999 post-study record, which only a
        shortened study leaves out.
        """
        return self.after_cutoff(self.stage_of(year, month)) and (
            year != POST_STUDY_YEAR or self.is_shortened
        )

    def left_out(self, stage_id: int) -> bool:
        """True if the deck defines ``stage_id`` but a resized horizon cuts it off."""
        return self.after_cutoff(stage_id) and stage_id < self.deck_total_stages

    def post_study_source_stage(
        self, stage_id: int, *, seasonalize: bool
    ) -> int | None:
        """Study stage a post-study stage takes its value from.

        Seasonal: the study stage in the same calendar month among the last 12
        study stages; ``None`` when no study stage falls in that month, which only
        a study shorter than 12 stages allows. Otherwise the last study stage.
        ``ValueError`` for a study stage.
        """
        if not self.is_post_study(stage_id):
            raise ValueError(f"stage {stage_id} is a study stage")
        if not seasonalize:
            return self.last_study_stage
        return _same_month_before(self.study_months, stage_id)

    def cutoff_source_stage(self, stage_id: int) -> int | None:
        """Stage whose cell an input that bounds only the stages its rows declare
        gives ``stage_id``: the stage itself before the cutoff, else the stage in
        its calendar month among the 12 before the cutoff. ``None`` when no stage
        falls in that month, which only a cutoff before stage 12 allows.
        """
        if not self.after_cutoff(stage_id):
            return stage_id
        return _same_month_before(self.cutoff_stage, stage_id)

    def bound_source_stage(
        self,
        stage_id: int,
        in_force: Container[int],
        *,
        reaches_cutoff: bool,
        entry: int | None = None,
    ) -> int | None:
        """Stage whose cell gives ``stage_id`` the value of a bound in force on the
        stages ``in_force``: the :meth:`cutoff_source_stage` when the bound is in
        force there; else, from the cutoff, the stage before the cutoff when the
        bound is in force there, its declared span reaches the cutoff
        (``reaches_cutoff``) and began after the source; ``None`` otherwise. The
        span begins at ``entry``, or without it at the first stage among the 12
        before the cutoff where the bound is in force.
        """
        source = self.cutoff_source_stage(stage_id)
        if source is not None and source in in_force:
            return source
        last = self.cutoff_stage - 1
        if not (self.after_cutoff(stage_id) and reaches_cutoff and last in in_force):
            return None
        if entry is None:
            entry = next(
                s
                for s in range(max(self.cutoff_stage - 12, 0), last + 1)
                if s in in_force
            )
        return last if source is None or source < entry else None

    def stage_of(self, year: int, month: int) -> int:
        """0-based stage index of a calendar month."""
        return (year - self.start_year) * 12 + (month - self.start_month)

    def year_month(self, stage_id: int) -> tuple[int, int]:
        """Calendar ``(year, month)`` of a 0-based stage."""
        years, month_index = divmod(self.start_month - 1 + stage_id, 12)
        return self.start_year + years, month_index + 1


def _required_field(value: int | None, field: str) -> int:
    if value is None:
        raise ValueError(f"dger.dat has no {field}")
    return int(value)


def study_start(dger: Dger) -> tuple[int, int]:
    """The study's first ``(year, month)``; ``ValueError`` when ``dger.dat``
    lacks either."""
    return (
        _required_field(dger.ano_inicio_estudo, "study start year"),
        _required_field(dger.mes_inicio_estudo, "study start month"),
    )


def history_start_year(dger: Dger) -> int:
    """The first year of the historical inflow record; ``ValueError`` when
    ``dger.dat`` lacks it."""
    return _required_field(dger.ano_inicial_historico, "historical record start year")


def study_horizon(
    dger: Dger,
    study_months: int | None = None,
    post_study_months: int | None = None,
) -> StudyHorizon:
    """Resolve the :class:`StudyHorizon` from a parsed ``dger.dat``.

    ``num_anos_estudo`` falls back to 1 and ``num_anos_pos_estudo`` to 0 when
    absent/zero (the pipeline rejects a genuinely empty study earlier).

    ``study_months`` (the number of study stages) defaults to the deck's;
    :class:`StudyMonthsError` when it exceeds them. The floor of
    :data:`MIN_STUDY_MONTHS` is the caller's to enforce.

    ``post_study_months`` (the number of post-study stages) defaults to the deck's
    12 × ``num_anos_pos_estudo``; its floor of 0 is the caller's to enforce.
    """
    start_year, start_month = study_start(dger)
    num_anos = int(dger.num_anos_estudo or 1)
    deck_pos_months = 12 * int(dger.num_anos_pos_estudo or 0)
    deck_study_months = (13 - start_month) + (num_anos - 1) * 12
    if study_months is None:
        study_months = deck_study_months
    elif study_months > deck_study_months:
        raise StudyMonthsError(
            f"--study-months {study_months} is above the deck's {deck_study_months} "
            "study months, (13 - mes_inicio) + (num_anos - 1) * 12 from dger.dat."
        )
    pos_months = deck_pos_months if post_study_months is None else post_study_months
    return StudyHorizon(
        start_year=start_year,
        start_month=start_month,
        num_anos=num_anos,
        pos_months=pos_months,
        study_months=study_months,
        total_stages=study_months + pos_months,
        deck_study_months=deck_study_months,
        deck_pos_months=deck_pos_months,
    )


def historical_start_date(dger: Dger) -> str:
    """ISO ``YYYY-MM-DD`` operational-start date for always-in-service entities.

    Buses, transmission lines, thermals, non-controllable sources, and existing
    hydros carry no per-entity commissioning date in the source model — they are
    treated as in service since the start of the historical inflow record
    (``dger.ano_inicial_historico``), taken as January 1st of that year. Falls
    back to 1931 (the usual record start) when the field is absent, matching
    ``newave.converters.temporal``. The date is a canonical-ordering key in Novomodelo, not a
    commissioning gate (that is ``entry_stage_id``/``exit_stage_id``), so a shared
    value orders these entities by id.
    """
    year = int(dger.ano_inicial_historico or 1931)
    return f"{year:04d}-01-01"


def build_stage_dates(
    start_year: int, start_month: int, total_stages: int
) -> list[date]:
    """Return the first-of-month date of each stage, in order."""
    stages: list[date] = []
    year, month = start_year, start_month
    for _ in range(total_stages):
        stages.append(date(year, month, 1))
        month += 1
        if month > 12:
            month = 1
            year += 1
    return stages


def stage_dates_for(horizon: StudyHorizon) -> list[date]:
    """Convenience: :func:`build_stage_dates` for a resolved horizon."""
    return build_stage_dates(
        horizon.start_year, horizon.start_month, horizon.total_stages
    )


def _repeating_year_steps(
    recs: Iterable[tuple[int, float]], transform: Callable[[float], float]
) -> dict[int, float | None]:
    """Value in force in each calendar month of a year that repeats, given its
    ``(month, raw_value)`` steps; months before the first step wrap around to
    the last. ``None`` marks a cleared month (raw value ``>= BIG_M``). Empty
    when *recs* is empty.
    """
    steps: dict[int, float | None] = {}
    for month, value in recs:
        steps[month] = None if value >= BIG_M else transform(value)
    if not steps:
        return {}
    in_force: dict[int, float | None] = {}
    current = steps[max(steps)]
    for month in range(1, 13):
        current = steps.get(month, current)
        in_force[month] = current
    return in_force


def seasonal_step_function(
    recs: Iterable[tuple[int, int, float]],
    transform: Callable[[float], float],
    *,
    seasonalize: bool,
    horizon: StudyHorizon,
    pre_recs: Iterable[tuple[int, float]] = (),
    pos_recs: Iterable[tuple[int, float]] = (),
) -> dict[int, float]:
    """Forward-fill dated override records into per-stage values.

    ``recs`` are ``(year, month, raw_value)`` change-points: each sets the value
    from its stage onward until the next overrides it. A raw value ``>= BIG_M``
    clears the fill ("restore default"). Returns ``{stage_id: transform(value)}``
    for every stage that has an active value.

    ``pre_recs`` / ``pos_recs`` are ``(month, raw_value)`` steps of the static
    pre-study and post-study periods, each read as one repeating year
    (:func:`_repeating_year_steps`). The ``PRE`` value in force in the month
    before the study starts holds from stage 0 until the first change-point.
    ``POS`` steps, when present, set every post-study stage by its calendar
    month and replace the extrapolation below, but only when the study is not
    shortened: they describe the deck's own post-study, which a shortened study
    does not have.

    Otherwise the post-study tail follows the source model's rule, selected by
    *seasonalize*, from the stage :meth:`StudyHorizon.post_study_source_stage`
    names:

    - ``True`` (e.g. VMINT/VMAXT with their ``sazonaliza_*`` flag set): repeat the
      last study year's monthly pattern, so a genuinely seasonal constraint keeps
      cycling through the static final period.
    - ``False`` (e.g. VAZMINT / TURBMINT / TURBMAXT, which have no seasonalize
      flag): freeze the last study stage's value across the post-study tail.

    This is the single source of truth for the storage-bounds converter
    (``newave.converters.hydro.convert_storage_bounds``).
    """
    sm = horizon.start_month
    study_months = horizon.study_months
    total_stages = horizon.total_stages

    # By date alone: a stable sort keeps file order between records for the
    # same month, so the later one wins, and the latest record before the
    # study is the one in force at stage 0.
    dated = sorted(
        ((horizon.stage_of(year, month), value) for year, month, value in recs),
        key=lambda cp: cp[0],
    )
    changepoints = [(max(0, sid), value) for sid, value in dated]
    pre = _repeating_year_steps(pre_recs, transform)
    pos = _repeating_year_steps(pos_recs, transform)

    result: dict[int, float] = {}
    cp_idx = 0
    current = pre.get((sm - 2) % 12 + 1)
    for stage_id in range(study_months):
        while cp_idx < len(changepoints) and changepoints[cp_idx][0] <= stage_id:
            raw = changepoints[cp_idx][1]
            current = None if raw >= BIG_M else transform(raw)
            cp_idx += 1
        if current is not None:
            result[stage_id] = current

    if total_stages <= study_months:
        return result

    if pos and not horizon.is_shortened:
        for stage_id in range(study_months, total_stages):
            value = pos[((sm - 1 + stage_id) % 12) + 1]
            if value is not None:
                result[stage_id] = value
    else:
        for stage_id in range(study_months, total_stages):
            source = horizon.post_study_source_stage(stage_id, seasonalize=seasonalize)
            if source is not None and source in result:
                result[stage_id] = result[source]

    return result
