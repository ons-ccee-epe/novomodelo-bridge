"""How much each simulation scenario weighs in a statistic across scenarios.

novomodelo samples its simulation scenarios, which then weigh the same, unless
the case enumerates the leaf paths of its policy graph, as a converted DECOMP
case does with its scenario fan. Each scenario is then one leaf path,
simulated once, and ``simulation/scenario_summary.parquet`` carries its
probability; a uniform mean over those scenarios is not the expectation
novomodelo itself reports. Every mean, standard deviation and quantile the
dashboard and the compare report take across scenarios goes through
:class:`ScenarioWeights`, so it uses the case's own probabilities.
"""

from __future__ import annotations

import dataclasses
from typing import overload

import polars as pl

#: Column :meth:`ScenarioWeights.attach` adds, read by the weighted statistics.
WEIGHT = "_scenario_weight"


@dataclasses.dataclass(frozen=True)
class ScenarioWeights:
    """The probability of each simulation scenario, or ``None`` when they
    weigh the same.

    The statistics are aggregation expressions for a ``group_by`` over
    scenario rows. With probabilities, a frame must first go through
    :meth:`attach`. A row whose value is null is left out with its
    probability, as the uniform statistics leave out nulls.
    """

    #: ``scenario_id`` (Int64) and :data:`WEIGHT`, one row per scenario.
    probabilities: pl.DataFrame | None = None

    @classmethod
    def from_probabilities(
        cls, scenario_ids: list[int], probabilities: list[float]
    ) -> ScenarioWeights:
        """Weights from each scenario's probability, in any order."""
        return cls(
            pl.DataFrame(
                {"scenario_id": scenario_ids, WEIGHT: probabilities},
                schema={"scenario_id": pl.Int64, WEIGHT: pl.Float64},
            )
        )

    @property
    def uniform(self) -> bool:
        """Whether every scenario weighs the same."""
        return self.probabilities is None

    @overload
    def attach(self, frame: pl.DataFrame) -> pl.DataFrame: ...
    @overload
    def attach(self, frame: pl.LazyFrame) -> pl.LazyFrame: ...
    def attach(self, frame: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
        """*frame* with each row's scenario probability; unchanged when uniform
        or when *frame* has no ``scenario_id`` (an entity the run did not
        write), so a weighted statistic over it fails as a missing column."""
        schema = frame.collect_schema()
        if self.probabilities is None or "scenario_id" not in schema:
            return frame
        dtype = schema["scenario_id"]
        weights = self.probabilities.cast({"scenario_id": dtype})
        if isinstance(frame, pl.LazyFrame):
            return frame.join(weights.lazy(), on="scenario_id", how="left")
        return frame.join(weights, on="scenario_id", how="left")

    def mean(self, column: str) -> pl.Expr:
        """The expected value of *column*."""
        if self.uniform:
            return pl.col(column).mean()
        total = _valid_weight(column).sum()
        return (
            pl.when(total > 0)
            .then((pl.col(column) * pl.col(WEIGHT)).sum() / total)
            .otherwise(None)
            .alias(column)
        )

    def std(self, column: str) -> pl.Expr:
        """The standard deviation of *column*.

        Uniform, the sample standard deviation; with probabilities, the
        population standard deviation of the enumerated distribution, as
        novomodelo reports its own cost spread.
        """
        if self.uniform:
            return pl.col(column).std()
        total = _valid_weight(column).sum()
        deviation = pl.col(column) - self.mean(column)
        variance = (deviation.pow(2) * pl.col(WEIGHT)).sum() / total
        return pl.when(total > 0).then(variance.sqrt()).otherwise(None).alias(column)

    def quantile(self, column: str, q: float) -> pl.Expr:
        """The *q* quantile of *column*.

        Uniform, the linearly interpolated sample quantile. With
        probabilities, the weighted inverted CDF novomodelo takes for an
        enumerated simulation (``estimators.rs::census_quantiles``): the
        smallest value whose cumulative probability reaches *q*, and at *q* 0
        and 1 the smallest and largest values that have a probability.
        """
        if self.uniform:
            return pl.col(column).quantile(q, interpolation="linear")
        present = pl.col(column).filter(pl.col(column).is_not_null())
        weight = _valid_weight(column)
        rows = pl.struct(present.alias("value"), weight.alias("weight"))
        # Sorted by probability within a value too, so the cumulative sum adds in
        # one order whatever the row order and a tie reaches a level at one result.
        return (
            rows.sort_by([present, weight])
            .implode()
            .list.eval(_inverted_cdf(q))
            .list.first()
            .alias(column)
        )


def _valid_weight(column: str) -> pl.Expr:
    """The probabilities of the rows where *column* has a value."""
    return pl.col(WEIGHT).filter(pl.col(column).is_not_null())


def _field(name: str) -> pl.Expr:
    return pl.element().struct.field(name)


#: How far below *q* times the total a cumulative probability still reaches *q*,
#: as novomodelo's ``estimators.rs::CENSUS_LEVEL_TOLERANCE``: a sum one rounding
#: short of the level, as 0.58 + 0.22 is of 0.8, would take the next value.
_LEVEL_TOLERANCE = 1e-12


def _inverted_cdf(q: float) -> pl.Expr:
    value, weight = _field("value"), _field("weight")
    if q <= 0.0:
        return value.filter(weight > 0).first()
    if q >= 1.0:
        return value.filter(weight > 0).last()
    total = weight.sum()
    reached = weight.cum_sum() >= (q - _LEVEL_TOLERANCE) * total
    return pl.when(total > 0).then(value.filter(reached).first()).otherwise(None)


#: Every scenario weighing the same: a sampled simulation, or no simulation.
UNIFORM = ScenarioWeights()
