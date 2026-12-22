from __future__ import annotations

from dataclasses import dataclass
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


@dataclass(frozen=True)
class QualityThresholds:
    min_rows: int = 1
    max_null_rate: float = 0.05
    max_mean_rel_drift: float = 0.30


def evaluate_null_rates(df: DataFrame, columns: list[str]) -> dict[str, float]:
    total = df.count()
    if total == 0:
        return {col: 1.0 for col in columns}
    agg_exprs = [
        (F.sum(F.when(F.col(c).isNull(), 1).otherwise(0)) / F.lit(total)).alias(c)
        for c in columns
    ]
    row = df.select(*agg_exprs).collect()[0]
    return {c: float(row[c] or 0.0) for c in columns}


def validate_scoring_input(
    df: DataFrame,
    key_cols: list[str],
    feature_cols: list[str],
    thresholds: QualityThresholds = QualityThresholds(),
) -> dict[str, float]:
    row_count = df.count()
    if row_count < thresholds.min_rows:
        raise ValueError(f"Scoring input has {row_count} rows (< {thresholds.min_rows})")

    key_nulls = evaluate_null_rates(df, key_cols)
    bad_keys = {k: v for k, v in key_nulls.items() if v > 0.0}
    if bad_keys:
        raise ValueError(f"Nulls detected in key columns: {bad_keys}")

    feature_nulls = evaluate_null_rates(df, feature_cols)
    bad_features = {k: v for k, v in feature_nulls.items() if v > thresholds.max_null_rate}
    if bad_features:
        raise ValueError(f"Feature null rate exceeded threshold: {bad_features}")

    return feature_nulls


def check_numeric_drift_summary(
    current_df: DataFrame,
    baseline_stats: dict[str, float],
    max_rel_diff: float = 0.30,
) -> dict[str, float]:
    """Compare current feature means against a reference baseline dict {col: mean}."""
    cols = list(baseline_stats.keys())
    if not cols:
        return {}

    agg_exprs = [F.mean(F.col(c)).alias(c) for c in cols]
    row = current_df.select(*agg_exprs).collect()[0]

    diffs: dict[str, float] = {}
    violations: dict[str, float] = {}
    for c in cols:
        base_mean = baseline_stats[c]
        curr_mean = float(row[c]) if row[c] is not None else 0.0
        denom = abs(base_mean) if abs(base_mean) > 1e-9 else 1.0
        rel_diff = abs(curr_mean - base_mean) / denom
        diffs[c] = rel_diff
        if rel_diff > max_rel_diff:
            violations[c] = rel_diff

    if violations:
        raise ValueError(f"Drift threshold exceeded for columns: {violations}")
    return diffs
