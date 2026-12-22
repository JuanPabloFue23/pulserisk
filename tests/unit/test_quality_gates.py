import sys
import types
from unittest.mock import MagicMock
import pytest


def _install_pyspark_stubs(monkeypatch):
    if "pyspark" not in sys.modules:
        pyspark_mod = types.ModuleType("pyspark")
        sql_mod = types.ModuleType("pyspark.sql")
        functions_mod = types.ModuleType("pyspark.sql.functions")
        sql_mod.DataFrame = object
        sql_mod.functions = functions_mod
        pyspark_mod.sql = sql_mod
        monkeypatch.setitem(sys.modules, "pyspark", pyspark_mod)
        monkeypatch.setitem(sys.modules, "pyspark.sql", sql_mod)
        monkeypatch.setitem(sys.modules, "pyspark.sql.functions", functions_mod)


def test_quality_thresholds_defaults(monkeypatch):
    _install_pyspark_stubs(monkeypatch)
    from pulserisk.monitoring.quality_gates import QualityThresholds

    t = QualityThresholds()
    assert t.min_rows == 1
    assert t.max_null_rate == pytest.approx(0.05)
    assert t.max_mean_rel_drift == pytest.approx(0.30)
