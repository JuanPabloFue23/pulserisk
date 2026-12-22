import sys
import types
from unittest.mock import MagicMock, patch
import pytest


def _install_runtime_stubs(monkeypatch):
    """Allow importing score_batch in local unit tests without Spark/FE/MLflow runtime."""
    if "pyspark" not in sys.modules:
        pyspark_mod = types.ModuleType("pyspark")
        sql_mod = types.ModuleType("pyspark.sql")
        functions_mod = types.ModuleType("pyspark.sql.functions")
        sql_mod.DataFrame = object
        sql_mod.SparkSession = object
        pyspark_mod.sql = sql_mod
        monkeypatch.setitem(sys.modules, "pyspark", pyspark_mod)
        monkeypatch.setitem(sys.modules, "pyspark.sql", sql_mod)
        monkeypatch.setitem(sys.modules, "pyspark.sql.functions", functions_mod)

    if "databricks" not in sys.modules:
        db_mod = types.ModuleType("databricks")
        fe_mod = types.ModuleType("databricks.feature_engineering")
        fe_mod.FeatureEngineeringClient = MagicMock
        db_mod.feature_engineering = fe_mod
        monkeypatch.setitem(sys.modules, "databricks", db_mod)
        monkeypatch.setitem(sys.modules, "databricks.feature_engineering", fe_mod)

    if "mlflow" not in sys.modules:
        mlflow_mod = types.ModuleType("mlflow")
        tracking_mod = types.ModuleType("mlflow.tracking")
        mlflow_mod.set_registry_uri = MagicMock()
        tracking_mod.MlflowClient = MagicMock
        mlflow_mod.tracking = tracking_mod
        monkeypatch.setitem(sys.modules, "mlflow", mlflow_mod)
        monkeypatch.setitem(sys.modules, "mlflow.tracking", tracking_mod)


def test_parse_args_defaults_and_types(monkeypatch):
    _install_runtime_stubs(monkeypatch)
    from pulserisk.scoring.score_batch import parse_args

    args = parse_args([
        "--catalog", "workspace",
        "--schema", "pulserisk_dev",
        "--model-fqn", "workspace.pulserisk_dev.pulserisk_churn_model",
        "--output-table", "workspace.pulserisk_dev.churn_predictions",
    ])
    assert args.catalog == "workspace"
    assert args.schema == "pulserisk_dev"
    assert args.alias == "Champion"
    assert isinstance(args.threshold, float)
    assert args.threshold == 0.5


def test_parse_args_rejects_invalid_threshold(monkeypatch):
    _install_runtime_stubs(monkeypatch)
    from pulserisk.scoring.score_batch import parse_args

    with pytest.raises(SystemExit):
        parse_args([
            "--catalog", "workspace",
            "--schema", "pulserisk_dev",
            "--model-fqn", "workspace.pulserisk_dev.pulserisk_churn_model",
            "--output-table", "workspace.pulserisk_dev.churn_predictions",
            "--threshold", "not-a-float",
        ])


def test_resolve_alias_version_returns_string(monkeypatch):
    _install_runtime_stubs(monkeypatch)
    from pulserisk.scoring.score_batch import resolve_alias_version

    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.return_value = MagicMock(version=7)

    with patch("pulserisk.scoring.score_batch.MlflowClient", return_value=mock_client):
        version = resolve_alias_version(
            "workspace.pulserisk_dev.pulserisk_churn_model",
            "Champion",
        )

    assert version == "7"


def test_resolve_alias_version_returns_none_on_error(monkeypatch):
    _install_runtime_stubs(monkeypatch)
    from pulserisk.scoring.score_batch import resolve_alias_version

    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.side_effect = RuntimeError("not found")

    with patch("pulserisk.scoring.score_batch.MlflowClient", return_value=mock_client):
        version = resolve_alias_version(
            "workspace.pulserisk_dev.pulserisk_churn_model",
            "Champion",
        )

    assert version is None
