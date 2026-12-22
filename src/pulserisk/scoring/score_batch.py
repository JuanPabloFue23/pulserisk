from __future__ import annotations

import argparse
import mlflow
from databricks.feature_engineering import FeatureEngineeringClient
from mlflow.tracking import MlflowClient
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F


def resolve_alias_version(model_fqn: str, alias: str) -> str | None:
    """Resolve the registered model version currently bound to a UC alias."""
    client = MlflowClient()
    try:
        mv = client.get_model_version_by_alias(name=model_fqn, alias=alias)
        return str(mv.version)
    except Exception:
        return None


def score_batch(
    spark: SparkSession,
    scoring_df: DataFrame,
    catalog: str = "workspace",
    schema: str = "pulserisk_dev",
    model_fqn: str = "workspace.pulserisk_dev.pulserisk_churn_model",
    alias: str = "Champion",
    output_table: str | None = None,
    prediction_threshold: float = 0.5,
) -> str:
    """Score a batch DataFrame using a UC model alias and FeatureEngineeringClient."""
    mlflow.set_registry_uri("databricks-uc")
    fe = FeatureEngineeringClient()

    model_uri = f"models:/{model_fqn}@{alias}"
    resolved_version = resolve_alias_version(model_fqn=model_fqn, alias=alias)

    scored_df = fe.score_batch(
        df=scoring_df,
        model_uri=model_uri,
        result_type="double",
    )

    # Normalize output column naming across sklearn/pyfunc prediction outputs
    pred_col = "prediction" if "prediction" in scored_df.columns else scored_df.columns[-1]

    out_df = (
        scored_df.withColumn("churn_score", F.col(pred_col).cast("double"))
        .withColumn(
            "predicted_churn",
            F.when(F.col("churn_score") >= F.lit(prediction_threshold), F.lit(1)).otherwise(F.lit(0)),
        )
        .withColumn("model_fqn", F.lit(model_fqn))
        .withColumn("model_alias", F.lit(alias))
        .withColumn("model_version", F.lit(resolved_version))
        .withColumn("scored_at", F.current_timestamp())
    )

    target_table = output_table or f"{catalog}.{schema}.churn_predictions"

    (
        out_df.write.format("delta")
        .mode("append")
        .option("mergeSchema", "true")
        .saveAsTable(target_table)
    )

    return target_table


""" if __name__ == "__main__":
    spark = SparkSession.builder.getOrCreate()
    # Example input: customers to score with a point-in-time cutoff timestamp
    scoring_input = (
        spark.table("workspace.pulserisk_dev.customers")
        .select("customer_id")
        .withColumn("event_ts", F.current_timestamp())
    )
    table = score_batch(
        spark=spark,
        scoring_df=scoring_input,
        catalog="workspace",
        schema="pulserisk_dev",
        model_fqn="workspace.pulserisk_dev.pulserisk_churn_model",
        alias="Champion",
    )
    print(f"Wrote batch predictions to {table}") """


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="PulseRisk batch scoring job")
    parser.add_argument("--catalog", required=True, help="Unity Catalog catalog name")
    parser.add_argument("--schema", required=True, help="Unity Catalog schema name")
    parser.add_argument("--model-fqn", required=True, help="Three-level UC model FQN")
    parser.add_argument(
        "--alias",
        default="Champion",
        help="UC model alias (e.g., Champion or Challenger)",
    )
    parser.add_argument(
        "--output-table",
        required=True,
        help="Destination Delta table (catalog.schema.table)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability cutoff for churn prediction",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spark = SparkSession.builder.getOrCreate()

    scoring_input = (
        spark.table(f"{args.catalog}.{args.schema}.customers")
        .select("customer_id")
        .withColumn("event_ts", F.current_timestamp())
    )

    table = score_batch(
        spark=spark,
        scoring_df=scoring_input,
        catalog=args.catalog,
        schema=args.schema,
        model_fqn=args.model_fqn,
        alias=args.alias,
        output_table=args.output_table,
        prediction_threshold=args.threshold,
    )
    print(f"Wrote batch predictions to {table}")


if __name__ == "__main__":
    main()

