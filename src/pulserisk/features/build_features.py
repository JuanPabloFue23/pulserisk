from __future__ import annotations

from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def build_customer_billing_features(
    spark: SparkSession,
    catalog: str,
    schema: str,
    lookback_days: int = 30,
) -> str:
    """Build and materialize UC feature table with point-in-time keys."""
    events = spark.table(f"{catalog}.{schema}.billing_events")
    customers = spark.table(f"{catalog}.{schema}.customers")

    # 1. Evitar duplicados/nulos en claves antes de materializar la Feature Table
    clean_events = events.filter(
        F.col("customer_id").isNotNull() & F.col("event_ts").isNotNull()
    )

    # 2. Ventana rodante estricta por cliente (evita el sesgo de agrupar solo por event_ts exacto)
    w_customer = (
        F.Window.partitionBy("customer_id")
        .orderBy(F.col("event_ts").cast("long"))
        .rangeBetween(-lookback_days * 86400, 0)
    )

    rolling_events = (
        clean_events.withColumn("spend_30d", F.sum("amount").over(w_customer))
        .withColumn("fail_rate_30d", F.avg("payment_failed").over(w_customer))
        .select("customer_id", "event_ts", "spend_30d", "fail_rate_30d")
        .dropDuplicates(["customer_id", "event_ts"])
    )

    # 3. Unir atributos estáticos/de alta y calcular antigüedad al momento del evento
    features = (
        rolling_events.join(
            customers.select("customer_id", "signup_ts"),
            on="customer_id",
            how="inner",
        )
        .withColumn(
            "tenure_days",
            F.datediff(F.to_date("event_ts"), F.to_date("signup_ts")),
        )
        .select(
            "customer_id",
            "event_ts",
            "spend_30d",
            "fail_rate_30d",
            "tenure_days",
        )
    )

    table_name = f"{catalog}.{schema}.customer_billing_features"
    fe = FeatureEngineeringClient()

    # 4. Crear la tabla si no existe; si ya existe, hacer merge/upsert
    if not spark.catalog.tableExists(table_name):
        fe.create_table(
            name=table_name,
            primary_keys=["customer_id"],
            timestamp_keys=["event_ts"],
            df=features,
            description="Customer billing features with timestamp for point-in-time joins",
        )
    else:
        fe.write_table(name=table_name, df=features, mode="merge")

    return table_name


def build_pit_training_set(spark: SparkSession, catalog: str, schema: str):
    """Build a leakage-free training set using point-in-time lookup on label_ts."""
    labels_df = spark.table(f"{catalog}.{schema}.labels_30d")
    fe = FeatureEngineeringClient()

    lookups = [
        FeatureLookup(
            table_name=f"{catalog}.{schema}.customer_billing_features",
            lookup_key="customer_id",
            timestamp_lookup_key="label_ts",
            feature_names=["spend_30d", "fail_rate_30d", "tenure_days"],
        )
    ]

    return fe.create_training_set(
        df=labels_df,
        feature_lookups=lookups,
        label="churned_30d",
        exclude_columns=["customer_id", "label_ts"],
    )
