import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_and_register(
    training_set,
    model_fqn: str = "workspace.pulserisk_dev.pulserisk_churn_model",
    experiment_name: str = "/Users/juan-pablo.fuentes-higuera@capgemini.com/pulserisk/pulserisk_churn_dev",
):
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_experiment(experiment_name)

    df = training_set.load_df().toPandas()
    feature_cols = ["spend_30d", "fail_rate_30d", "tenure_days"]
    X = df[feature_cols].fillna(0.0)
    y = df["churned_30d"].astype(int)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = [
        {"name": "logreg_c_0.1", "C": 0.1},
        {"name": "logreg_c_1.0", "C": 1.0},
    ]

    best_loss = float("inf")
    best_run_id = None
    best_signature = None

    with mlflow.start_run(run_name="pulserisk_parent_run") as parent_run:
        mlflow.set_tag("project", "pulserisk")
        mlflow.set_tag("metric_primary", "val_log_loss")

        for cfg in candidates:
            with mlflow.start_run(run_name=cfg["name"], nested=True) as child_run:
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(C=cfg["C"], max_iter=500)),
                ])
                pipe.fit(X_train, y_train)

                val_proba = pipe.predict_proba(X_val)[:, 1]
                val_loss = log_loss(y_val, val_proba)
                val_auc = roc_auc_score(y_val, val_proba)

                mlflow.log_param("C", cfg["C"])
                mlflow.log_metric("val_log_loss", val_loss)
                mlflow.log_metric("val_roc_auc", val_auc)

                signature = infer_signature(X_train, pipe.predict_proba(X_train)[:, 1])
                mlflow.sklearn.log_model(
                    sk_model=pipe,
                    artifact_path="model",
                    signature=signature,
                )

                if val_loss < best_loss:
                    best_loss = val_loss
                    best_run_id = child_run.info.run_id
                    best_signature = signature

        mlflow.log_metric("best_val_log_loss", best_loss)
        mlflow.log_param("best_run_id", best_run_id)

        model_uri = f"runs:/{best_run_id}/model"
        registered = mlflow.register_model(model_uri=model_uri, name=model_fqn)

        client = MlflowClient()
        client.set_registered_model_alias(
            name=model_fqn,
            alias="Challenger",
            version=registered.version,
        )

        return {
            "parent_run_id": parent_run.info.run_id,
            "best_run_id": best_run_id,
            "model_fqn": model_fqn,
            "version": registered.version,
            "val_log_loss": best_loss,
        }
