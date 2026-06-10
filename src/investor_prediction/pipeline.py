"""Model pipeline: preprocessing, oversampling and the XGBoost classifier."""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE


def build_pipeline() -> Pipeline:
    """End-to-end pipeline so raw session rows go in and predictions come out.

    SMOTE only runs at fit time (the training fold), never at predict time,
    which keeps the original notebook's oversampling without leaking it into
    evaluation.
    """
    preprocess = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ]
    )
    model = XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", model),
        ]
    )
