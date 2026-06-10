"""Feature and target definitions shared by training, evaluation and serving."""

CATEGORICAL_FEATURES = [
    "browser",
    "device_type",
    "os",
    "path1",
    "path2",
    "path3",
    "event_type",
    "day_name",
    "day_parts",
    "week_label",
]

NUMERIC_FEATURES = [
    "duration_minutes",
    "total_pages",
    "number_of_pages",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

TARGET = "invest"

# "Maybe" = visitors who started an investment but dropped out at the last
# step — the class marketing most wants to catch.
TARGET_CLASSES = {"No": 0, "Yes": 1, "Maybe": 2}
TARGET_LABELS = {v: k for k, v in TARGET_CLASSES.items()}

DEFAULT_MODEL_PATH = "models/model.joblib"
RANDOM_STATE = 42
