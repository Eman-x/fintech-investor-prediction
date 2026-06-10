import pandas as pd
import pytest

from investor_prediction.config import FEATURES, TARGET, TARGET_CLASSES
from investor_prediction.data import clean, split_features_target


@pytest.fixture
def raw_frame():
    return pd.DataFrame(
        {
            "browser": ["Chrome", "Safari", "Firefox"],
            "device_type": ["Desktop", "Mobile", "Desktop"],
            "os": ["Windows", "iOS", "Linux"],
            "path1": ["investor", " ", "support"],
            "path2": ["opportunity", "", "faq"],
            "path3": [" ", "Vn16", "list"],
            "event_type": ["click", "no action", "submit"],
            "day_name": ["Tuesday", "Friday", "Monday"],
            "day_parts": ["Evening", "Night", "Morning"],
            "week_label": ["Weekday", "Weekend", "Weekday"],
            "duration_minutes": [22.17, 9.88, 35.0],
            "total_pages": [28, 2, 80],
            "number_of_pages": [3, 3, 5],
            TARGET: ["No", "Yes", "Maybe"],
        }
    )


def test_clean_normalizes_blank_paths(raw_frame):
    out = clean(raw_frame)
    assert (out.loc[1, ["path1", "path2"]] == "none").all()
    assert out.loc[0, "path3"] == "none"


def test_clean_drops_unknown_target(raw_frame):
    raw_frame.loc[1, TARGET] = "???"
    out = clean(raw_frame)
    assert len(out) == 2
    assert set(out[TARGET]) <= set(TARGET_CLASSES)


def test_split_features_target(raw_frame):
    X, y = split_features_target(clean(raw_frame))
    assert list(X.columns) == FEATURES
    assert y.tolist() == [0, 1, 2]
