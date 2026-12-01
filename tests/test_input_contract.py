import numpy as np
import pytest

from telco_churn.pipeline import predict_customers


def test_missing_required_feature_is_rejected(fitted_pipeline, sample_features):
    broken = sample_features.drop(columns=["Contract"])

    with pytest.raises(ValueError, match="Missing required features: Contract"):
        predict_customers(fitted_pipeline, broken)


def test_missing_value_and_unknown_category(fitted_pipeline, sample_features):
    modified = sample_features.copy()

    modified.loc[0, "TotalCharges"] = np.nan
    modified.loc[1, "Contract"] = "Unknown contract"

    assert "Unknown contract" not in sample_features["Contract"].values

    predictions = predict_customers(fitted_pipeline, modified)

    assert len(predictions) == len(modified)
    assert set(predictions).issubset({0, 1})
