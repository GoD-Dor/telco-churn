import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from telco_churn.pipeline import build_pipeline


@pytest.fixture
def sample_features():
    return pd.DataFrame(
        {
            "tenure": [1, 5, 12, 24, 36, 48, 60, 72, 3, 9, 18, 30],
            "MonthlyCharges": [20, 35, 50, 65, 80, 95, 110, 120, 25, 45, 70, 90],
            "TotalCharges": [
                20,
                175,
                600,
                1560,
                2880,
                4560,
                6600,
                8640,
                75,
                405,
                1260,
                2700,
            ],
            "Contract": [
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "One year",
                "Two year",
                "Month-to-month",
                "One year",
                "Two year",
            ],
            "InternetService": [
                "DSL",
                "Fiber optic",
                "No",
                "DSL",
                "Fiber optic",
                "No",
                "DSL",
                "Fiber optic",
                "No",
                "DSL",
                "Fiber optic",
                "No",
            ],
            "PaymentMethod": [
                "Electronic check",
                "Mailed check",
                "Bank transfer",
                "Credit card",
                "Electronic check",
                "Mailed check",
                "Bank transfer",
                "Credit card",
                "Electronic check",
                "Mailed check",
                "Bank transfer",
                "Credit card",
            ],
        }
    )


@pytest.fixture
def fitted_pipeline(sample_features):
    target = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

    pipeline = build_pipeline(LogisticRegression(max_iter=1000))
    pipeline.fit(sample_features, target)

    return pipeline
