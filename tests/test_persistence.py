import joblib
import numpy as np


def test_reload_preserves_predictions(tmp_path, fitted_pipeline, sample_features):
    artifact = tmp_path / "pipeline.joblib"

    before = fitted_pipeline.predict_proba(sample_features)

    joblib.dump(fitted_pipeline, artifact)
    loaded = joblib.load(artifact)

    after = loaded.predict_proba(sample_features)

    np.testing.assert_allclose(before, after, rtol=1e-7, atol=1e-9)
