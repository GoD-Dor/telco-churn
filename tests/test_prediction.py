import numpy as np


def test_prediction_probabilities(fitted_pipeline, sample_features):
    probabilities = fitted_pipeline.predict_proba(sample_features)

    assert probabilities.shape == (len(sample_features), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0, atol=1e-8)

    positive_index = list(fitted_pipeline.classes_).index(1)
    positive_scores = probabilities[:, positive_index]

    assert len(positive_scores) == len(sample_features)
