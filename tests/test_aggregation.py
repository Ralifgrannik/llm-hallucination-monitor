import pytest

from app.ml.aggregation import EXPECTED_FEATURE_DIM, aggregate_hidden_states

torch = pytest.importorskip("torch")


def test_aggregation_returns_expected_qwen_feature_dimension() -> None:
    hidden = torch.randn(25, 8, 896)
    mask = torch.ones(8, dtype=torch.long)
    features = aggregate_hidden_states(hidden, mask)
    assert features.shape == (EXPECTED_FEATURE_DIM,)


def test_aggregation_rejects_empty_input() -> None:
    hidden = torch.randn(25, 8, 896)
    mask = torch.zeros(8, dtype=torch.long)
    with pytest.raises(ValueError, match="no non-padding tokens"):
        aggregate_hidden_states(hidden, mask)
