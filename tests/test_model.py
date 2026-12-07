import torch
from src.model import LSTMRegressor


def test_model_output_shape():
    model = LSTMRegressor(input_size=15)
    sample_input = torch.randn(8, 30, 15)
    predictions = model(sample_input)
    assert predictions.shape == (8,)


def test_model_output_is_finite():
    model = LSTMRegressor(input_size=15)
    sample_input = torch.randn(4, 30, 15)
    predictions = model(sample_input)
    assert torch.isfinite(predictions).all()


def test_model_parameter_count():
    model = LSTMRegressor(input_size=15)
    total_parameters = sum(p.numel() for p in model.parameters())
    assert total_parameters > 0
