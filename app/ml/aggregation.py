from collections.abc import Sequence
from typing import Any

DEFAULT_LAYERS = (14, 16, 18, 22)
EXPECTED_FEATURE_DIM = 8064


def aggregate_hidden_states(
    hidden_states: Any,
    attention_mask: Any,
    selected_layers: Sequence[int] = DEFAULT_LAYERS,
    final_token_count: int = 25,
) -> Any:
    """Aggregate Qwen hidden states using the strategy from the research project."""
    if attention_mask.device != hidden_states.device:
        attention_mask = attention_mask.to(hidden_states.device)

    n_layers, _, _ = hidden_states.shape
    real_indices = attention_mask.nonzero(as_tuple=True)[0]
    if len(real_indices) == 0:
        raise ValueError("The tokenized input contains no non-padding tokens")

    response_len = min(len(real_indices), final_token_count)
    response_indices = real_indices[-response_len:]
    features = []

    for layer_idx in selected_layers:
        if layer_idx >= n_layers:
            raise ValueError(
                f"Requested layer {layer_idx}, but the model returned only {n_layers} states"
            )
        response_tokens = hidden_states[layer_idx, response_indices]
        features.append(response_tokens.mean(dim=0))
        features.append(response_tokens.max(dim=0).values)

    final_index = response_indices[-1]
    residual = hidden_states[-1, final_index] - hidden_states[-2, final_index]
    features.append(residual)

    import torch

    result = torch.cat(features, dim=0)
    if result.numel() != EXPECTED_FEATURE_DIM:
        raise ValueError(
            f"Expected {EXPECTED_FEATURE_DIM} features for Qwen2.5-0.5B, got {result.numel()}"
        )
    return result
