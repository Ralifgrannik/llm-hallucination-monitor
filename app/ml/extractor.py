from collections.abc import Sequence
from typing import Any

import numpy as np

from app.ml.aggregation import DEFAULT_LAYERS, aggregate_hidden_states


class QwenHiddenStateExtractor:
    """Lazily load Qwen and convert prompt-response pairs into probe features."""

    def __init__(
        self,
        model_name: str,
        device: str = "auto",
        max_length: int = 512,
        selected_layers: Sequence[int] = DEFAULT_LAYERS,
    ) -> None:
        self.model_name = model_name
        self.requested_device = device
        self.max_length = max_length
        self.selected_layers = tuple(selected_layers)
        self._torch: Any | None = None
        self._model: Any | None = None
        self._tokenizer: Any | None = None
        self.device = "cpu"

    def load(self) -> None:
        if self._model is not None:
            return

        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "ML dependencies are missing. Install the project with `pip install .[ml]`."
            ) from exc

        self._torch = torch
        self.device = self._resolve_device(torch)
        dtype = self._resolve_dtype(torch)

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            output_hidden_states=True,
            torch_dtype=dtype,
        )
        self._model.to(self.device)
        self._model.eval()

    def extract(self, prompt: str, response: str) -> np.ndarray:
        self.load()
        assert self._torch is not None
        assert self._model is not None
        assert self._tokenizer is not None

        text = f"{prompt}{response}"
        encoded = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with self._torch.inference_mode():
            outputs = self._model(**encoded, output_hidden_states=True, return_dict=True)
            hidden_states = self._torch.stack(outputs.hidden_states, dim=1)[0]
            feature = aggregate_hidden_states(
                hidden_states,
                encoded["attention_mask"][0],
                selected_layers=self.selected_layers,
            )

        return feature.float().cpu().numpy()

    def _resolve_device(self, torch: Any) -> str:
        if self.requested_device != "auto":
            return self.requested_device
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self, torch: Any) -> Any:
        if self.device == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if self.device == "mps":
            return torch.float16
        return torch.float32
