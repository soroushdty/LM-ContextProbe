"""Fine-tuning scorer for Track 2 (adaptation).

Each fold starts from the same base model (any Hugging Face model that has a
sequence-classification head, encoder or decoder) with one output per output
dimension. It is fine-tuned on that fold's training examples, with binary
cross-entropy against the reference consensus labels (the mean of the
observers' 0/1 labels, so soft targets), and scores held-out examples with a
sigmoid.

The input text is the item, followed by the patient context when there is one::

    {item}

    Patient context:
    {context}

Long inputs are cut from the end, so the item is always kept whole.

``method: lora`` trains low-rank adapters and the classification head
(``peft``, ``pip install lm-contextprobe[adaptation]``); ``method: full``
trains every weight. The adapters of each fold can be saved with the run.

Canonical path: tracks/adaptation/fine_tune.py
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import Any

import numpy as np

from tracks.adaptation.examples import Examples

CONTEXT_HEADER = "\n\nPatient context:\n"

DEFAULTS: dict[str, Any] = {
    "revision": None,
    "method": "lora",
    "lora": {"r": 8, "alpha": 16, "dropout": 0.05, "target_modules": None},
    "epochs": 3,
    "batch_size": 8,
    "learning_rate": 2e-4,
    "weight_decay": 0.0,
    "max_length": 512,
    "device": "auto",
    "torch_dtype": "float32",
    "save_adapters": True,
}

METHODS = ("lora", "full")
DTYPES = ("float32", "bfloat16", "float16")


def validate_fine_tune_config(scorer_cfg: dict[str, Any]) -> dict[str, Any]:
    """Fill defaults into a ``scorer: {name: fine_tune, ...}`` block and check it.

    Raises:
        ValueError: On a missing or invalid setting.
    """
    cfg = copy.deepcopy(DEFAULTS)
    lora = {**cfg["lora"], **(scorer_cfg.get("lora") or {})}
    cfg.update(scorer_cfg)
    cfg["lora"] = lora
    unknown = set(cfg) - set(DEFAULTS) - {"name", "model"}
    if unknown:
        raise ValueError(f"Unknown fine_tune setting(s): {sorted(unknown)}")
    if not cfg.get("model"):
        raise ValueError("scorer.model is required: a Hugging Face model ID or a local path.")
    if cfg["method"] not in METHODS:
        raise ValueError(f"scorer.method must be one of {METHODS}, got {cfg['method']!r}.")
    if cfg["torch_dtype"] not in DTYPES:
        raise ValueError(f"scorer.torch_dtype must be one of {DTYPES}, got {cfg['torch_dtype']!r}.")
    for key in ("epochs", "batch_size", "max_length"):
        if isinstance(cfg[key], bool) or not isinstance(cfg[key], int) or cfg[key] < 1:
            raise ValueError(f"scorer.{key} must be a positive integer, got {cfg[key]!r}.")
    for key in ("learning_rate", "weight_decay"):
        if not isinstance(cfg[key], (int, float)) or cfg[key] < 0:
            raise ValueError(f"scorer.{key} must be a non-negative number, got {cfg[key]!r}.")
    if cfg["learning_rate"] == 0:
        raise ValueError("scorer.learning_rate must be positive.")
    return cfg


def input_texts(examples: Examples) -> list[str]:
    """The model input for each example (see the module docstring)."""
    return [
        item if not context else f"{item}{CONTEXT_HEADER}{context}"
        for item, context in zip(examples.item_texts.astype(str), examples.contexts.astype(str))
    ]


class FineTuneScorer:
    """Fine-tune a fresh copy of the base model on one fold; see the module docstring."""

    name = "fine_tune"

    def __init__(self, scorer_cfg: dict[str, Any], seed: int = 0) -> None:
        self.cfg = validate_fine_tune_config(scorer_cfg)
        self.seed = int(seed)
        self._model: Any = None
        self._tokenizer: Any = None
        self._device: Any = None
        self.n_parameters: int | None = None
        self.n_trainable: int | None = None
        self.train_losses: list[float] = []

    # -- model -------------------------------------------------------------

    def _load(self, n_labels: int) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        cfg = self.cfg
        if cfg["device"] == "auto":
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self._device = torch.device(cfg["device"])
        torch.manual_seed(self.seed)

        tokenizer = AutoTokenizer.from_pretrained(cfg["model"], revision=cfg["revision"])
        model = AutoModelForSequenceClassification.from_pretrained(
            cfg["model"],
            revision=cfg["revision"],
            num_labels=n_labels,
            problem_type="multi_label_classification",
            dtype=getattr(torch, cfg["torch_dtype"]),
            ignore_mismatched_sizes=True,
        )
        if tokenizer.pad_token is None:
            # Decoder models often have no pad token; padding is masked anyway.
            tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = tokenizer.pad_token_id
        self.n_parameters = int(sum(p.numel() for p in model.parameters()))

        if cfg["method"] == "lora":
            try:
                from peft import LoraConfig, TaskType, get_peft_model
            except ImportError as exc:
                raise ImportError(
                    "scorer.method 'lora' needs peft: pip install 'lm-contextprobe[adaptation]'"
                ) from exc
            lora = cfg["lora"]
            model = get_peft_model(
                model,
                LoraConfig(
                    task_type=TaskType.SEQ_CLS,
                    r=lora["r"],
                    lora_alpha=lora["alpha"],
                    lora_dropout=lora["dropout"],
                    target_modules=lora["target_modules"],
                ),
            )
        self.n_trainable = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
        self._model = model.to(self._device)
        self._tokenizer = tokenizer

    def _encode(self, texts: list[str]) -> Any:
        enc = self._tokenizer(
            texts,
            truncation=True,
            max_length=self.cfg["max_length"],
            padding=True,
            return_tensors="pt",
        )
        return {k: v.to(self._device) for k, v in enc.items()}

    # -- Scorer protocol ---------------------------------------------------

    def fit(self, train: Examples) -> None:
        import torch

        if len(train) == 0:
            raise ValueError("No training examples.")
        self._load(train.labels.shape[1])
        cfg = self.cfg
        texts = input_texts(train)
        labels = torch.tensor(train.labels, dtype=torch.float32)
        params = [p for p in self._model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"]
        )
        order_rng = np.random.default_rng(self.seed)
        self._model.train()
        self.train_losses = []
        for epoch in range(cfg["epochs"]):
            total, n_seen = 0.0, 0
            order = order_rng.permutation(len(texts))
            for start in range(0, len(texts), cfg["batch_size"]):
                idx = order[start:start + cfg["batch_size"]]
                logits = self._model(**self._encode([texts[i] for i in idx])).logits
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits.float(), labels[idx].to(self._device)
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += float(loss.detach()) * len(idx)
                n_seen += len(idx)
            self.train_losses.append(total / n_seen)
            logging.info(f"  epoch {epoch + 1}/{cfg['epochs']}: training loss {self.train_losses[-1]:.4f}")

    def predict(self, examples: Examples) -> np.ndarray:
        import torch

        if self._model is None:
            raise RuntimeError("fit() must be called before predict().")
        texts = input_texts(examples)
        self._model.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(texts), self.cfg["batch_size"]):
                logits = self._model(**self._encode(texts[start:start + self.cfg["batch_size"]])).logits
                out.append(torch.sigmoid(logits.float()).cpu().numpy())
        return np.vstack(out) if out else np.empty((0, 0))

    # -- extras used by the runner ----------------------------------------

    def save(self, path: Path) -> Path | None:
        """Save the fold's LoRA adapters (and head) if configured; full models are not saved."""
        if self.cfg["method"] != "lora" or not self.cfg["save_adapters"] or self._model is None:
            return None
        path.mkdir(parents=True, exist_ok=True)
        self._model.save_pretrained(str(path))
        return path

    def describe(self) -> dict[str, Any]:
        """Settings and sizes for the run manifest."""
        return {
            "model": self.cfg["model"],
            "revision": self.cfg["revision"],
            "method": self.cfg["method"],
            "n_parameters": self.n_parameters,
            "n_trainable_parameters": self.n_trainable,
            "settings": {k: v for k, v in self.cfg.items() if k not in ("name", "model", "revision")},
        }

    def close(self) -> None:
        """Release the model (and GPU memory) after the fold."""
        self._model = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
