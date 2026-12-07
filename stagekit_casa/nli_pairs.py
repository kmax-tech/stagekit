"""Pairwise NLI scoring with a named sequence-classification model.

One flat list of (premise, hypothesis) pairs in, one probability dict per
pair out, in order. CASA's probability estimation (Liu et al. 2024, §2.4)
uses ``facebook/bart-large-mnli`` with the revised context as premise and
the conclusion as hypothesis; the model name is a parameter because it
is part of the run identity (declared stage config), not a constant.

The labels come from the model's own ``id2label``, so any MNLI-style
checkpoint scores the same way.

Ported from the lab's ``casa.py::NLI`` (counterfactual-worlds
06-casa-repro): ``truncation=True, max_length=1024`` replaces the
``truncation_strategy='only_first'`` of CASA's released code, which
current transformers no longer accepts.
"""

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_NLI_MODEL = "facebook/bart-large-mnli"
DEFAULT_MAX_LENGTH = 1024

#: Device is a node property, not run identity (same rule as timeouts).
DEVICE_ENV = "NLI_DEVICE"

_loaded: dict[str, tuple] = {}


def _load(model_name: str):
    """Tokenizer, model and lowercased label map, loaded once per name."""
    if model_name not in _loaded:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = os.getenv(DEVICE_ENV, "cpu")
        logger.info("Loading NLI model %s on %s", model_name, device)
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        model.eval()
        model.to(device)
        id2label = {i: str(label).lower() for i, label in model.config.id2label.items()}
        _loaded[model_name] = (tokenizer, model, id2label, device, torch)
    return _loaded[model_name]


def score_pairs(
    pairs: list[tuple[str, str]],
    *,
    model_name: str = DEFAULT_NLI_MODEL,
    batch_size: int = 16,
    max_length: int = DEFAULT_MAX_LENGTH,
) -> list[dict[str, float]]:
    """Softmax label probabilities for every (premise, hypothesis) pair.

    Args:
        pairs: ``(premise, hypothesis)`` texts; an empty premise is scored
            like any other text (the caller decides what it means).
        model_name: Hugging Face id of an MNLI-style classifier.
        batch_size: Pairs per forward pass.
        max_length: Token cap for the pair (truncation on both sides).

    Returns:
        One ``{label: probability}`` dict per pair, in input order, with
        the model's own label names lowercased (for MNLI checkpoints:
        ``contradiction``, ``neutral``, ``entailment``).
    """
    if not pairs:
        return []
    tokenizer, model, id2label, device, torch = _load(model_name)
    out: list[dict[str, float]] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start:start + batch_size]
        inputs = tokenizer(
            [p for p, _ in chunk], [h for _, h in chunk],
            return_tensors="pt", padding=True, truncation=True, max_length=max_length,
        ).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(**inputs).logits, dim=-1).cpu()
        for row in probs:
            out.append({id2label[i]: float(row[i]) for i in range(len(row))})
    return out
