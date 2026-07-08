"""Encoder backbones with a multi-class classification head.

Supports:
  * CodeBERT      (microsoft/codebert-base)       -- RoBERTa-family encoder
  * UniXcoder     (microsoft/unixcoder-base)       -- RoBERTa-family encoder
  * GraphCodeBERT (microsoft/graphcodebert-base)   -- RoBERTa-family (ablation)
  * CodeT5        (Salesforce/codet5-base)         -- T5 encoder-decoder

The RoBERTa-family models expose a single 768-d encoder with a leading
``[CLS]``/``<s>`` token, so we pool position 0.  CodeT5 is a T5 *encoder-decoder*
and has **no** classification token; we therefore load only its encoder
(``T5EncoderModel``) and pool with a **masked mean** over the token states.  All
backbones expose a 768-d hidden state, so the same linear head fits all of them.
The classification head is intentionally simple to keep the contribution
centered on the *loss* + *sampling* recipe, not the head.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer, T5EncoderModel

SUPPORTED_MODELS = {
    "codebert":      "microsoft/codebert-base",
    "unixcoder":     "microsoft/unixcoder-base",
    "graphcodebert": "microsoft/graphcodebert-base",
    "codet5":        "Salesforce/codet5-base",
}

# T5-family encoder-decoders: load the encoder only and mean-pool (no [CLS]).
ENCODER_DECODER_MODELS = {"codet5"}


def get_tokenizer(name: str):
    if name not in SUPPORTED_MODELS:
        raise ValueError(f"Unknown model '{name}'. Choices: {list(SUPPORTED_MODELS)}")
    return AutoTokenizer.from_pretrained(SUPPORTED_MODELS[name])


# --------------------------- pooling (unit-testable) -----------------------
def cls_pool(last_hidden_state: torch.Tensor) -> torch.Tensor:
    """Take the hidden state at position 0 (the [CLS]/<s> token)."""
    return last_hidden_state[:, 0, :]


def masked_mean_pool(
    last_hidden_state: torch.Tensor, attention_mask: torch.Tensor
) -> torch.Tensor:
    """Mean of token states over non-pad positions.

    Used for T5-family encoders, which have no dedicated classification token.
    `attention_mask` is 1 for real tokens and 0 for padding.
    """
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)   # (B, L, 1)
    summed = (last_hidden_state * mask).sum(dim=1)                    # (B, H)
    counts = mask.sum(dim=1).clamp(min=1e-9)                         # (B, 1)
    return summed / counts


class CWEClassifier(nn.Module):
    """Encoder + linear head(s).

    Pooling depends on the backbone family:
      * RoBERTa-family (CodeBERT/UniXcoder/GraphCodeBERT): position-0 ([CLS]/<s>).
      * T5-family (CodeT5): masked mean over the encoder's token states.

    When ``num_coarse`` is given, a second linear head over the M coarse CWE
    groups is added (the paper's M1 multi-task mechanism). Both heads read the
    same pooled feature, so the auxiliary coarse signal shapes the shared
    encoder without changing the fine head used at inference time. When
    ``num_coarse`` is None the model is identical to the single-head baseline.
    """

    def __init__(
        self,
        model_name: str,
        num_classes: int,
        dropout: float = 0.1,
        num_coarse: int | None = None,
    ):
        super().__init__()
        if model_name not in SUPPORTED_MODELS:
            raise ValueError(
                f"Unknown model '{model_name}'. Choices: {list(SUPPORTED_MODELS)}"
            )
        self.model_name = model_name
        self.is_encoder_decoder = model_name in ENCODER_DECODER_MODELS
        if self.is_encoder_decoder:
            # Load ONLY the encoder stack of the T5 model -- the decoder is not
            # needed for classification and feeding T5Model without
            # decoder_input_ids would error.
            self.encoder = T5EncoderModel.from_pretrained(SUPPORTED_MODELS[model_name])
        else:
            self.encoder = AutoModel.from_pretrained(SUPPORTED_MODELS[model_name])
        # T5Config maps hidden_size -> d_model, so this works for all families.
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, num_classes)
        # Auxiliary coarse-group head (M1). None for the single-head baseline.
        self.coarse_head = (
            nn.Linear(hidden, num_coarse) if num_coarse is not None else None
        )

    def _encode(self, input_ids, attention_mask):
        """Run the encoder and pool to a single dropped-out feature vector."""
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if self.is_encoder_decoder:
            pooled = masked_mean_pool(out.last_hidden_state, attention_mask)
        else:
            pooled = cls_pool(out.last_hidden_state)
        return self.dropout(pooled)

    def forward(self, input_ids, attention_mask):
        """Fine-class logits (B, K). This is what evaluation/inference uses."""
        return self.head(self._encode(input_ids, attention_mask))

    def forward_both(self, input_ids, attention_mask):
        """Return (fine_logits, coarse_logits) sharing one encoder pass.

        ``coarse_logits`` is None unless the model was built with ``num_coarse``.
        Used by the multi-task (M1) training path to avoid encoding twice.
        """
        feat = self._encode(input_ids, attention_mask)
        fine = self.head(feat)
        coarse = self.coarse_head(feat) if self.coarse_head is not None else None
        return fine, coarse

    @torch.no_grad()
    def predict(self, input_ids, attention_mask):
        self.eval()
        logits = self.forward(input_ids, attention_mask)
        return logits.argmax(dim=-1)
