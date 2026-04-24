from typing import TYPE_CHECKING

import torch.nn.functional as F

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


def get_features_and_gradients(
    inputs: "dict[str, torch.Tensor]",
    model: "PreTrainedModel",  # e.g., Qwen3VLForConditionalGeneration
) -> "dict[str, torch.Tensor | None]":
    # raise an error if batch_size > 1
    if inputs["input_ids"].shape[0] > 1:
        raise ValueError(
            "Batch size > 1 is not supported in get_features_and_gradients()."
        )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    model.zero_grad()
    outputs = model(**inputs, output_hidden_states=True)

    # To extract gradients for hidden states, they must have retain_grad() called
    for h in outputs.hidden_states:
        if h.requires_grad:
            h.retain_grad()

    loss = outputs.loss
    loss.backward()

    # hidden_states is a tuple of (embedding_layer, layer_0, layer_1, ..., last_layer)
    hidden_states = outputs.hidden_states
    num_layers = len(hidden_states)

    # Select first (1), mid (num_layers // 2), and last (num_layers - 1) layers
    # index 0 is the embedding layer, so we start from 1 for the first transformer layer
    layer_ids = {
        "layer_0": 1,
        "layer_mid": num_layers // 2,
        "layer_n": num_layers - 1,
    }

    # extract all first-order primitives per sample, including:
    # - hidden states
    # - gradients
    # - loss (and in turn, perplexity)
    # we will compute second-order metrics/features from these later
    # second-order: e.g., perplexity, grad norm, seq-mean hidden states etc.
    out: dict[str, torch.Tensor | None] = {}
    for layername, layer_idx in layer_ids.items():
        h_state = hidden_states[layer_idx]
        # 3D vector (batch, seq_len, hidden_dim) -> (batch, hidden_dim)
        out[f"feat_tokenmean_{layername}"] = h_state.mean(1).detach().cpu()
        out[f"feat_tokenlast_{layername}"] = h_state[:, -1, :].detach().cpu()

        # gradients: similar to features, but may be None
        if h_state.grad is not None:
            out[f"grad_tokenmean_{layername}"] = h_state.grad.mean(1).detach().cpu()
            out[f"grad_tokenlast_{layername}"] = h_state.grad[:, -1, :].detach().cpu()
        else:
            out[f"grad_tokenmean_{layername}"] = None
            out[f"grad_tokenlast_{layername}"] = None

    # logits are large, so we save second-order features derived from logits, e.g., entropy, El2N
    # logits (batch, seq_len, vocab_size)
    logits = outputs.logits
    # entropy per token + mean over all tokens:
    # (batch, seq_len, vocab_size) -entropy-> (batch, seq_len) -mean-> (batch,)
    entropy = -(
        (F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1))
        .sum(dim=-1)
        .mean(dim=-1)
        .detach()
        .cpu()
    )

    # labels (batch, seq_len)
    # El2N: mean L2 norm of (softmax - one_hot) over valid tokens, shape (batch,)
    el2n = None
    entropy_on_labels = None
    if (labels := inputs.get("labels")) is not None:
        # HuggingFace CausalLM convention: model shifts internally, so we match that
        # (batch, seq_len-1, vocab)
        shift_logits = logits[:, :-1, :].contiguous()
        # (batch, seq_len-1)
        shift_labels = labels[:, 1:].contiguous()
        mask = (shift_labels != -100).float()
        mask_count = mask.sum(dim=-1).clamp(min=1)

        # El2N: mean L2 norm of (softmax - one_hot) over valid tokens, shape (batch,)
        shift_probs = F.softmax(shift_logits, dim=-1)
        valid_labels = shift_labels.clone()
        valid_labels[valid_labels == -100] = 0  # temp fill to avoid index error
        one_hot = F.one_hot(valid_labels, num_classes=shift_logits.shape[-1]).float()
        one_hot[shift_labels == -100] = 0.0
        # (batch, seq_len-1) -masked_mean-> (batch,)
        el2n_per_token = (shift_probs - one_hot).norm(dim=-1)
        el2n = ((el2n_per_token * mask).sum(dim=-1) / mask_count).detach().cpu()

        # entropy on label tokens only: mask out -100 positions
        # (batch, seq_len-1) -masked_mean-> (batch,)
        entropy_per_token = -(shift_probs * F.log_softmax(shift_logits, dim=-1)).sum(
            dim=-1
        )
        entropy_on_labels = (
            ((entropy_per_token * mask).sum(dim=-1) / mask_count).detach().cpu()
        )

    # we have ensured batch_size=1
    # feature/gradient vectors of shape (batch_size, hidden_dim)
    return out | {
        # a few scalar scores of shape (batch_size,)
        "loss": loss.detach().cpu().view(-1),
        "entropy": entropy,
        "entropy_on_labels": entropy_on_labels,
        "el2n": el2n,
    }
