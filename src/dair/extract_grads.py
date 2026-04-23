from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from transformers import PreTrainedModel


def get_features_and_gradients(
    inputs: "dict[str, torch.Tensor]",
    model: "PreTrainedModel",  # e.g., Qwen3VLForConditionalGeneration
) -> "dict[str, torch.Tensor | None]":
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

    # extract all first-order stuff, including:
    # - hidden states
    # - gradients
    # - logits & labels (and therefore loss)
    # we will compute second-order metrics/features from these later
    # second-order: e.g., perplexity, El2N, grad norm, seq-mean hidden states etc.
    res: dict[str, torch.Tensor | None] = {}
    for layername, layer_idx in layer_ids.items():
        h_state = hidden_states[layer_idx]
        # 3D vector (batch, seq_len, hidden_dim)
        res[f"feat_{layername}"] = h_state.detach().cpu()

        # gradients: similar to features, but may be None
        if h_state.grad is not None:
            res[f"grad_{layername}"] = h_state.grad.detach().cpu()
        else:
            res[f"grad_{layername}"] = None

    # logits (batch, seq_len, vocab_size)
    res["logits"] = outputs.logits.detach().cpu()

    # labels (batch, seq_len)
    if (labels := inputs.get("labels")) is not None:
        res["labels"] = labels.detach().cpu()

    return res
