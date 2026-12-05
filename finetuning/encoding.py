from __future__ import annotations


SUPPORTED_POOLING = {"cls", "last_token", "mean"}


def apply_text_template(text: str, template: str) -> str:
    """Apply a registered query/document template without interpreting text braces."""
    if template.count("{text}") != 1:
        raise ValueError("Text template must contain exactly one {text} placeholder.")
    return template.replace("{text}", text)


def pool_hidden_state(last_hidden_state, attention_mask, pooling: str):
    """Pool token states for either left- or right-padded transformer batches."""
    import torch

    if pooling == "cls":
        return last_hidden_state[:, 0]
    if pooling == "last_token":
        left_padded = bool(torch.all(attention_mask[:, -1] == 1))
        if left_padded:
            return last_hidden_state[:, -1]
        positions = attention_mask.sum(dim=1) - 1
        batch_indices = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
        return last_hidden_state[batch_indices, positions]
    if pooling == "mean":
        mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
        return (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
    raise ValueError(f"Unknown pooling strategy: {pooling}; expected one of {sorted(SUPPORTED_POOLING)}")
