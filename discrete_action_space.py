from __future__ import annotations

from typing import Iterable

import torch


# Full legacy action space kept for checkpoint compatibility.
LEGACY_DISCRETE_ACTION_NAMES: tuple[str, ...] = (
    "stop",
    "forward",
    "backward",
    "turn_left",
    "turn_right",
    "forward_left",
    "forward_right",
    "backward_left",
    "backward_right",
)

LEGACY_DISCRETE_ACTION_VECTORS = torch.tensor(
    [
        [0.0, 0.0],
        [1.0, 0.0],
        [-1.0, 0.0],
        [0.0, 1.0],
        [0.0, -1.0],
        [1.0, 1.0],
        [1.0, -1.0],
        [-1.0, 1.0],
        [-1.0, -1.0],
    ],
    dtype=torch.float32,
)


# Old project-local active space: 6 actions, including stop.
OLD_ACTIVE_LEGACY_ACTION_IDS: tuple[int, ...] = (
    0,
    1,
    3,
    4,
    5,
    6,
)

# Current active space: 5 actions, stop removed.
ACTIVE_LEGACY_ACTION_IDS: tuple[int, ...] = (
    1,
    3,
    4,
    5,
    6,
)

_ACTIVE_LEGACY_ACTION_ID_TENSOR = torch.tensor(
    ACTIVE_LEGACY_ACTION_IDS,
    dtype=torch.long,
)
_OLD_ACTIVE_TO_CURRENT_KEEP_INDICES = torch.tensor(
    [1, 2, 3, 4, 5],
    dtype=torch.long,
)

LEGACY_TO_ACTIVE_ACTION_ID: dict[int, int] = {
    legacy_id: new_id
    for new_id, legacy_id in enumerate(ACTIVE_LEGACY_ACTION_IDS)
}

DISCRETE_ACTION_NAMES: tuple[str, ...] = tuple(
    LEGACY_DISCRETE_ACTION_NAMES[legacy_id]
    for legacy_id in ACTIVE_LEGACY_ACTION_IDS
)

DISCRETE_ACTION_VECTORS = LEGACY_DISCRETE_ACTION_VECTORS.index_select(
    0,
    _ACTIVE_LEGACY_ACTION_ID_TENSOR,
).clone()

LEGACY_NUM_DISCRETE_ACTIONS = int(LEGACY_DISCRETE_ACTION_VECTORS.shape[0])
OLD_ACTIVE_NUM_DISCRETE_ACTIONS = int(len(OLD_ACTIVE_LEGACY_ACTION_IDS))
NUM_DISCRETE_ACTIONS = int(DISCRETE_ACTION_VECTORS.shape[0])
ACTION_SPACE_NAME = f"discrete{NUM_DISCRETE_ACTIONS}"

_VECTOR_TO_ID = {
    (int(vector[0].item()), int(vector[1].item())): action_id
    for action_id, vector in enumerate(DISCRETE_ACTION_VECTORS)
}


def _normalize_action_id_tensor(action_id, device=None) -> torch.Tensor:
    if isinstance(action_id, torch.Tensor):
        action_id_tensor = action_id.to(device=device, dtype=torch.long)
    else:
        action_id_tensor = torch.as_tensor(action_id, device=device, dtype=torch.long)

    if action_id_tensor.ndim > 1 and action_id_tensor.shape[-1] == 1:
        action_id_tensor = action_id_tensor.squeeze(-1)
    return action_id_tensor


def _nearest_action_id_from_vectors(vectors: torch.Tensor) -> torch.Tensor:
    if vectors.shape[-1] != 2:
        raise ValueError(f"Action vectors must have trailing dim 2, got {tuple(vectors.shape)}")

    candidate_vectors = DISCRETE_ACTION_VECTORS.to(
        device=vectors.device,
        dtype=vectors.dtype,
    )
    flat_vectors = vectors.reshape(-1, 2)
    squared_dist = ((flat_vectors[:, None, :] - candidate_vectors[None, :, :]) ** 2).sum(dim=-1)
    nearest_ids = torch.argmin(squared_dist, dim=-1)
    return nearest_ids.reshape(*vectors.shape[:-1])


def action_id_to_name(action_id: int) -> str:
    index = int(action_id)
    if index < 0 or index >= NUM_DISCRETE_ACTIONS:
        raise ValueError(f"Invalid action id: {index}")
    return DISCRETE_ACTION_NAMES[index]


def action_id_to_vector(
    action_id,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    action_id_tensor = _normalize_action_id_tensor(action_id, device=device)
    if torch.any(action_id_tensor < 0) or torch.any(action_id_tensor >= NUM_DISCRETE_ACTIONS):
        raise ValueError("Action id out of range")
    vectors = DISCRETE_ACTION_VECTORS.to(device=action_id_tensor.device, dtype=dtype)
    selected = vectors.index_select(0, action_id_tensor.reshape(-1))
    return selected.reshape(*action_id_tensor.shape, 2)


def batch_action_id_to_vector(
    action_ids: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    return action_id_to_vector(action_ids, device=action_ids.device, dtype=dtype)


def _quantize_action_vector(action: torch.Tensor) -> torch.Tensor:
    quantized = torch.round(action).to(dtype=torch.int64)
    return torch.clamp(quantized, min=-1, max=1)


def action_vector_to_id(
    action,
    *,
    strict: bool = True,
    atol: float = 1e-4,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    if isinstance(action, torch.Tensor):
        action_tensor = action.to(device=device, dtype=torch.float32)
    else:
        action_tensor = torch.as_tensor(action, device=device, dtype=torch.float32)

    if action_tensor.shape[-1] != 2:
        raise ValueError(f"Action vectors must have trailing dim 2, got {tuple(action_tensor.shape)}")

    quantized = _quantize_action_vector(action_tensor)
    if strict:
        mismatch = (action_tensor - quantized.to(dtype=action_tensor.dtype)).abs() > float(atol)
        if bool(mismatch.any().item()):
            raise ValueError(
                "strict=True requires action vectors to already be quantized to {-1, 0, 1}"
            )

    flat_quantized = quantized.reshape(-1, 2).cpu()
    action_ids: list[int] = []
    fallback_mask: list[bool] = []
    for vector in flat_quantized:
        key = (int(vector[0].item()), int(vector[1].item()))
        if key in _VECTOR_TO_ID:
            action_ids.append(_VECTOR_TO_ID[key])
            fallback_mask.append(False)
        else:
            action_ids.append(-1)
            fallback_mask.append(True)

    result = torch.tensor(action_ids, device=action_tensor.device, dtype=torch.long)
    if any(fallback_mask):
        if strict:
            invalid_vector = flat_quantized[fallback_mask.index(True)].tolist()
            raise ValueError(f"Action vector is not in the active discrete space: {invalid_vector}")
        fallback_indices = torch.tensor(fallback_mask, device=action_tensor.device, dtype=torch.bool)
        nearest_ids = _nearest_action_id_from_vectors(action_tensor.reshape(-1, 2)[fallback_indices])
        result[fallback_indices] = nearest_ids.to(device=action_tensor.device, dtype=torch.long)

    return result.reshape(*action_tensor.shape[:-1])


def batch_action_vector_to_id(
    actions: torch.Tensor,
    *,
    strict: bool = True,
    atol: float = 1e-4,
) -> torch.Tensor:
    return action_vector_to_id(actions, strict=strict, atol=atol, device=actions.device)


def convert_legacy_action_id_to_active(
    action_id,
    *,
    strict: bool = True,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    legacy_id_tensor = _normalize_action_id_tensor(action_id, device=device)
    if torch.any(legacy_id_tensor < 0) or torch.any(legacy_id_tensor >= LEGACY_NUM_DISCRETE_ACTIONS):
        raise ValueError("Legacy action id out of range")

    flat_legacy_ids = legacy_id_tensor.reshape(-1)
    flat_new_ids = torch.full_like(flat_legacy_ids, fill_value=-1)

    for legacy_id, new_id in LEGACY_TO_ACTIVE_ACTION_ID.items():
        flat_new_ids[flat_legacy_ids == int(legacy_id)] = int(new_id)

    unmapped_mask = flat_new_ids < 0
    if bool(unmapped_mask.any().item()):
        if strict:
            invalid_ids = flat_legacy_ids[unmapped_mask].detach().cpu().tolist()
            raise ValueError(
                f"Legacy action ids are not part of the current active action space: {invalid_ids}"
            )
        legacy_vectors = LEGACY_DISCRETE_ACTION_VECTORS.to(
            device=flat_legacy_ids.device,
            dtype=torch.float32,
        ).index_select(0, flat_legacy_ids[unmapped_mask])
        flat_new_ids[unmapped_mask] = _nearest_action_id_from_vectors(legacy_vectors).to(
            device=flat_legacy_ids.device,
            dtype=torch.long,
        )

    return flat_new_ids.reshape(*legacy_id_tensor.shape)


def adapt_legacy_action_head_parameter(parameter: torch.Tensor) -> torch.Tensor:
    if not isinstance(parameter, torch.Tensor):
        raise TypeError("parameter must be a torch.Tensor")

    if parameter.ndim >= 1 and parameter.shape[0] == LEGACY_NUM_DISCRETE_ACTIONS:
        active_ids = _ACTIVE_LEGACY_ACTION_ID_TENSOR.to(device=parameter.device)
        return parameter.index_select(0, active_ids)
    if parameter.ndim >= 1 and parameter.shape[0] == OLD_ACTIVE_NUM_DISCRETE_ACTIONS:
        keep_indices = _OLD_ACTIVE_TO_CURRENT_KEEP_INDICES.to(device=parameter.device)
        return parameter.index_select(0, keep_indices)
    return parameter


def iter_action_names() -> Iterable[str]:
    return tuple(DISCRETE_ACTION_NAMES)
