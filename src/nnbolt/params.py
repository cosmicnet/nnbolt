"""Generate NNBOLT strings from flat parameter dictionaries.

DEFAULT_MAX_BLOCKS
    Store the default maximum number of contiguous blocks to emit.
bolt_from_params
    Generate an architecture string from flat parameters.
"""

import re

from .errors import ParamsError

DEFAULT_MAX_BLOCKS: int | None = None


def bolt_from_params(
    params: dict[str, str | None], *, max_blocks: int | None = None
) -> str:
    """Generate a NNBOLT string from a flat parameter dictionary.

    Parameters
    ----------
    params : dict[str, str or None]
        Layer and modifier values keyed by component letter and block index.
        Unrelated keys are ignored, and ``None`` values are treated as absent.
    max_blocks : int or None, optional
        Maximum number of contiguous blocks to emit. ``None`` uses
        ``DEFAULT_MAX_BLOCKS``.

    Returns
    -------
    str
        Neural network structure in NNBOLT syntax.

    Raises
    ------
    ValueError
        If notation keys are orphaned or out of range, the block limit is
        exceeded, or the final layer is invalid.
    """
    block_indices = []
    block_index = 1
    while params.get(f"L{block_index}") is not None:
        block_indices.append(block_index)
        block_index += 1

    invalid_keys = []
    for key, value in params.items():
        if value is None or not isinstance(key, str):
            continue
        match = re.fullmatch(r"[LBDA](\d+)", key)
        if match is None:
            continue
        key_index = int(match.group(1))
        has_layer = params.get(f"L{key_index}") is not None
        if (
            key_index == 0
            or key_index > len(block_indices)
            or (key[0] != "L" and not has_layer)
        ):
            invalid_keys.append(key)

    if invalid_keys:
        invalid_key_list = ", ".join(sorted(invalid_keys))
        raise ParamsError(f"Orphaned or out-of-range notation keys: {invalid_key_list}")

    block_limit = DEFAULT_MAX_BLOCKS if max_blocks is None else max_blocks
    if block_limit is not None and len(block_indices) > block_limit:
        raise ParamsError(f"Number of blocks exceeds max_blocks limit {block_limit}")

    final_index = len(block_indices)
    final_layer = params.get(f"L{final_index}")
    if final_layer is None or final_layer.split(",")[0] != "o":
        raise ParamsError("Final layer must go to o")
    final_dropout = params.get(f"D{final_index}")
    if final_dropout is not None:
        raise ParamsError(
            f"Final layer must not have dropout. D{final_index} is {final_dropout}"
        )

    bolt_parts = []
    for index in block_indices:
        layer = params[f"L{index}"]
        bolt_parts.append(f"L[{layer}]")

        batch_norm = params.get(f"B{index}")
        if batch_norm is not None:
            if batch_norm.strip() == "":
                bolt_parts.append("B")
            else:
                bolt_parts.append(f"B[{batch_norm}]")

        dropout = params.get(f"D{index}")
        if dropout is not None:
            bolt_parts.append(f"D[{dropout}]")

        activation = params.get(f"A{index}")
        if activation is not None:
            bolt_parts.append(f"A{activation}")

    return "".join(bolt_parts)
