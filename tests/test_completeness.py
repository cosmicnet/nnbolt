"""Inventory every public torch.nn class in the pinned backend."""

import inspect
from collections.abc import Iterator
from typing import Any

import pytest
import torch
import torch.nn as nn

from nnbolt import bolt_meta

EXCLUDED_CLASSES = {
    "RNN": "recurrent modules return output and hidden state",
    "RNNBase": "recurrent bases return paired state",
    "RNNCell": "recurrent cells require and return hidden state",
    "RNNCellBase": "recurrent cell bases require hidden state",
    "LSTM": "recurrent modules return output and hidden state",
    "LSTMCell": "recurrent cells require and return hidden state",
    "GRU": "recurrent modules return output and hidden state",
    "GRUCell": "recurrent cells require and return hidden state",
    "MultiheadAttention": "attention uses multiple tensor inputs and outputs",
    "Transformer": "transformers use multiple tensor inputs",
    "TransformerDecoder": "transformer decoders require memory input",
    "TransformerDecoderLayer": "transformer decoder layers require memory input",
    "TransformerEncoder": "transformer containers are not single layers",
    "TransformerEncoderLayer": "encoder layers have optional mask tensor inputs",
    "MaxUnpool1d": "unpooling requires companion pooling indices",
    "MaxUnpool2d": "unpooling requires companion pooling indices",
    "MaxUnpool3d": "unpooling requires companion pooling indices",
    "Bilinear": "bilinear layers require two input tensors",
    "CosineSimilarity": "cosine similarity requires two input tensors",
    "PairwiseDistance": "pairwise distance requires two input tensors",
    "EmbeddingBag": "embedding bags require an offsets tensor",
    "UpsamplingNearest2d": "deprecated alias of Upsample",
    "UpsamplingBilinear2d": "deprecated alias of Upsample",
    "CrossMapLRN2d": "legacy duplicate of LocalResponseNorm",
}

OUT_OF_DOMAIN_CLASSES = {
    "Buffer": "registered tensor descriptor rather than a layer",
    "Container": "container base rather than a tensor transform",
    "DataParallel": "parallel execution wrapper",
    "LinearCrossEntropyOptions": "constructor options rather than a layer",
    "Module": "abstract module base",
    "ModuleDict": "module container",
    "ModuleList": "module container",
    "Parameter": "parameter tensor rather than a layer",
    "ParameterDict": "parameter container",
    "ParameterList": "parameter container",
    "Sequential": "module container",
    "UninitializedBuffer": "unmaterialized tensor rather than a layer",
    "UninitializedParameter": "unmaterialized parameter rather than a layer",
}


def _metadata_torch_names(metadata: dict[str, Any]) -> Iterator[str]:
    """Yield backend class names declared by component metadata.

    Parameters
    ----------
    metadata : dict
        Component or enum metadata to traverse.

    Yields
    ------
    str
        Declared rank-independent or rank-selected torch class name.
    """
    torch_names = metadata.get("torch")
    if isinstance(torch_names, str):
        yield torch_names
    elif isinstance(torch_names, dict):
        yield from torch_names.values()
    for enum_metadata in metadata.get("enum", {}).values():
        yield from _metadata_torch_names(enum_metadata)


def _excluded_reason(name: str) -> str | None:
    """Return the structural exclusion reason for a public torch class.

    Parameters
    ----------
    name : str
        Public class name from ``torch.nn``.

    Returns
    -------
    str or None
        Structural reason, or ``None`` when the class is not excluded.
    """
    if name in EXCLUDED_CLASSES:
        return EXCLUDED_CLASSES[name]
    if name.startswith("Lazy"):
        return "lazy inference is redundant with the shape engine"
    return None


def _out_of_domain_reason(name: str) -> str | None:
    """Return why a public torch class is outside the layer domain.

    Parameters
    ----------
    name : str
        Public class name from ``torch.nn``.

    Returns
    -------
    str or None
        Classification reason, or ``None`` when the class is in-domain.
    """
    if name in OUT_OF_DOMAIN_CLASSES:
        return OUT_OF_DOMAIN_CLASSES[name]
    if name.endswith("Loss") or name == "NLLLoss2d":
        return "loss modules require target tensors"
    return None


def test_public_torch_nn_classes_have_exactly_one_classification() -> None:
    if not torch.__version__.startswith("2.13."):
        pytest.skip(
            f"completeness inventory is pinned to torch 2.13; found {torch.__version__}"
        )

    buildable = {
        name
        for metadata in bolt_meta.values()
        for name in _metadata_torch_names(metadata)
    }
    public_classes = {
        name
        for name, value in vars(nn).items()
        if not name.startswith("_") and inspect.isclass(value)
    }
    classifications = {
        name: (
            name in buildable,
            _excluded_reason(name) is not None,
            _out_of_domain_reason(name) is not None,
        )
        for name in public_classes
    }

    assert {
        name: membership
        for name, membership in classifications.items()
        if sum(membership) != 1
    } == {}
