"""Check backend capabilities for the NNBOLT test suite.

require_rms_norm
    Skip architectures that need an unavailable RMSNorm layer.
require_norm_bias
    Skip explicit group or instance normalization bias on unsupported backends.
"""

import inspect
import re

import pytest
import torch.nn as nn


def require_rms_norm(nnstring: str) -> None:
    """Skip the current test when it needs RMSNorm but the backend lacks it.

    Parameters
    ----------
    nnstring : str
        Architecture string that may contain the ``Nrm`` enum.
    """
    if "Nrm" in nnstring and not hasattr(nn, "RMSNorm"):
        pytest.skip("RMSNorm requires a newer torch than installed")


def require_norm_bias(nnstring: str) -> None:
    """Skip explicit group or instance normalization bias when unsupported.

    Parameters
    ----------
    nnstring : str
        Architecture string to check for a ``b`` argument on ``Ngr`` or ``Nin``.

    Raises
    ------
    pytest.skip.Exception
        If either component specifies ``b`` and ``GroupNorm`` lacks ``bias``.
    """
    if (
        re.search(r"N(?:gr|in)\[(?:[^,\]]+,)*b=", nnstring)
        and "bias" not in inspect.signature(nn.GroupNorm).parameters
    ):
        pytest.skip("This torch lacks bias support in GroupNorm and InstanceNorm")
