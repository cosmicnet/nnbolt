"""Shared helpers for the NNBOLT test suite."""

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
