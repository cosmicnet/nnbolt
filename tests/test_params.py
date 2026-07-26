"""Test conversion between NNBOLT strings and parameter dictionaries."""

import re
from typing import cast

import pytest

import nnbolt
import nnbolt.params
from nnbolt import ParamsError, bolt_from_params, to_params

IMAGE_CLASSIFIER = (
    "C[32,k=3,p=1]BArePm[k=2]C[64,k=3,p=1]BArePqa[1]FL[128]AreD[p=0.5]L[o]"
)
IMAGE_CLASSIFIER_PARAMS = {
    "C1": "32,k=3,p=1",
    "B1": "",
    "A1": "re",
    "P1": "m,k=2",
    "C2": "64,k=3,p=1",
    "B2": "",
    "A2": "re",
    "P2": "qa,1",
    "L3": "128",
    "A3": "re",
    "D3": "p=0.5",
    "L4": "o",
}


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        ({"L1": "o"}, "L[o]"),
        ({"L1": "8", "L2": "o"}, "L[8]L[o]"),
        ({"L1": "8", "L2": "4", "L3": "o"}, "L[8]L[4]L[o]"),
        (
            {
                "L1": "8",
                "B1": "",
                "D1": "p=0.2",
                "A1": "re",
                "L2": "o",
            },
            "L[8]BAreD[p=0.2]L[o]",
        ),
        (
            {"L1": "8", "B1": "a=F", "L2": "4", "A2": "ta", "L3": "o"},
            "L[8]B[a=F]L[4]AtaL[o]",
        ),
        ({"L1": "8", "D1": "p=0.2", "L2": "o"}, "L[8]D[p=0.2]L[o]"),
    ],
)
def test_bolt_from_params_emits_default_order(
    params: dict[str, str | None], expected: str
) -> None:
    assert bolt_from_params(params) == expected


def test_bolt_from_params_supports_previous_linear_order() -> None:
    params: dict[str, str | None] = {
        "L1": "8",
        "B1": "",
        "D1": "p=0.2",
        "A1": "re",
        "L2": "o",
    }

    assert bolt_from_params(params, linear_order="LBDA") == ("L[8]BD[p=0.2]AreL[o]")


def test_bolt_from_params_emits_conv_blocks_and_automatic_flatten() -> None:
    params: dict[str, str | None] = {
        "C1": "32,k=3,p=1",
        "B1": "a=F",
        "A1": "lr[n=0.2]",
        "P1": "m,k=2",
        "D1": "s,p=0.5",
        "L2": "o",
    }

    assert bolt_from_params(params) == (
        "C[32,k=3,p=1]B[a=F]Alr[n=0.2]Pm[k=2]Ds[p=0.5]FL[o]"
    )


@pytest.mark.parametrize(
    ("pool_value", "dropout_value", "expected_modifiers"),
    [
        ("qa,1", "p=0.2", "Pqa[1]D[p=0.2]"),
        ("m", "s", "PmDs"),
    ],
)
def test_bolt_from_params_emits_composite_values(
    pool_value: str, dropout_value: str, expected_modifiers: str
) -> None:
    params: dict[str, str | None] = {
        "C1": "8,k=3",
        "P1": pool_value,
        "D1": dropout_value,
        "L2": "o",
    }

    assert bolt_from_params(params) == f"C[8,k=3]{expected_modifiers}FL[o]"


def test_bolt_from_params_uses_configured_conv_order() -> None:
    params: dict[str, str | None] = {
        "C1": "8,k=3",
        "B1": "",
        "A1": "re",
        "P1": "m,k=2",
        "D1": "p=0.2",
        "L2": "o",
    }

    assert bolt_from_params(params, conv_order="CDPAB") == (
        "C[8,k=3]D[p=0.2]Pm[k=2]AreBFL[o]"
    )


def test_bolt_from_params_uses_module_default_orders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nnbolt.params, "DEFAULT_LINEAR_ORDER", "LDAB")
    monkeypatch.setattr(nnbolt.params, "DEFAULT_CONV_ORDER", "CDPAB")
    params: dict[str, str | None] = {
        "C1": "8,k=3",
        "B1": "",
        "A1": "re",
        "P1": "m,k=2",
        "D1": "p=0.2",
        "L2": "4",
        "B2": "",
        "A2": "ta",
        "D2": "p=0.1",
        "L3": "o",
    }

    assert bolt_from_params(params) == (
        "C[8,k=3]D[p=0.2]Pm[k=2]AreBFL[4]D[p=0.1]AtaBL[o]"
    )


@pytest.mark.parametrize(
    ("keyword", "order", "message"),
    [
        ("linear_order", "ABDL", "linear_order must start with 'L'"),
        (
            "linear_order",
            "LBBD",
            "linear_order must be a permutation of 'ABDL'",
        ),
        ("conv_order", "BAPDC", "conv_order must start with 'C'"),
        ("conv_order", "CBAPP", "conv_order must be a permutation of 'ABCDP'"),
    ],
)
def test_bolt_from_params_rejects_invalid_orders(
    keyword: str, order: str, message: str
) -> None:
    with pytest.raises(ParamsError, match=re.escape(message)):
        if keyword == "linear_order":
            bolt_from_params({"L1": "o"}, linear_order=order)
        else:
            bolt_from_params({"L1": "o"}, conv_order=order)


def test_bolt_from_params_rejects_dual_anchors() -> None:
    message = "Block 1 has both L1 and C1 anchors"

    with pytest.raises(ParamsError, match=message):
        bolt_from_params({"L1": "o", "C1": "8,k=3"})


def test_bolt_from_params_rejects_conv_after_linear() -> None:
    message = "Conv block 2 cannot follow a linear block"
    params: dict[str, str | None] = {
        "L1": "8",
        "C2": "8,k=3",
        "L3": "o",
    }

    with pytest.raises(ParamsError, match=message):
        bolt_from_params(params)


def test_bolt_from_params_rejects_pool_in_linear_block() -> None:
    message = "Pool modifier P1 is valid only in conv blocks"

    with pytest.raises(ParamsError, match=message):
        bolt_from_params({"L1": "8", "P1": "m,k=2", "L2": "o"})


def test_bolt_from_params_requires_output_final_layer() -> None:
    with pytest.raises(ValueError, match="Final layer must go to o"):
        bolt_from_params({"L1": "8"})


@pytest.mark.parametrize(
    ("params", "offending_key"),
    [
        ({"L1": "8", "L3": "o"}, "L3"),
        ({"L1": "o", "D2": "p=0.1"}, "D2"),
        ({"L1": "o", "L0": "8"}, "L0"),
        ({"L1": "o", "B0": ""}, "B0"),
        ({"L1": "o", "D0": "p=0.1"}, "D0"),
        ({"L1": "o", "A0": "re"}, "A0"),
        ({"L1": "o", "C3": "8,k=3"}, "C3"),
        ({"L1": "o", "P2": "m,k=2"}, "P2"),
        ({"L1": "o", "P0": "m,k=2"}, "P0"),
        ({"L1": "o", "L01": "8"}, "L01"),
    ],
)
def test_bolt_from_params_rejects_invalid_notation_keys(
    params: dict[str, str | None], offending_key: str
) -> None:
    message = f"Orphaned or out-of-range notation keys: {offending_key}"
    with pytest.raises(ValueError, match=re.escape(message)):
        bolt_from_params(params)


def test_bolt_from_params_treats_none_values_as_absent() -> None:
    params = {
        "L1": "8",
        "B1": None,
        "D1": None,
        "A1": None,
        "L2": "o",
        "B2": None,
        "D2": None,
        "A2": None,
        "L3": None,
    }

    assert bolt_from_params(params) == "L[8]L[o]"


def test_bolt_from_params_ignores_foreign_keys() -> None:
    assert bolt_from_params({"L1": "o", "lr": "0.01"}) == "L[o]"


def test_bolt_from_params_rejects_blocks_over_explicit_cap() -> None:
    with pytest.raises(ValueError, match="max_blocks limit 1"):
        bolt_from_params({"L1": "8", "L2": "o"}, max_blocks=1)


def test_bolt_from_params_accepts_blocks_within_explicit_cap() -> None:
    assert bolt_from_params({"L1": "8", "L2": "o"}, max_blocks=2) == "L[8]L[o]"


def test_bolt_from_params_uses_default_block_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nnbolt.params, "DEFAULT_MAX_BLOCKS", 1)

    with pytest.raises(ValueError, match="max_blocks limit 1"):
        bolt_from_params({"L1": "8", "L2": "o"})


def test_bolt_from_params_emits_all_blocks_without_default_cap() -> None:
    params: dict[str, str | None] = {
        "L1": "12",
        "L2": "10",
        "L3": "8",
        "L4": "6",
        "L5": "4",
        "L6": "2",
        "L7": "o",
    }

    assert bolt_from_params(params) == "L[12]L[10]L[8]L[6]L[4]L[2]L[o]"


@pytest.mark.parametrize(
    "params",
    [
        {"L1": "o", "D1": "p=0.2"},
        {"L1": "8", "L2": "o", "D2": "p=0.2"},
        {"L1": "8", "L2": "4", "L3": "o", "D3": "p=0.2"},
    ],
)
def test_bolt_from_params_rejects_dropout_on_final_layer(
    params: dict[str, str | None],
) -> None:
    with pytest.raises(ValueError, match="Final layer must not have dropout"):
        bolt_from_params(params)


def test_four_layer_params_reject_dropout_on_final_layer() -> None:
    with pytest.raises(ValueError, match="Final layer must not have dropout"):
        bolt_from_params({"L1": "8", "L2": "6", "L3": "4", "L4": "o", "D4": "p=0.2"})


def test_four_layer_params_allow_dropout_on_penultimate_layer() -> None:
    assert (
        bolt_from_params({"L1": "8", "L2": "6", "L3": "4", "D3": "p=0.2", "L4": "o"})
        == "L[8]L[6]L[4]D[p=0.2]L[o]"
    )


def test_five_layer_params_emit_all_layers() -> None:
    assert (
        bolt_from_params({"L1": "8", "L2": "6", "L3": "4", "L4": "2", "L5": "o"})
        == "L[8]L[6]L[4]L[2]L[o]"
    )


@pytest.mark.parametrize(
    ("nnstring", "expected"),
    [
        ("L[o]", {"L1": "o"}),
        (
            "L[8]B[a=F]Alr[n=0.2]D[p=0.1]L[o]",
            {
                "L1": "8",
                "B1": "a=F",
                "A1": "lr[n=0.2]",
                "D1": "p=0.1",
                "L2": "o",
            },
        ),
        (IMAGE_CLASSIFIER, IMAGE_CLASSIFIER_PARAMS),
    ],
)
def test_to_params_converts_documented_examples(
    nnstring: str, expected: dict[str, str]
) -> None:
    assert to_params(nnstring) == expected


@pytest.mark.parametrize(
    "params",
    [
        {
            "L1": "8",
            "B1": "",
            "A1": "re",
            "D1": "p=0.2",
            "L2": "o",
        },
        IMAGE_CLASSIFIER_PARAMS,
        {
            "C1": "8,k=3",
            "P1": "m",
            "D1": "s",
            "L2": "o",
        },
    ],
)
def test_params_round_trip(params: dict[str, str | None]) -> None:
    assert to_params(bolt_from_params(params)) == params


@pytest.mark.parametrize(
    "params",
    [
        {"L1": "d/3", "L2": "o"},
        {"C1": "c*2,k=3", "P1": "qa,s1/2:n", "L2": "o"},
    ],
)
def test_params_round_trip_preserves_symbolic_values(
    params: dict[str, str | None],
) -> None:
    assert to_params(bolt_from_params(params)) == params


def test_params_round_trip_preserves_complete_spatial_arguments() -> None:
    params: dict[str, str | None] = {
        "C1": "8,k=3:5,s=1:1,p=1:2,d=2:1,g=1,b=F,m=r",
        "P1": "a,k=2:3,s=1:2,p=0:1,c=T,u=F,v=3",
        "L2": "o",
    }

    assert to_params(bolt_from_params(params)) == params


@pytest.mark.parametrize(
    "params",
    [
        {"L1": "8", "D1": "a,p=0.2", "L2": "o"},
        {"L1": "8", "D1": "as,p=0.2", "L2": "o"},
        {"C1": "8,k=3", "P1": "qm,2", "L2": "o"},
    ],
)
def test_params_round_trip_preserves_new_composite_codes(
    params: dict[str, str | None],
) -> None:
    assert to_params(bolt_from_params(params)) == params


def test_image_classifier_string_round_trips_exactly() -> None:
    params = cast(dict[str, str | None], to_params(IMAGE_CLASSIFIER))

    assert bolt_from_params(params) == IMAGE_CLASSIFIER


def test_configured_order_string_round_trips_exactly() -> None:
    nnstring = "L[8]BD[p=0.2]AreL[o]"
    params = cast(dict[str, str | None], to_params(nnstring))

    assert bolt_from_params(params, linear_order="LBDA") == nnstring


def test_noncanonical_string_round_trip_uses_default_order() -> None:
    nnstring = "L[8]D[p=0.2]AreBL[o]"
    params = cast(dict[str, str | None], to_params(nnstring))

    assert bolt_from_params(params) == "L[8]BAreD[p=0.2]L[o]"


@pytest.mark.parametrize(
    ("nnstring", "message"),
    [
        ("AreL[o]", "Component A appears before the first block anchor"),
        ("L[8]AreAtaL[o]", "Duplicate modifier A in block 1"),
        ("FL[o]", "Flatten F is only valid at a conv-to-linear boundary"),
        ("L[8]FL[o]", "Flatten F is only valid at a conv-to-linear boundary"),
        ("L[8]C[4,k=3]L[o]", "Conv block 2 cannot follow a linear block"),
        (
            "C[8,k=3]L[o]",
            "Conv-to-linear boundary before block 2 must contain F",
        ),
        ("L[8]Pm[k=2]L[o]", "Pool modifier P1 is valid only in conv blocks"),
    ],
)
def test_to_params_rejects_nonrepresentable_strings(
    nnstring: str, message: str
) -> None:
    with pytest.raises(ParamsError, match=re.escape(message)):
        to_params(nnstring)


@pytest.mark.parametrize(
    "nnstring",
    [
        "L[8]T[4,k=3]L[o]",
        "L[8]U[2.0]L[o]",
        "L[8]NlaL[o]",
        "L[8]E[4,v=10]L[o]",
        "L[8]Zz[1]L[o]",
        "L[8]S[2]L[o]",
        "L[8]Ku[k=2]L[o]",
        "L[8]IL[o]",
    ],
)
def test_to_params_rejects_unrepresentable_component_letters(nnstring: str) -> None:
    with pytest.raises(ParamsError, match="cannot be represented"):
        to_params(nnstring)


@pytest.mark.parametrize(
    "nnstring",
    [
        "C[4,k=3]F[0]L[o]",
        "C[4,k=3]F[0,-1]L[o]",
        "C[4,k=3]Fu[0,2:2]L[o]",
    ],
)
def test_to_params_rejects_nonbare_flatten_forms(nnstring: str) -> None:
    with pytest.raises(ParamsError, match="Only bare flatten F"):
        to_params(nnstring)


def test_to_params_rejects_sync_batch_norm_enum() -> None:
    with pytest.raises(ParamsError, match="Enum-coded batch normalization"):
        to_params("L[8]BsL[o]")


def test_to_params_wraps_parse_errors() -> None:
    with pytest.raises(ParamsError, match="Cannot convert invalid NNBOLT syntax"):
        to_params("not NNBOLT")


@pytest.mark.parametrize("nnstring", ["", "L[8]", "C[8,k=3]"])
def test_to_params_requires_output_final_layer(nnstring: str) -> None:
    with pytest.raises(ParamsError, match="Final layer must go to o"):
        to_params(nnstring)
