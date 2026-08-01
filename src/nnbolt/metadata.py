"""Define torch-free NNBOLT syntax metadata.

bolt_meta
    Store component names, arguments, shape rules, and backend attribute names.

Notes
-----
Activation codes are permanent notation; renaming or removing any code is a
breaking language change. Codes generally use the first letter for the modifier
(``h`` hard, ``l`` log or leaky, ``s`` soft, ``t`` tanh, and ``r`` ReLU-family)
and the second for the base function (``r`` relu, ``s`` shrink, ``g`` sigmoid,
``w`` swish, ``t`` tanh, ``m`` softmax, ``p`` plus, and ``n`` sign). This gives
the pairs ``sw``/``hw`` (SiLU-as-Swish/Hardswish), ``hg``/``lg``
(Hardsigmoid/LogSigmoid, because ``hs`` already denotes Hardshrink), and
``sm``/``lm`` (Softmax/LogSoftmax). The irregular code ``rs`` uses ``s`` for
"six", while ``l`` means leaky in ``lr`` and log in ``lg``/``lm``.

Shape-changing activations declare dedicated rules alongside their constructor
metadata.
"""

from typing import Any, TypeAlias

_ComponentMetadata: TypeAlias = dict[str, Any]
_BoltMetadata: TypeAlias = dict[str, _ComponentMetadata]

bolt_meta: _BoltMetadata = {
    "L": {
        "name": "Linear",
        "shape_rule": "linear",
        "arg": {
            "req": True,
            "fixed": [
                {"value": r"[1-9]\d*$", "value_class": "size"},
            ],
            "named": {
                "b": {
                    "key": "bias",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
            },
        },
        "torch": "Linear",
    },
    "B": {
        "name": "BatchNorm1d",
        "shape_rule": "size_from_shape",
        "enum_required": False,
        "enum": {
            "s": {
                "name": "SyncBatchNorm",
                "torch": "SyncBatchNorm",
            },
        },
        "arg": {
            "req": False,
            "fixed": [],
            "named": {
                "e": {
                    "key": "eps",
                    "value": r"(1|0\.\d{1,10})$",
                    "value_class": "option",
                },
                "m": {
                    "key": "momentum",
                    "value": r"(1|0\.\d{1,10})$",
                    "value_class": "option",
                },
                "a": {
                    "key": "affine",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
                "t": {
                    "key": "track_running_stats",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
            },
        },
        "torch": {
            1: "BatchNorm1d",
            2: "BatchNorm1d",
            3: "BatchNorm2d",
            4: "BatchNorm3d",
        },
    },
    "A": {
        "name": "Activation",
        "shape_rule": "preserve",
        "enum": {
            "re": {
                "name": "ReLU",
                "torch": "ReLU",
            },
            "lr": {
                "name": "LeakyReLU",
                "arg": {
                    "req": False,
                    "named": {
                        "n": {
                            "key": "negative_slope",
                            "value": r"\d+(\.\d*)?$",
                            "value_class": "option",
                        },
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "LeakyReLU",
            },
            "ge": {
                "name": "GELU",
                "arg": {
                    "req": False,
                    "named": {
                        "a": {
                            "key": "approximate",
                            "value": r"(t|n)$",
                            "value_class": "option",
                            "map": {"t": "tanh", "n": "none"},
                        },
                    },
                },
                "torch": "GELU",
            },
            "el": {
                "name": "ELU",
                "arg": {
                    "req": False,
                    "named": {
                        "a": {
                            "key": "alpha",
                            "value": r"\d+(\.\d*)?$",
                            "value_class": "option",
                        },
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "ELU",
            },
            "se": {
                "name": "SELU",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "SELU",
            },
            "pr": {
                "name": "PReLU",
                "arg": {
                    "req": False,
                    "named": {
                        "n": {
                            "key": "num_parameters",
                            "value": r"\d+$",
                            "value_class": "option",
                        },
                        "i": {
                            "key": "init",
                            "value": r"\d+(\.\d*)?$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "PReLU",
            },
            "si": {
                "name": "Sigmoid",
                "torch": "Sigmoid",
            },
            "ta": {
                "name": "Tanh",
                "torch": "Tanh",
            },
            "ss": {
                "name": "SoftShrink",
                "arg": {
                    "req": False,
                    "named": {
                        "l": {
                            "key": "lambd",
                            "value": r"(1|0\.\d{1,2})$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Softshrink",
            },
            "hs": {
                "name": "HardShrink",
                "arg": {
                    "req": False,
                    "named": {
                        "l": {
                            "key": "lambd",
                            "value": r"(1|0\.\d{1,2})$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Hardshrink",
            },
            "ts": {
                "name": "TanhShrink",
                "torch": "Tanhshrink",
            },
            "sw": {
                "name": "SiLU",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "SiLU",
            },
            "mi": {
                "name": "Mish",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Mish",
            },
            "sp": {
                "name": "Softplus",
                "arg": {
                    "req": False,
                    "named": {
                        "b": {
                            "key": "beta",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "t": {
                            "key": "threshold",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Softplus",
            },
            "sn": {
                "name": "Softsign",
                "torch": "Softsign",
            },
            "ht": {
                "name": "Hardtanh",
                "arg": {
                    "req": False,
                    "named": {
                        "n": {
                            "key": "min_val",
                            "value": r"-?\d+(\.\d*)?$",
                            "value_class": "option",
                        },
                        "x": {
                            "key": "max_val",
                            "value": r"-?\d+(\.\d*)?$",
                            "value_class": "option",
                        },
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Hardtanh",
            },
            "hw": {
                "name": "Hardswish",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Hardswish",
            },
            "hg": {
                "name": "Hardsigmoid",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Hardsigmoid",
            },
            "lg": {
                "name": "LogSigmoid",
                "torch": "LogSigmoid",
            },
            "ce": {
                "name": "CELU",
                "arg": {
                    "req": False,
                    "named": {
                        "a": {
                            "key": "alpha",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "CELU",
            },
            "rr": {
                "name": "RReLU",
                "arg": {
                    "req": False,
                    "named": {
                        "l": {
                            "key": "lower",
                            "value": r"(1|0\.\d{1,2})$",
                            "value_class": "option",
                        },
                        "u": {
                            "key": "upper",
                            "value": r"(1|0\.\d{1,2})$",
                            "value_class": "option",
                        },
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "RReLU",
            },
            "rs": {
                "name": "ReLU6",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "ReLU6",
            },
            "sm": {
                "name": "Softmax",
                "shape_rule": "dim_preserve",
                "arg": {
                    "req": False,
                    "named": {
                        "d": {
                            "key": "dim",
                            "value": r"-?\d+$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Softmax",
            },
            "lm": {
                "name": "LogSoftmax",
                "shape_rule": "dim_preserve",
                "arg": {
                    "req": False,
                    "named": {
                        "d": {
                            "key": "dim",
                            "value": r"-?\d+$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "LogSoftmax",
            },
            "gl": {
                "name": "GLU",
                "shape_rule": "glu",
                "arg": {
                    "req": False,
                    "named": {
                        "d": {
                            "key": "dim",
                            "value": r"-?\d+$",
                            "value_class": "option",
                            "default": -1,
                        },
                    },
                },
                "torch": "GLU",
            },
            "th": {
                "name": "Threshold",
                "arg": {
                    "req": False,
                    "named": {
                        "t": {
                            "key": "threshold",
                            "value": r"-?\d+(\.\d*)?$",
                            "value_class": "option",
                            "required": True,
                        },
                        "v": {
                            "key": "value",
                            "value": r"-?\d+(\.\d*)?$",
                            "value_class": "option",
                            "required": True,
                        },
                        "i": {
                            "key": "inplace",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Threshold",
            },
            "smi": {
                "name": "Softmin",
                "shape_rule": "dim_preserve",
                "arg": {
                    "req": False,
                    "named": {
                        "d": {
                            "key": "dim",
                            "value": r"-?\d+$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "Softmin",
            },
            "sx": {
                "name": "Softmax2d",
                "torch": {3: "Softmax2d"},
            },
        },
    },
    "D": {
        "name": "Dropout",
        "shape_rule": "preserve",
        "enum_required": False,
        "enum": {
            "s": {
                "name": "SpatialDropout",
                "shape_rule": "spatial_preserve",
                "torch": {
                    2: "Dropout1d",
                    3: "Dropout2d",
                    4: "Dropout3d",
                },
            },
            "a": {
                "name": "AlphaDropout",
                "torch": "AlphaDropout",
            },
            "as": {
                "name": "FeatureAlphaDropout",
                "shape_rule": "spatial_preserve",
                "torch": "FeatureAlphaDropout",
            },
        },
        "arg": {
            "req": False,
            "named": {
                "p": {
                    "key": "p",
                    "value": r"(1|0\.\d{1,2})$",
                    "value_class": "option",
                },
                "i": {
                    "key": "inplace",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
            },
        },
        "torch": "Dropout",
    },
    "C": {
        "name": "Convolution",
        "shape_rule": "convolution",
        "arg": {
            "req": True,
            "fixed": [
                {"value": r"[1-9]\d*$", "value_class": "size"},
            ],
            "named": {
                "k": {
                    "key": "kernel_size",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "required": True,
                },
                "s": {
                    "key": "stride",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "default": 1,
                },
                "p": {
                    "key": "padding",
                    "value": r"\d+$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "map": {"s": "same", "v": "valid"},
                    "map_per_dimension": False,
                    "default": 0,
                },
                "d": {
                    "key": "dilation",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "default": 1,
                },
                "g": {
                    "key": "groups",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "default": 1,
                },
                "b": {
                    "key": "bias",
                    "value": r"(T|F)",
                    "value_class": "option",
                    "default": True,
                },
                "m": {
                    "key": "padding_mode",
                    "value": r"(z|r|e|c)$",
                    "value_class": "option",
                    "map": {
                        "z": "zeros",
                        "r": "reflect",
                        "e": "replicate",
                        "c": "circular",
                    },
                    "default": "zeros",
                },
            },
        },
        "torch": {
            2: "Conv1d",
            3: "Conv2d",
            4: "Conv3d",
        },
    },
    "P": {
        "name": "Pooling",
        "shape_rule": "pool",
        "enum": {
            "m": {
                "name": "MaxPool",
                "padding_half_kernel": True,
                "arg": {
                    "req": False,
                    "named": {
                        "k": {
                            "key": "kernel_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "required": True,
                        },
                        "s": {
                            "key": "stride",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default_from": "kernel_size",
                        },
                        "p": {
                            "key": "padding",
                            "value": r"\d+$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 0,
                        },
                        "d": {
                            "key": "dilation",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 1,
                        },
                        "c": {
                            "key": "ceil_mode",
                            "value": r"(T|F)",
                            "value_class": "option",
                            "default": False,
                        },
                    },
                },
                "torch": {
                    2: "MaxPool1d",
                    3: "MaxPool2d",
                    4: "MaxPool3d",
                },
            },
            "a": {
                "name": "AvgPool",
                "padding_half_kernel": True,
                "input_covers_kernel_ranks": (4,),
                "arg": {
                    "req": False,
                    "named": {
                        "k": {
                            "key": "kernel_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "required": True,
                        },
                        "s": {
                            "key": "stride",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default_from": "kernel_size",
                        },
                        "p": {
                            "key": "padding",
                            "value": r"\d+$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 0,
                        },
                        "c": {
                            "key": "ceil_mode",
                            "value": r"(T|F)",
                            "value_class": "option",
                            "default": False,
                        },
                        "u": {
                            "key": "count_include_pad",
                            "value": r"(T|F)",
                            "value_class": "option",
                            "default": True,
                        },
                        "v": {
                            "key": "divisor_override",
                            "value": r"[1-9]\d*$",
                            "value_class": "option",
                            "supported_ranks": (3, 4),
                        },
                    },
                },
                "torch": {
                    2: "AvgPool1d",
                    3: "AvgPool2d",
                    4: "AvgPool3d",
                },
            },
            "qa": {
                "name": "AdaptiveAvgPool",
                "shape_rule": "adaptive_pool",
                "arg": {
                    "req": True,
                    "fixed": [
                        {
                            "value": r"[1-9]\d*$",
                            "value_class": "size",
                            "per_dimension": True,
                            "map": {"n": None},
                        },
                    ],
                },
                "torch": {
                    2: "AdaptiveAvgPool1d",
                    3: "AdaptiveAvgPool2d",
                    4: "AdaptiveAvgPool3d",
                },
            },
            "qm": {
                "name": "AdaptiveMaxPool",
                "shape_rule": "adaptive_pool",
                "arg": {
                    "req": True,
                    "fixed": [
                        {
                            "value": r"[1-9]\d*$",
                            "value_class": "size",
                            "per_dimension": True,
                            "map": {"n": None},
                        },
                    ],
                },
                "torch": {
                    2: "AdaptiveMaxPool1d",
                    3: "AdaptiveMaxPool2d",
                    4: "AdaptiveMaxPool3d",
                },
            },
            "p": {
                "name": "LPPool",
                "shape_rule": "pool",
                "input_covers_kernel_ranks": (4,),
                "arg": {
                    "req": True,
                    "fixed": [
                        {
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                    ],
                    "named": {
                        "k": {
                            "key": "kernel_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "required": True,
                        },
                        "s": {
                            "key": "stride",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default_from": "kernel_size",
                        },
                        "c": {
                            "key": "ceil_mode",
                            "value": r"(T|F)",
                            "value_class": "option",
                            "default": False,
                        },
                    },
                },
                "torch": {
                    2: "LPPool1d",
                    3: "LPPool2d",
                    4: "LPPool3d",
                },
            },
            "f": {
                "name": "FractionalMaxPool",
                "shape_rule": "fractional_pool",
                "arg": {
                    "req": False,
                    "named": {
                        "k": {
                            "key": "kernel_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "required": True,
                        },
                        "t": {
                            "key": "output_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "size",
                            "per_dimension": True,
                        },
                        "r": {
                            "key": "output_ratio",
                            "value": r"0\.\d*[1-9]\d*$",
                            "value_class": "option",
                            "per_dimension": True,
                        },
                    },
                },
                "torch": {
                    3: "FractionalMaxPool2d",
                    4: "FractionalMaxPool3d",
                },
            },
        },
    },
    "F": {
        "name": "Flatten",
        "shape_rule": "flatten",
        "enum_required": False,
        "enum": {
            "u": {
                "name": "Unflatten",
                "shape_rule": "unflatten",
                "arg": {
                    "req": True,
                    "fixed": [
                        {"value": r"-?\d+$", "value_class": "option"},
                        {
                            "value": r"[1-9]\d*$",
                            "value_class": "size",
                            "per_dimension": True,
                            "max_values": None,
                        },
                    ],
                },
                "torch": "Unflatten",
            },
        },
        "arg": {
            "req": False,
            "reject_empty": True,
            "fixed": [
                {
                    "value": r"-?\d+$",
                    "value_class": "option",
                    "optional": True,
                },
                {
                    "value": r"-?\d+$",
                    "value_class": "option",
                    "optional": True,
                },
            ],
        },
        "torch": "Flatten",
    },
    "T": {
        "name": "ConvTranspose",
        "shape_rule": "transposed_convolution",
        "arg": {
            "req": True,
            "fixed": [{"value": r"[1-9]\d*$", "value_class": "size"}],
            "named": {
                "k": {
                    "key": "kernel_size",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "required": True,
                },
                "s": {
                    "key": "stride",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "default": 1,
                },
                "p": {
                    "key": "padding",
                    "value": r"\d+$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "default": 0,
                },
                "u": {
                    "key": "output_padding",
                    "value": r"\d+$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "default": 0,
                },
                "g": {
                    "key": "groups",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "default": 1,
                },
                "b": {
                    "key": "bias",
                    "value": r"(T|F)",
                    "value_class": "option",
                    "default": True,
                },
                "d": {
                    "key": "dilation",
                    "value": r"[1-9]\d*$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "default": 1,
                },
            },
        },
        "torch": {2: "ConvTranspose1d", 3: "ConvTranspose2d", 4: "ConvTranspose3d"},
    },
    "U": {
        "name": "Upsample",
        "shape_rule": "upsample",
        "enum_required": False,
        "enum": {
            "p": {
                "name": "PixelShuffle",
                "shape_rule": "pixel_shuffle",
                "arg": {
                    "req": True,
                    "fixed": [{"value": r"[1-9]\d*$", "value_class": "option"}],
                },
                "torch": {3: "PixelShuffle"},
            },
            "u": {
                "name": "PixelUnshuffle",
                "shape_rule": "pixel_unshuffle",
                "arg": {
                    "req": True,
                    "fixed": [{"value": r"[1-9]\d*$", "value_class": "option"}],
                },
                "torch": {3: "PixelUnshuffle"},
            },
        },
        "arg": {
            "req": False,
            "fixed": [
                {
                    "value": r"\d+(\.\d*)?$",
                    "value_class": "option",
                    "per_dimension": True,
                    "optional": True,
                },
            ],
            "named": {
                "z": {
                    "key": "size",
                    "value": r"[1-9]\d*$",
                    "value_class": "size",
                    "per_dimension": True,
                },
                "m": {
                    "key": "mode",
                    "value": r"(n|l|b|c|t)$",
                    "value_class": "option",
                    "map": {
                        "n": "nearest",
                        "l": "linear",
                        "b": "bilinear",
                        "c": "bicubic",
                        "t": "trilinear",
                    },
                    "default": "nearest",
                },
                "a": {
                    "key": "align_corners",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
            },
        },
        "torch": "Upsample",
    },
    "N": {
        "name": "Normalization",
        "shape_rule": "preserve",
        "enum": {
            "la": {
                "name": "LayerNorm",
                "shape_rule": "trailing_norm",
                "arg": {
                    "req": False,
                    "fixed": [
                        {
                            "value": r"-?\d+$",
                            "value_class": "option",
                            "optional": True,
                        },
                    ],
                    "named": {
                        "e": {
                            "key": "eps",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "a": {
                            "key": "elementwise_affine",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                        "b": {
                            "key": "bias",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "LayerNorm",
            },
            "gr": {
                "name": "GroupNorm",
                "shape_rule": "group_norm",
                "arg": {
                    "req": True,
                    "fixed": [{"value": r"[1-9]\d*$", "value_class": "option"}],
                    "named": {
                        "e": {
                            "key": "eps",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "a": {
                            "key": "affine",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                        "b": {
                            "key": "bias",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "GroupNorm",
            },
            "in": {
                "name": "InstanceNorm",
                "shape_rule": "size_from_shape",
                "requires_multiple_spatial": True,
                "arg": {
                    "req": False,
                    "named": {
                        "e": {
                            "key": "eps",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "m": {
                            "key": "momentum",
                            "value": r"(1|0\.\d{1,10})$",
                            "value_class": "option",
                        },
                        "a": {
                            "key": "affine",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                        "t": {
                            "key": "track_running_stats",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                        "b": {
                            "key": "bias",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": {
                    2: "InstanceNorm1d",
                    3: "InstanceNorm2d",
                    4: "InstanceNorm3d",
                },
            },
            "lo": {
                "name": "LocalResponseNorm",
                "shape_rule": "spatial_preserve",
                "arg": {
                    "req": True,
                    "fixed": [{"value": r"[1-9]\d*$", "value_class": "option"}],
                    "named": {
                        "a": {
                            "key": "alpha",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "b": {
                            "key": "beta",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "k": {
                            "key": "k",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "LocalResponseNorm",
            },
            "rm": {
                "name": "RMSNorm",
                "shape_rule": "trailing_norm",
                "min_torch": "2.4",
                "arg": {
                    "req": False,
                    "fixed": [
                        {
                            "value": r"-?\d+$",
                            "value_class": "option",
                            "optional": True,
                        },
                    ],
                    "named": {
                        "e": {
                            "key": "eps",
                            "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                            "value_class": "option",
                        },
                        "a": {
                            "key": "elementwise_affine",
                            "value": r"(T|F)",
                            "value_class": "option",
                        },
                    },
                },
                "torch": "RMSNorm",
            },
        },
    },
    "E": {
        "name": "Embedding",
        "shape_rule": "embedding",
        "first_only": True,
        "arg": {
            "req": True,
            "fixed": [{"value": r"[1-9]\d*$", "value_class": "size"}],
            "named": {
                "v": {
                    "key": "num_embeddings",
                    "value": r"[1-9]\d*$",
                    "value_class": "option",
                    "required": True,
                },
                "i": {
                    "key": "padding_idx",
                    "value": r"-?\d+$",
                    "value_class": "option",
                },
                "x": {
                    "key": "max_norm",
                    "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                    "value_class": "option",
                },
                "n": {
                    "key": "norm_type",
                    "value": r"([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$",
                    "value_class": "option",
                },
                "q": {
                    "key": "scale_grad_by_freq",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
                "s": {
                    "key": "sparse",
                    "value": r"(T|F)",
                    "value_class": "option",
                },
            },
        },
        "torch": "Embedding",
    },
    "Z": {
        "name": "Padding",
        "shape_rule": "padding",
        "enum": {
            "z": {
                "name": "ZeroPad",
                "torch": {2: "ZeroPad1d", 3: "ZeroPad2d", 4: "ZeroPad3d"},
            },
            "r": {
                "name": "ReflectionPad",
                "reflection": True,
                "torch": {
                    2: "ReflectionPad1d",
                    3: "ReflectionPad2d",
                    4: "ReflectionPad3d",
                },
            },
            "e": {
                "name": "ReplicationPad",
                "torch": {
                    2: "ReplicationPad1d",
                    3: "ReplicationPad2d",
                    4: "ReplicationPad3d",
                },
            },
            "c": {
                "name": "CircularPad",
                "circular": True,
                "torch": {2: "CircularPad1d", 3: "CircularPad2d", 4: "CircularPad3d"},
            },
            "f": {
                "name": "ConstantPad",
                "arg": {
                    "req": True,
                    "fixed": [
                        {
                            "value": r"\d+$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "max_values": 6,
                        }
                    ],
                    "named": {
                        "v": {
                            "key": "value",
                            "value": r"-?\d+(\.\d*)?$",
                            "value_class": "option",
                            "required": True,
                        }
                    },
                },
                "torch": {2: "ConstantPad1d", 3: "ConstantPad2d", 4: "ConstantPad3d"},
            },
        },
        "arg": {
            "req": True,
            "fixed": [
                {
                    "value": r"\d+$",
                    "value_class": "geometry",
                    "per_dimension": True,
                    "max_values": 6,
                }
            ],
        },
    },
    "S": {
        "name": "ChannelShuffle",
        "shape_rule": "channel_shuffle",
        "arg": {
            "req": True,
            "fixed": [{"value": r"[1-9]\d*$", "value_class": "option"}],
        },
        "torch": "ChannelShuffle",
    },
    "K": {
        "name": "BlockTransform",
        "shape_rule": "preserve",
        "enum": {
            "u": {
                "name": "Unfold",
                "shape_rule": "unfold",
                "arg": {
                    "req": False,
                    "named": {
                        "k": {
                            "key": "kernel_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "required": True,
                        },
                        "d": {
                            "key": "dilation",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 1,
                        },
                        "p": {
                            "key": "padding",
                            "value": r"\d+$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 0,
                        },
                        "s": {
                            "key": "stride",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 1,
                        },
                    },
                },
                "torch": {3: "Unfold"},
            },
            "f": {
                "name": "Fold",
                "shape_rule": "fold",
                "arg": {
                    "req": False,
                    "named": {
                        "z": {
                            "key": "output_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "size",
                            "per_dimension": True,
                            "required": True,
                        },
                        "k": {
                            "key": "kernel_size",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "required": True,
                        },
                        "d": {
                            "key": "dilation",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 1,
                        },
                        "p": {
                            "key": "padding",
                            "value": r"\d+$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 0,
                        },
                        "s": {
                            "key": "stride",
                            "value": r"[1-9]\d*$",
                            "value_class": "geometry",
                            "per_dimension": True,
                            "default": 1,
                        },
                    },
                },
                "torch": {2: "Fold"},
            },
        },
    },
    "I": {"name": "Identity", "shape_rule": "preserve", "torch": "Identity"},
}
