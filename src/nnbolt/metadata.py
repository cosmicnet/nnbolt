"""Define torch-free NNBOLT syntax metadata.

bolt_meta
    Store component names, arguments, shape rules, and backend attribute names.

Notes
-----
The twenty-four activation codes are permanent notation; renaming any code is a
breaking language change. Codes generally use the first letter for the modifier
(``h`` hard, ``l`` log or leaky, ``s`` soft, ``t`` tanh, and ``r`` ReLU-family)
and the second for the base function (``r`` relu, ``s`` shrink, ``g`` sigmoid,
``w`` swish, ``t`` tanh, ``m`` softmax, ``p`` plus, and ``n`` sign). This gives
the pairs ``sw``/``hw`` (SiLU-as-Swish/Hardswish), ``hg``/``lg``
(Hardsigmoid/LogSigmoid, because ``hs`` already denotes Hardshrink), and
``sm``/``lm`` (Softmax/LogSoftmax). The irregular code ``rs`` uses ``s`` for
"six", while ``l`` means leaky in ``lr`` and log in ``lg``/``lm``.

GLU is deliberately excluded because it changes the running width and requires a
dedicated shape rule. Threshold is excluded because it has two required arguments
and is rarely used.
"""

bolt_meta: dict[str, dict] = {
    "L": {
        "name": "Linear",
        "shape_rule": "linear",
        "arg": {
            "req": True,
            "fixed": [
                {"value": r"\d+$", "value_class": "size"},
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
            "q": {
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
        },
    },
    "F": {
        "name": "Flatten",
        "shape_rule": "flatten",
        "torch": "Flatten",
    },
}
