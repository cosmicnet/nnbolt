"""Define torch-free NNBOLT syntax metadata.

bolt_meta
    Store component names, arguments, and backend attribute names.
"""

bolt_meta = {
    "L": {
        "name": "Linear",
        "arg": {
            "req": True,
            "previous": {
                "type": "fixed",
                "index": 0,
                "key": "L",
                "method": "prepend",
            },
            "fixed": [
                #                r'(d|\d+)(\*\d{1}(\.{0,1}\d{1,2})?)?$',
                r"(d|o|\d+)(\*\d{1}(\.{0,1}\d{1,2})?)?$",
            ],
            "named": {
                "b": {
                    "key": "bias",
                    "value": r"(T|F)",
                },
            },
        },
        "torch": "Linear",
    },
    "B": {
        "name": "BatchNorm1d",
        "arg": {
            "req": False,  # Only named parameters are optional
            "previous": {
                "type": "fixed",
                "index": 0,  # Get output dimension from previous Linear (tracker stores just output)
                "key": "L",
                "method": "prepend",  # Always prepend size from previous layer
            },
            "fixed": [],  # Needs empty fixed to allow previous to work
            "named": {
                "e": {
                    "key": "eps",
                    "value": r"(1|0\.\d{1,10})$",
                },
                "m": {
                    "key": "momentum",
                    "value": r"(1|0\.\d{1,10})$",
                },
                "a": {
                    "key": "affine",
                    "value": r"(T|F)",
                },
                "t": {
                    "key": "track_running_stats",
                    "value": r"(T|F)",
                },
            },
        },
        "torch": "BatchNorm1d",
    },
    "A": {
        "name": "Activation",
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
                            "value": r"(0(\.\d*)?|1(\.0*)?)$",
                        },
                        "i": {"key": "inplace", "value": r"(T|F)"},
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
                        "a": {"key": "alpha", "value": r"\d+(\.\d*)?$"},
                        "i": {"key": "inplace", "value": r"(T|F)"},
                    },
                },
                "torch": "ELU",
            },
            "se": {
                "name": "SELU",
                "arg": {
                    "req": False,
                    "named": {
                        "i": {"key": "inplace", "value": r"(T|F)"},
                    },
                },
                "torch": "SELU",
            },
            "pr": {
                "name": "PReLU",
                "arg": {
                    "req": False,
                    "named": {
                        "n": {"key": "num_parameters", "value": r"\d+$"},
                        "i": {"key": "init", "value": r"\d+(\.\d*)?$"},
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
                        },
                    },
                },
                "torch": "Hardshrink",
            },
            "ts": {
                "name": "TanhShrink",
                "torch": "Tanhshrink",
            },
        },
    },
    "D": {
        "name": "Dropout",
        "arg": {
            "req": False,
            "named": {
                "p": {
                    "key": "p",
                    "value": r"(1|0\.\d{1,2})$",
                },
                "i": {
                    "key": "inplace",
                    "value": r"(T|F)",
                },
            },
        },
        "torch": "Dropout",
    },
}
