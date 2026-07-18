# NNBOLT v0.1 grammar

This document defines the NNBOLT v0.1 architecture-string language and its flat
parameter projection. Sections explicitly marked normative form the language
contract. In normative sections, **MUST**, **MUST NOT**, **REQUIRED**, and **MAY**
have their usual requirements-language meanings.

An input shape describes one sample and excludes the batch dimension. A scalar input
width is equivalent to a rank-1 shape containing that width. Syntax parsing is
independent of an input shape; argument resolution, shape propagation, and model
construction additionally require an input shape and the scalar output binding `o`.

## 1. String grammar (normative)

The following EBNF uses `[...]` for an optional production, `{...}` for repetition,
`|` for alternatives, and quoted strings for terminals. `parse_component` accepts
the surface structure described here. The argument tables below further restrict
which keys and values are valid when arguments are resolved by `build` or `describe`.

```ebnf
architecture = { component } ;

component = linear
          | batch_norm
          | activation
          | dropout
          | convolution
          | pooling
          | flatten ;

linear = "L", "[", linear_width, { ",", named_argument }, "]" ;
batch_norm = "B", [ bracketed_named_arguments ] ;

activation = "A", activation_without_arguments
           | "A", activation_with_arguments,
             [ bracketed_named_arguments ] ;

dropout = "D", [ "s" ], [ bracketed_named_arguments ] ;
convolution = "C", "[", positive_integer,
              { ",", named_argument }, "]" ;

pooling = standard_pool, [ bracketed_named_arguments ]
        | "Pq", "[", positive_integer, "]" ;
standard_pool = "Pm" | "Pa" ;
flatten = "F" ;

bracketed_named_arguments = "[",
                            [ named_argument, { ",", named_argument } ],
                            "]" ;
named_argument = lowercase_letter, "=", value ;

linear_width = symbol | unsigned_integer | scale_expression ;
scale_expression = (symbol | unsigned_integer), "*", digit,
                   [ [ "." ], digit, [ digit ] ] ;

value = symbol
      | unsigned_integer
      | signed_integer
      | unsigned_decimal
      | signed_decimal
      | scale_expression
      | boolean
      | mapped_value_code ;

symbol = "d" | "o" ;
boolean = "T" | "F" ;
mapped_value_code = "t" | "n" ;
unsigned_integer = digit, { digit } ;
positive_integer = nonzero_digit, { digit } ;
signed_integer = [ "-" ], unsigned_integer ;
unsigned_decimal = unsigned_integer, ".", { digit } ;
signed_decimal = [ "-" ], unsigned_decimal ;
digit = "0" | nonzero_digit ;
nonzero_digit = "1" | "2" | "3" | "4" | "5"
              | "6" | "7" | "8" | "9" ;
lowercase_letter = "a" | "b" | "c" | "d" | "e" | "f" | "g"
                 | "h" | "i" | "j" | "k" | "l" | "m" | "n"
                 | "o" | "p" | "q" | "r" | "s" | "t" | "u"
                 | "v" | "w" | "x" | "y" | "z" ;
```

`architecture` permits the empty component stream; it parses to an empty list and
builds an empty sequential model. It is not representable by the flat parameter
encoding, which requires a final output block.

The generic value productions show all supported lexical forms. The component
metadata patterns below are authoritative for each argument and deliberately admit
only a subset of those forms. Positional arguments MUST precede named arguments.
Commas separate arguments; whitespace is never ignored.

### Component and enum terminals

The complete set of v0.1 component letters is:

| Letter | Component | Enum rule | Shape rule |
|---|---|---|---|
| `L` | Linear | none | linear |
| `B` | Batch normalization | none | size-from-shape |
| `A` | Activation | required activation code | preserve |
| `D` | Dropout | optional; bare `D` is ordinary dropout, `Ds` is spatial | preserve or spatial-preserve |
| `C` | Convolution | none | convolution |
| `P` | Pooling | required pool code | pool or adaptive-pool |
| `F` | Flatten | none | flatten |

Enum scanning uses maximal munch. After `A`, `D`, or `P`, the parser consumes the
entire contiguous run of lowercase letters before checking the code table. Thus a
longer unknown run is rejected as a whole; it is not split at a valid prefix.

The twenty-four activation codes are permanent v0.1 notation:

| Code | Layer | Named keys |
|---|---|---|
| `re` | ReLU | — |
| `lr` | LeakyReLU | `n`, `i` |
| `ge` | GELU | `a` |
| `el` | ELU | `a`, `i` |
| `se` | SELU | `i` |
| `pr` | PReLU | `n`, `i` |
| `si` | Sigmoid | — |
| `ta` | Tanh | — |
| `ss` | SoftShrink | `l` |
| `hs` | HardShrink | `l` |
| `ts` | TanhShrink | — |
| `sw` | SiLU | `i` |
| `mi` | Mish | `i` |
| `sp` | Softplus | `b`, `t` |
| `sn` | Softsign | — |
| `ht` | Hardtanh | `n`, `x`, `i` |
| `hw` | Hardswish | `i` |
| `hg` | Hardsigmoid | `i` |
| `lg` | LogSigmoid | — |
| `ce` | CELU | `a`, `i` |
| `rr` | RReLU | `l`, `u`, `i` |
| `rs` | ReLU6 | `i` |
| `sm` | Softmax | `d` |
| `lm` | LogSoftmax | `d` |

Codes with no named keys MUST NOT have an argument list. All other activation
argument lists are optional and MAY be empty. The pool codes are `m` for max pool,
`a` for average pool, and `q` for adaptive average pool. `Pm` and `Pa` have optional
argument lists at the structural level, but their `k` argument is semantically
required. `Pq` requires its bracketed positional target size.

### Argument terminals and value constraints

The non-activation named-argument keys and their metadata value patterns are:

- `L`: positional width
  `(d|o|\d+)(\*\d{1}(\.{0,1}\d{1,2})?)?$`; `b` (bias) uses `(T|F)`.
- `B`: `e` (epsilon) and `m` (momentum) use `(1|0\.\d{1,10})$`; `a`
  (affine) and `t` (track running statistics) use `(T|F)`.
- `D` and `Ds`: `p` uses `(1|0\.\d{1,2})$`; `i` uses `(T|F)`.
- `C`: the positional output-channel count uses `[1-9]\d*$`. The keys `k`
  (kernel size), `s` (stride), `p` (padding), and `g` (groups) all use
  `[1-9]\d*$`; `k` is required. Consequently, the default padding is zero, but
  an explicitly written convolution padding must be positive.
- `Pm` and `Pa`: required `k` and optional `s` use `[1-9]\d*$`; optional `p`
  uses `\d+$` and therefore permits explicit zero.
- `Pq`: the positional adaptive target uses `[1-9]\d*$`.
- `F`: no arguments.

Activation argument values are:

- `Alr`: `n` uses `(0(\.\d*)?|1(\.0*)?)$`; `i` uses `(T|F)`.
- `Age`: `a` uses `(t|n)$`. The code `t` maps to the backend string `tanh`, and
  `n` maps to `none`; raw backend strings are not language values.
- `Ael`: `a` uses `\d+(\.\d*)?$`; `i` uses `(T|F)`.
- `Ase`: `i` uses `(T|F)`.
- `Apr`: `n` uses `\d+$`; `i` uses `\d+(\.\d*)?$`.
- `Ass` and `Ahs`: `l` uses `(1|0\.\d{1,2})$`.
- `Asw`, `Ami`, `Ahw`, `Ahg`, and `Ars`: `i` uses `(T|F)`.
- `Asp`: `b` and `t` use
  `([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$`.
- `Aht`: `n` and `x` use `-?\d+(\.\d*)?$`; `i` uses `(T|F)`.
- `Ace`: `a` uses `([1-9]\d*(\.\d*)?|0\.\d*[1-9]\d*)$`; `i` uses
  `(T|F)`.
- `Arr`: `l` and `u` use `(1|0\.\d{1,2})$`; `i` uses `(T|F)`.
- `Asm` and `Alm`: `d` uses `-?\d+$`.
- `Are`, `Asi`, `Ata`, `Ats`, `Asn`, and `Alg`: no arguments.

## 2. Shape-propagation semantics (normative)

The running shape MUST contain at least one dimension. Rank-specific layer families
are selected from the running shape entering a component, before that component
updates the shape. Unless a rule below says otherwise, an invalid argument or shape
transition raises `ArgumentError`.

### Symbol binding

`o` is always bound to the scalar output width supplied by the caller. `d` is bound
to the original input width only when the original model input is rank 1. It does not
track the running width. For an originally shaped input, `d` remains unavailable even
after `F` produces a rank-1 running shape.

A linear scale expression multiplies its `d`, `o`, or integer base by its decimal
multiplier and converts the result to an integer. The multiplier's dot is optional
at the lexical level, so a dotless run such as `d*23` denotes the integer
multiplier 23. Because linear components require a rank-1 running shape, a scale
expression cannot make a linear component valid on a shaped running input.

### Linear

`L[w]` MUST receive a rank-1 running shape `(n,)`. It constructs `Linear(n, w)` and
changes the running shape to `(w,)`. The notation declares only the output width;
explicit input dimensions such as `L[d,64]` are invalid.

### Size-from-shape

`B` takes the leading size from the running shape, supplies it as the normalization
feature count, and preserves the complete shape. Its backend family is rank-driven
as shown below.

### Preserve

Every activation and ordinary `D` preserves the running shape. Their backend class is
independent of rank.

### Spatial-preserve

`Ds` requires a running shape of rank 2, 3, or 4, selects the corresponding spatial
dropout family, and preserves the complete shape. Rank 1 has no spatial axis and is
invalid.

### Convolution and ordinary pooling

`C`, `Pm`, and `Pa` require rank 2, 3, or 4. The first dimension is the channel count;
all remaining dimensions are spatial. Scalar `k`, `s`, and `p` values apply to every
spatial dimension. Each output dimension is

```text
out = floor((in + 2p - k) / s) + 1
```

Every computed spatial dimension MUST be at least 1. `C` requires its positional
output-channel count and named `k`; its defaults are `s=1`, `p=0`, and `g=1`.
Convolution changes the leading dimension to the declared output-channel count.
`Pm` and `Pa` require `k`, default `s` to `k`, default `p=0`, and preserve the leading
channel count.

### Adaptive pooling

`Pq[n]` requires rank 2, 3, or 4 and a positive positional target. It preserves the
leading channel count and replaces every spatial dimension with `n`.

### Flatten

`F` multiplies every dimension of the running sample shape and replaces that shape
with the single product. Because the batch dimension is not part of the running
shape, this matches the backend `Flatten` default that preserves its leading batch
dimension. `F` also accepts rank-1 running shapes, where the width is unchanged.

### Rank-selected backend families

| Component | Rank 1 | Rank 2 | Rank 3 | Rank 4 |
|---|---|---|---|---|
| `B` | BatchNorm1d | BatchNorm1d | BatchNorm2d | BatchNorm3d |
| `C` | invalid | Conv1d | Conv2d | Conv3d |
| `Pm` | invalid | MaxPool1d | MaxPool2d | MaxPool3d |
| `Pa` | invalid | AvgPool1d | AvgPool2d | AvgPool3d |
| `Pq` | invalid | AdaptiveAvgPool1d | AdaptiveAvgPool2d | AdaptiveAvgPool3d |
| `Ds` | invalid | Dropout1d | Dropout2d | Dropout3d |

Ranks absent from a family's table are invalid. `L` is always `Linear` but its shape
rule restricts it to rank 1. `A`, ordinary `D`, and `F` use rank-independent backend
classes.

## 3. Flat parameter encoding (normative)

The flat encoding is a projection of representable component streams into indexed
blocks. Block indices are canonical positive decimal integers, contiguous from 1.
Each block MUST contain exactly one anchor: `L{i}` for a linear block or `C{i}` for a
convolutional block.

The default intra-block orders are `LBAD` for linear blocks and `CBAPD` for
convolutional blocks. `linear_order` and `conv_order` MAY override them. An override
MUST begin with its family anchor and MUST be a permutation of exactly that family's
letters. The previous linear order remains expressible as `LBDA`.

Values are strings and project as follows:

| Key | Value form | String projection |
|---|---|---|
| `L{i}` | linear argument text | `L[<value>]` |
| `C{i}` | convolution argument text | `C[<value>]` |
| `B{i}` | empty or named argument text | bare `B` if empty, otherwise `B[<value>]` |
| `A{i}` | enum plus any argument list | `A<value>` |
| `P{i}` | enum, then optional comma and arguments | `m,k=2` becomes `Pm[k=2]`; `q,1` becomes `Pq[1]` |
| `D{i}` | ordinary arguments, or `s` plus optional arguments | `p=0.2` becomes `D[p=0.2]`; `s,p=0.2` becomes `Ds[p=0.2]` |

`P{i}` is valid only in a convolutional block. A convolutional block MUST NOT follow
a linear block. The final block MUST be linear, its first value token MUST be `o`,
and it MUST NOT contain dropout. `max_blocks`, when set directly or through
`DEFAULT_MAX_BLOCKS`, limits the number of contiguous blocks; the v0.1 default is no
limit. `None` values are absent, and unrelated keys outside the notation-key pattern
are ignored.

In the string language, `F` is REQUIRED and explicit at every convolution-to-linear
boundary. In the flat encoding, `F` is derived: `bolt_from_params` inserts it before
the first following linear block, while `to_params` validates and drops it. There is
no `F{i}` key because its value would always be the same empty constant and would
carry no information.

`to_params` starts a new block at each `L` or `C`, attaches modifiers to the preceding
anchor, and preserves component argument text. It accepts modifier orderings that
are not canonical, but a default emission then reorders them. Exact string round trips
therefore require the source string to follow the selected orders. Duplicate modifier
types, modifiers before an anchor, pooling in a linear block, convolution after
linear, and `F` anywhere except immediately at a convolution-to-linear boundary are
unrepresentable.

The inverse validates component-stream syntax and block representability. It does not
resolve component arguments or propagate shapes; callers that require those checks
MUST also build or describe the resulting architecture.

## 4. Invalid forms (normative)

The exception types in this section are part of the v0.1 behavior. All are subclasses
of `NNBoltError`.

| Invalid form | Example | Exception |
|---|---|---|
| Explicit input dimensions | `L[d,64]` | `ArgumentError` |
| Reserved digit or parenthesis in the component stream | `1L[o]`, `(L[o])` | `ParseError` |
| Unknown component | `X[o]` | `ParseError` |
| Unknown enum code | `Azz` | `ParseError` |
| Unknown named argument | `D[x=0.5]` | `ArgumentError` |
| Malformed argument value | `D[p=bad]` | `ArgumentError` |
| Unterminated or otherwise malformed component structure | `L[d` | `ParseError` |
| Missing linear width | `L` | `ParseError` |
| Missing convolution kernel | `C[4]` | `ArgumentError` |
| Missing adaptive-pool target | `Pq` | `ParseError` |
| Explicit zero convolution padding | `C[4,k=3,p=0]` | `ArgumentError` |
| Linear component on a shaped running input | `L[4]` | `ArgumentError` |
| Spatial component on rank 1 | `C[4,k=3]`, `Pm[k=2]`, `Ds` | `ArgumentError` |
| `d` or a `d` scale on a shaped model input | `L[d]`, `L[d*2]` | `ArgumentError` |
| Spatial arithmetic producing an output below 1 | `C[4,k=3]` on `(3, 2)` | `ArgumentError` |

Unknown named arguments and malformed values are detected during argument resolution,
not by `parse_component` alone. Raw mapped backend strings, such as a GELU
approximation value other than `t` or `n`, are malformed values.

The parameter layer raises `ParamsError` for all of these violations:

- dropout on the final block;
- a convolutional block after a linear block;
- a non-canonical index such as `L01`, an index at or below zero, a gap, or any
  otherwise orphaned notation key;
- both `L{i}` and `C{i}` anchoring one block;
- an invalid component-order override, an exceeded block limit, a pool modifier in a
  linear block, or a final block that is not `L...o`;
- any string unrepresentable under the inverse rules in section 3.

When `to_params` receives a component stream that raises `ParseError`, it wraps that
failure in `ParamsError`.

## 5. Reserved syntax and stability policy (normative)

The following allocation is reserved by v0.1:

| Syntax | Reservation |
|---|---|
| `(` and `)` | Future branching |
| `0` through `9` in the component stream | Future residual ring closure |
| `E` | Embeddings |
| `M` | Merge operators for branching |
| `N` | Further normalization families |
| `R` | Recurrent components |
| `T` | Transposed convolutions |
| `U` | Upsampling |

Digits remain ordinary value characters inside bracketed argument lists. The enum
codes for the unimplemented reserved families are not fixed by v0.1.

The unallocated component-letter pool is `G`, `H`, `I`, `J`, `K`, `O`, `Q`, `S`,
`V`, `W`, `X`, `Y`, and `Z`.

Any architecture string valid in v0.1 MUST remain valid, with identical meaning, in
every later NNBOLT version.

## 6. `describe` output (non-normative)

`describe` is a human-readable convenience. Its wording and formatting are not part
of the stable language and are not covered by the string-stability policy.

## 7. Worked examples

The parser's documented linear examples are:

1. `L[o,b=T]`
2. `L[d]AreL[o]`
3. `L[d]AreL[d]AreL[o]`
4. `L[d]D[p=0.5]AreL[o]`
5. `L[d]D[p=0.5]AreL[d]D[p=0.5]L[o]`
6. `L[d*1.2]D[p=0.5]AreL[d*0.8]D[p=0.5]AreL[o]`
7. `L[d]BAreL[o]`
8. `L[d]B[a=T]AreL[d]B[a=T]AreL[o]`
9. `L[d]BD[p=0.5]AreL[o]`
10. `L[d*1.2]BAreL[d*0.8]BAreL[o]`
11. `L[d]B[e=0.001,m=0.1]AreL[o]`

These use rank-1 input width 10 and output width 3. `d` always denotes the original
width 10, including after an earlier linear transition.

The golden model examples are:

- `L[o]` with input width 10 and output width 1.
- `L[64]AreL[o]` with input width 10 and output width 1.
- `C[32,k=3,p=1]BAreC[32,k=3,p=1]BArePm[k=2]C[64,k=3,p=1]BArePq[1]FL[128]AreD[p=0.5]L[o]`
  with input shape `(3, 32, 32)` and output width 10.
- `C[16,k=3]BArePm[k=2]FL[o]` with input shape `(8, 64)` and output width 4.
- `C[8,k=3,p=1]BArePq[2]FL[o]` with input shape `(2, 8, 8, 8)` and output
  width 3.

Every string in this section is built by the parametrized grammar-example test. The
invalid examples in section 4 are likewise exercised with their exact documented
exception classes.
