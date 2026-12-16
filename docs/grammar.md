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
`|` for alternatives, and quoted strings for terminals. `parse` accepts
the surface structure described here. The argument tables below further restrict
which keys and values are valid when arguments are resolved by `validate`, `build`,
or `describe`.

```ebnf
architecture = { component } ;

component = linear
          | batch_norm
          | activation
          | dropout
          | convolution
          | pooling
          | flatten
          | transposed_convolution
          | upsample
          | normalization
          | embedding
          | padding
          | channel_shuffle
          | block_transform
          | identity ;

linear = "L", "[", size_value, { ",", named_argument }, "]" ;
batch_norm = "B", [ "s" ], [ bracketed_named_arguments ] ;

activation = "A", bare_activation_code
           | "A", argument_activation_code,
             [ bracketed_named_arguments ] ;
bare_activation_code = "re" | "si" | "ta" | "ts"
                     | "sn" | "lg" | "sx" ;
argument_activation_code = "lr" | "ge" | "el" | "se" | "pr"
                         | "ss" | "hs" | "sw" | "mi" | "sp"
                         | "ht" | "hw" | "hg" | "ce" | "rr"
                         | "rs" | "sm" | "lm" | "gl" | "th"
                         | "smi" ;

dropout = "D", [ "s" | "a" | "as" ], [ bracketed_named_arguments ] ;
convolution = "C", "[", size_value,
              { ",", named_argument }, "]" ;

pooling = standard_pool, [ bracketed_named_arguments ]
        | adaptive_pool, "[", per_dimension_value, "]"
        | "Pp", "[", unsigned_decimal,
          { ",", named_argument }, "]"
        | "Pf", [ bracketed_named_arguments ] ;
standard_pool = "Pm" | "Pa" ;
adaptive_pool = "Pqa" | "Pqm" ;
flatten = "F", [ "[", signed_integer,
                  [ ",", signed_integer ], "]" ]
        | "Fu", "[", signed_integer, ",", per_dimension_value, "]" ;
transposed_convolution = "T", "[", size_value,
                         { ",", named_argument }, "]" ;
upsample = "U", [ bracketed_arguments ]
         | ( "Up" | "Uu" ), "[", positive_integer, "]" ;
normalization = "N", ("la" | "gr" | "in" | "lo" | "rm"),
                [ bracketed_arguments ] ;
embedding = "E", "[", size_value, { ",", named_argument }, "]" ;
padding = "Z", ("z" | "r" | "e" | "c" | "f"),
          "[", per_dimension_value, { ",", named_argument }, "]" ;
channel_shuffle = "S", "[", positive_integer, "]" ;
block_transform = "K", ("u" | "f"), [ bracketed_named_arguments ] ;
identity = "I" ;

bracketed_named_arguments = "[",
                            [ named_argument, { ",", named_argument } ],
                            "]" ;
bracketed_arguments = "[", [ argument, { ",", argument } ], "]" ;
named_argument = lowercase_letter, "=", value ;
argument = value | named_argument ;

size_value = size_base, [ multiplication | division ] ;
size_base = symbol | unsigned_integer ;
multiplication = "*", (symbol | unsigned_integer | unsigned_decimal) ;
division = "/", (symbol | positive_integer) ;

per_dimension_value = dimension_value, { ":", dimension_value } ;
dimension_value = size_value | unsigned_decimal | "n" ;

value = symbol
      | unsigned_integer
      | signed_integer
      | unsigned_decimal
      | signed_decimal
      | size_value
      | per_dimension_value
      | boolean
      | mapped_value_code ;

symbol = "c" | "d" | "o" | "s1" | "s2" | "s3" ;
boolean = "T" | "F" ;
mapped_value_code = "t" | "n" | "z" | "r" | "e" | "c"
                  | "s" | "v" | "l" | "b" ;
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

The generic value productions show all supported lexical forms. Component metadata
assigns each argument a value class: **size**, **geometry**, or **option**. Size
positions admit symbols and size expressions; geometry and option positions admit
only their metadata patterns. The current size positions are `L` widths, `C` output
channels, transposed-convolution output channels, embedding widths, and target
extents for `Pqa`/`Pqm`, `U`, `Pf`, `Kf`, and `Fu`. Components inherit this
placement rule by declaring their metadata class.

Geometry values (`k`, `s`, `p`, `d`, and `g`) admit only their literal metadata
patterns in v0.1: a deliberate decision, not an omission. Option values likewise
admit only their metadata patterns. The `g` group count remains scalar; the argument
tables identify geometry positions that permit per-dimension values.

A size expression contains one base and at most one operation. Multiplication
accepts a symbol or any unsigned integer or decimal multiplier; division accepts a
symbol or a positive-integer divisor. Symbol operands resolve exactly like symbol
bases, with the same availability rules, so expressions can relate two input
quantities: after flattening a shaped input, `L[d/c]` is its per-channel size.
Operation chaining such as `d*2/3` is deliberately not part of v0.1.

The `:` separator supplies per-dimension values to positions marked per-dimension.
One value applies to every spatial dimension. Otherwise the value count MUST equal
the spatial rank. Explicit `Z` padding additionally accepts two values per spatial
dimension. Unflatten extents are per-dimension in form but are counted against the
declared dimension's factorization, not the spatial rank, so any number of extents
is valid when their product matches. Each element accepts the position's value
class. Geometry elements are literal integers and size elements follow the size
placement rule. For adaptive targets, `n` keeps the corresponding running
dimension. Thus `C[4,k=3:5]` uses a rectangular kernel, `Pqa[4:2]` targets
`(4, 2)`, and `Pqa[s1/2:n]` combines an expression with a kept dimension.

Mapped padding codes are scalar alternatives and MUST NOT appear inside a
per-dimension numeric value. Thus `p=s` and `p=v` are valid, while `p=s:1`, `p=1:v`,
and `p=s:v` are invalid.

Argument metadata MAY declare the running-shape ranks on which an argument is
available. Using such an argument at another rank raises `ArgumentError` naming the
resolved backend family and the supported ranks. This restriction is independent of
the component family's own rank table.

The component metadata patterns below are authoritative for literal and option forms.
Positional arguments MUST precede named arguments. Commas separate arguments;
whitespace is never ignored. Argument elements MUST NOT be empty: a leading,
trailing, or doubled comma raises `ArgumentError`. A named argument MUST NOT be
written more than once in one component.

### Component and enum terminals

The complete set of v0.1 component letters is:

| Letter | Component | Enum rule | Shape rule |
|---|---|---|---|
| `L` | Linear | none | linear |
| `B` | Batch normalization | optional `s` for SyncBatchNorm | size-from-shape |
| `A` | Activation | required activation code | preserve |
| `D` | Dropout | optional `s`, `a`, or `as` | preserve or spatial-preserve |
| `C` | Convolution | none | convolution |
| `P` | Pooling | required pool code | pool or adaptive-pool |
| `F` | Flatten | optional `u` for Unflatten | flatten or unflatten |
| `T` | Transposed convolution | none | transposed convolution |
| `U` | Upsampling | optional `p`/`u` for pixel rearrangement | interpolate or rearrange |
| `N` | Normalization | required | preserve |
| `E` | Embedding | none | append embedding width |
| `Z` | Explicit padding | required | grow spatial dimensions |
| `S` | Channel shuffle | none | preserve |
| `K` | Fold/unfold | required `f`/`u` | block reshape |
| `I` | Identity | none | preserve |

Enum scanning uses maximal munch. After any enum-capable component, the parser consumes
the entire contiguous run of lowercase letters before checking the code table. Thus a
longer unknown run is rejected as a whole; it is not split at a valid prefix.

Activation codes are permanent once assigned: later versions MAY add codes but MUST
NOT rename or remove these or change their meaning.

| Code | Layer | Named keys |
|---|---|---|
| `re` | ReLU | None |
| `lr` | LeakyReLU | `n`, `i` |
| `ge` | GELU | `a` |
| `el` | ELU | `a`, `i` |
| `se` | SELU | `i` |
| `pr` | PReLU | `n`, `i` |
| `si` | Sigmoid | None |
| `ta` | Tanh | None |
| `ss` | SoftShrink | `l` |
| `hs` | HardShrink | `l` |
| `ts` | TanhShrink | None |
| `sw` | SiLU | `i` |
| `mi` | Mish | `i` |
| `sp` | Softplus | `b`, `t` |
| `sn` | Softsign | None |
| `ht` | Hardtanh | `n`, `x`, `i` |
| `hw` | Hardswish | `i` |
| `hg` | Hardsigmoid | `i` |
| `lg` | LogSigmoid | None |
| `ce` | CELU | `a`, `i` |
| `rr` | RReLU | `l`, `u`, `i` |
| `rs` | ReLU6 | `i` |
| `sm` | Softmax | `d` |
| `lm` | LogSoftmax | `d` |
| `gl` | GLU | `d` |
| `th` | Threshold | `t`, `v`, `i` |
| `smi` | Softmin | `d` |
| `sx` | Softmax2d | None |

Codes with no named keys MUST NOT have an argument list. All other activation
argument lists are optional and MAY be empty. Pool codes are `m` max, `a` average,
`qa` adaptive average, `qm` adaptive max, `p` LP, and `f` fractional max. `Pm`,
`Pa`, and `Pp` require `k`; `Pqa` and `Pqm` require a positional target.

The other enum families are `D` bare/`s`/`a`/`as` for Dropout, spatial Dropout,
AlphaDropout, and FeatureAlphaDropout; `U` bare/`p`/`u` for Upsample,
PixelShuffle, and PixelUnshuffle; `N` `la`/`gr`/`in`/`lo`/`rm` for LayerNorm,
GroupNorm, InstanceNorm, LocalResponseNorm, and RMSNorm; `Z` `z`/`r`/`e`/`c`/`f`
for zero, reflection, replication, circular, and constant padding; and `K` `u`/`f`
for Unfold/Fold.

### Argument terminals and value constraints

The non-activation arguments, classes, and literal metadata patterns are:

- `L`: the positional width is a size value whose literal pattern is `[1-9]\d*$`;
  `b` (bias) is an option using `(T|F)`.
- `B` and `Bs`: `e` (epsilon) and `m` (momentum) use `(1|0\.\d{1,10})$`; `a`
  (affine) and `t` (track running statistics) use `(T|F)`; all are options.
- `D`, `Ds`, `Da`, and `Das`: option `p` uses `(1|0\.\d{1,2})$`; option
  `i` uses `(T|F)`.
- `C`: the positional output-channel count is a size value whose literal pattern
  is `[1-9]\d*$`. Required `k` (kernel size), optional `s` (stride), and optional
  `d` (dilation) use `[1-9]\d*$` per element and permit per-dimension values.
  Optional `p` (padding) uses `\d+$` per element and permits per-dimension values,
  so explicit zero padding is valid; its scalar alternatives are `s` for backend
  `"same"` and `v` for backend `"valid"`. Optional scalar `g` (groups) uses
  `[1-9]\d*$`. Option `b` (bias) uses `(T|F)`. Option `m` (padding mode) uses
  `(z|r|e|c)$`, mapping respectively to backend `"zeros"`, `"reflect"`,
  `"replicate"`, and `"circular"`. Defaults are `s=1`, `p=0`, `d=1`, `g=1`,
  `b=T`, and `m=z`.
- `Pm`: required `k` and optional `s` and `d` use `[1-9]\d*$` per element;
  optional `p` uses `\d+$` per element. All four are per-dimension geometry
  values. Option `c` (ceil mode) uses `(T|F)`. Defaults are `s=k`, `p=0`, `d=1`,
  and `c=F`.
- `Pa`: required `k` and optional `s` use `[1-9]\d*$` per element; optional `p`
  uses `\d+$` per element. All three are per-dimension geometry values. Options
  `c` (ceil mode) and `u` (count include pad) use `(T|F)` and default to `F` and
  `T`, respectively. Option `v` (divisor override) uses `[1-9]\d*$` and is
  available only at running ranks 3 and 4, which resolve to `AvgPool2d` and
  `AvgPool3d`; `AvgPool1d` has no corresponding backend argument. The default
  stride is `s=k`, and the default padding is `p=0`. `Pa` has no dilation.
- `Pqa` and `Pqm`: the positional adaptive target is a per-dimension size value whose
  literal element pattern is `[1-9]\d*$`; `n` keeps the corresponding running dimension.
- `Pp`: the positional literal norm type is a positive integer or decimal. Required
  per-dimension `k`, optional per-dimension `s=k`, and option `c=F` are the only named
  arguments; the backend has no padding argument.
- `Pf`: per-dimension `k` is required. Exactly one of per-dimension size-class `t`
  (output size) or per-dimension literal `r` (ratio strictly between 0 and 1) is
  required.
- `F`: optional signed literal positional start `a` and end `b` sample dimensions;
  `b` defaults to `-1`. `Fu` requires a signed literal dimension followed by
  per-dimension size-class extents.
- `T`: the positional output-channel count is size-class. Required `k`, optional
  `s=1`, numeric-only `p=0`, `d=1`, and `u=0` are per-dimension geometry; `g=1`
  is scalar literal and `b=T` is boolean. Padding strings and `m` are invalid.
- `U`: an optional positive numeric literal positional scale, integer or decimal,
  is mutually exclusive with per-dimension size-class `z`. The scale is itself
  per-dimension: `U[2:3]` scales each spatial dimension separately. Option `m`
  maps `n/l/b/c/t` to nearest/linear/bilinear/bicubic/trilinear and defaults to
  `n`; `a` is boolean align-corners. `Up` and `Uu` require a positive literal
  integer factor.
- `Nla` and `Nrm`: optional literal positional trailing-dimension count `j` defaults
  to 1; `e` is epsilon and `a` is elementwise-affine. `Nla` additionally has boolean
  `b` bias. `Ngr` requires positional literal groups and has `e`, `a`, and `b`.
  `Nin` has `e`, momentum `m`, affine `a`, track-stats `t`, and bias `b`. `Nlo`
  requires positional literal size and has `a` alpha, `b` beta, and `k` constant.
- `E`: positional embedding width is size-class. Positive literal vocabulary `v` is
  required; signed literal `i` is padding index; `x` is max norm; `n` is norm type;
  `q` is scale-gradient-by-frequency; and `s` is sparse.
- `Z`: positional nonnegative literal padding is scalar, per-dimension, or per-side.
  `Zf` additionally requires signed numeric fill `v`.
- `S`: positional groups is a required positive literal integer.
- `Ku`: required per-dimension `k`, with per-dimension `d=1`, `p=0`, and `s=1`.
  `Kf` additionally requires per-dimension size-class output size `z`.
- `I`: no arguments.

Activation argument values are options:

- `Alr`: `n` uses `\d+(\.\d*)?$`; `i` uses `(T|F)`.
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
- `Asm`, `Alm`, `Asmi`, and `Agl`: `d` uses `-?\d+$`.
- `Ath`: required `t` and `v` use `-?\d+(\.\d*)?$`; `i` uses `(T|F)`.
- `Are`, `Asi`, `Ata`, `Ats`, `Asn`, and `Alg`: no arguments.

## 2. Shape-propagation semantics (normative)

The running shape MUST contain at least one dimension, every input dimension MUST
be at least 1, and the output width MUST be at least 1. Rank-specific layer families
are selected from the running shape entering a component, before that component
updates the shape. Unless a rule below says otherwise, an invalid argument or shape
transition raises `ArgumentError`. Every such error also reports the failing
component's one-based character start and the input through the end of that
component, so a failure among repeated identical components is locatable from the
message alone.

### Sample-dimension indices

Every dimension argument is a 0-based index into the sample shape, where dimension 0
is the channel or feature axis. Negative indices count from the end. The valid range
for sample rank `r` is `-r` through `r-1`. When the backend counts the batch axis,
NNBOLT adds one to nonnegative indices; negative indices already identify the same
sample dimension. This rule covers `F`, `Fu`, `Agl`, `Asm`, `Alm`, and `Asmi`.

### Symbol binding

Every symbol binds to the original model input or caller-supplied output and never to
the running shape:

- `o` is the scalar output width supplied by the caller.
- `d` is the product of every dimension in one original input sample; for a rank-1
  input this equals the input width. For `(3, 32, 32)`, `d` is `3072`.
- `c` is original input dimension 0 for inputs of rank 2 or greater. Rank-1 inputs
  have no channel axis, so the symbol is unavailable.
- `s1`, `s2`, and `s3` are original spatial dimensions 1, 2, and 3. Each is available
  only when the original input has the corresponding dimension: their minimum input
  ranks are 2, 3, and 4 respectively.

Using an unavailable symbol raises `ArgumentError` naming the symbol, its minimum
input rank, and the received rank.

Multiplication converts `base * multiplier` to an integer with `int()` truncation.
Division uses integer floor semantics: `d/3` is exactly `3` when `d` is `9`. A size
value MUST resolve to at least 1: an expression that floors or truncates to 0, such
as `L[d/100]` on input width 64, raises `ArgumentError` rather than silently
building a zero-width layer. A symbol or expression does not relax a component's
running-rank rule: `L[d]` is invalid on a shaped running input, while `FL[d]` is
valid because `F` first produces a rank-1 running shape.

### Linear

`L[w]` MUST receive a rank-1 running shape `(n,)`. It constructs `Linear(n, w)` and
changes the running shape to `(w,)`. The notation declares only the output width;
explicit input dimensions such as `L[d,64]` are invalid.

### Size-from-shape

`B` takes the leading size from the running shape, supplies it as the normalization
feature count, and preserves the complete shape. Its backend family is rank-driven
as shown below.

### Preserve

Every activation except `Agl`, ordinary `D`, `Da`, `I`, and the normalization
families preserves the running shape. `Asm[d=0]`, for example, constructs backend
`Softmax(dim=1)`, not a batch-dimension softmax.

### Spatial-preserve

`Ds` requires rank 2, 3, or 4. `Das` and `Nlo` require rank 2 or greater. These
components preserve the complete shape; rank 1 has no spatial axis and is invalid.

### Convolution and ordinary pooling

`C`, `Pm`, and `Pa` require rank 2, 3, or 4. The first dimension is the channel count;
all remaining dimensions are spatial. Scalar geometry applies to every spatial
dimension. A per-dimension geometry count that differs from the running spatial rank
raises `ArgumentError`.

For numeric padding, the base sliding-window arithmetic for each spatial dimension is

```text
numerator = in + 2p - dil * (k - 1) - 1
out = floor(numerator / s) + 1
```

`C` uses its written dilation, defaulting `dil=1`. It requires its positional
output-channel size value and named `k`; its other defaults are `s=1`, `p=0`, `g=1`,
`b=T`, and `m=z`. Numeric `p=0` is equivalent to omitted padding. `p=v` is backend
`"valid"` and uses the numeric arithmetic with `p=0`. `p=s` is backend `"same"`,
keeps every spatial dimension unchanged, and MUST have stride 1 in every dimension.
The `m` padding mode changes how padded values are supplied but does not change shape
arithmetic. Convolution changes the leading dimension to the resolved output-channel
count. For `C` and `T`, both the entering channel count and the declared output
channels MUST be divisible by `g`.

`Pm` and `Pa` require `k`, default `s` to `k`, default `p=0`, and preserve the leading
channel count. `Pm` uses its written dilation and defaults `dil=1`; `Pa` always uses
`dil=1`. With `c=F`, both use the floor formula above. With `c=T`, they first use
ceiling division:

```text
out = ceil(numerator / s) + 1
```

They then apply PyTorch's final-window adjustment. If the last candidate window starts
at or beyond `in + p`, it lies wholly in the right padded region and is dropped:

```text
if (out - 1) * s >= in + p:
    out = out - 1
```

For the boundary case `in=5`, `k=2`, `s=2`, `p=1`, and `dil=1`, ceiling division
naively gives 4, but the final-window adjustment gives the backend output 3. Every
computed spatial dimension MUST be at least 1. `Pa` options `u` and `v` change the
averaging divisor but do not change the propagated shape.

For `Pm` and `Pa`, each padding amount MUST be at most half the literal kernel size
(`2p <= k`); the backend does not relax this limit for dilation. At rank 4, `Pa`
and `Pp` additionally require every unpadded spatial input to be at least its
kernel size, a constraint their rank-2 and rank-3 backends do not impose.

### Adaptive and fractional pooling

`Pqa[target]` and `Pqm[target]` require rank 2, 3, or 4. A scalar target replaces
every spatial dimension; a multi-value target replaces each corresponding dimension;
and `n` keeps the running dimension. `Pf` supports ranks 3 and 4 and requires exactly
one of target size or target ratio. Ratio output is `floor(in * r)`. The fit rule is
rank-dependent because the backends differ: at rank 3 each target and kernel MUST
satisfy `target + kernel <= input + 1`, while the rank-4 backend is strict and
requires `target + kernel <= input`.

### Transposed convolution and upsampling

`T` supports ranks 2 through 4 and computes each spatial output as:

```text
out = (in - 1) * s - 2p + d * (k - 1) + u + 1
```

Each `u` MUST be smaller than `max(s, d)`. Bare `U` requires exactly one of scale or
size. Scale output is `floor(in * f)` and MUST remain at least 1. Nearest mode
accepts sample ranks 2 through 4, the backend's 5D input limit once the batch
dimension is added; linear requires rank 2, bilinear and bicubic rank 3, and
trilinear rank 4. `a=` is invalid with nearest mode. `Up[r]` and `Uu[r]` require rank 3;
PixelShuffle requires channels divisible by `r^2`, while PixelUnshuffle requires each
spatial dimension divisible by `r`.

### Normalization, embedding, and dimension-changing activations

`Nla[j]` and `Nrm[j]` normalize the trailing `j` sample dimensions, with
`1 <= j <= rank`. `Ngr[g]` requires channels divisible by `g`. `Nin` is rank-selected
and additionally requires more than one spatial element, because per-sample instance
statistics over a single element are undefined and the backend rejects them at
forward. `Nlo` requires a spatial axis. `Bs` forwards without distributed setup;
synchronization occurs only under the backend's distributed configuration. `Nrm`
requires torch 2.4 or later.

The `b` arguments of `Nla`, `Ngr`, and `Nin` are available in torch 2.13, but their
introduction versions are not asserted. If an older backend rejects one as an
unexpected constructor keyword, `build` raises `BuildError` stating that the argument
requires a newer installed torch.

`E` is valid only first, accepts backend-enforced integer token indices, and appends
the embedding width. Its padding index `i` MUST lie within the vocabulary bounds
`-v` through `v-1`. Its output is channels-last: `E` -> `C` builds but is not the
idiomatic temporal-convolution composition; `E` -> `F` -> head is idiomatic v0.1.
`Agl[d]` halves an even selected dimension. `Asx` accepts rank 3 only.

### Padding, shuffle, and block transforms

`Z` supports ranks 2 through 4. Per-side notation uses natural dimension order (`s1`
pair first); the builder reverses dimension-pair order for the backend. Reflection
amounts MUST be smaller than their input dimension. Circular amounts MUST NOT exceed
their input dimension, because the backend refuses to wrap content around more than
once. `S[g]` requires rank 2 or greater and channels divisible by `g`.

`Ku` maps rank-3 `(C,H,W)` to `(C*product(k), L)`, where `L` is the product of the
sliding-window counts. `Kf` accepts rank 2, requires its first dimension divisible by
`product(k)`, and requires its second dimension to equal the block-count arithmetic.

### Flatten and unflatten

Bare `F` multiplies every sample dimension. `F[a]` and `F[a,b]` multiply only the
inclusive bounds-checked range; start MUST NOT follow end. `Fu[a,sizes]` replaces one
bounds-checked dimension by sizes whose product MUST equal the original dimension.

### Rank-selected backend families

| Component | Rank 1 | Rank 2 | Rank 3 | Rank 4 |
|---|---|---|---|---|
| `B` | BatchNorm1d | BatchNorm1d | BatchNorm2d | BatchNorm3d |
| `C` | invalid | Conv1d | Conv2d | Conv3d |
| `Pm` | invalid | MaxPool1d | MaxPool2d | MaxPool3d |
| `Pa` | invalid | AvgPool1d | AvgPool2d | AvgPool3d |
| `Pqa` | invalid | AdaptiveAvgPool1d | AdaptiveAvgPool2d | AdaptiveAvgPool3d |
| `Pqm` | invalid | AdaptiveMaxPool1d | AdaptiveMaxPool2d | AdaptiveMaxPool3d |
| `Pp` | invalid | LPPool1d | LPPool2d | LPPool3d |
| `Pf` | invalid | invalid | FractionalMaxPool2d | FractionalMaxPool3d |
| `Ds` | invalid | Dropout1d | Dropout2d | Dropout3d |
| `T` | invalid | ConvTranspose1d | ConvTranspose2d | ConvTranspose3d |
| `Nin` | invalid | InstanceNorm1d | InstanceNorm2d | InstanceNorm3d |
| `Z*` | invalid | `*Pad1d` | `*Pad2d` | `*Pad3d` |
| `Ku` | invalid | invalid | Unfold | invalid |
| `Kf` | invalid | Fold | invalid | invalid |

Ranks absent from a family's table are invalid. `L` is always `Linear` but its shape
rule restricts it to rank 1. Other families use rank-independent backend classes but
still obey their declared shape validations.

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
| `P{i}` | enum, then optional comma and arguments | `m,k=2` becomes `Pm[k=2]`; `qa,1` becomes `Pqa[1]` |
| `D{i}` | ordinary arguments, or any registered enum plus optional arguments | `p=0.2` becomes `D[p=0.2]`; `as,p=0.2` becomes `Das[p=0.2]` |

`P{i}` is valid only in a convolutional block. A convolutional block MUST NOT follow
a linear block. The final block MUST be linear, its first value token MUST be `o`,
and it MUST NOT contain dropout. `max_blocks`, when set directly or through
`nnbolt.params.DEFAULT_MAX_BLOCKS`, limits the number of contiguous blocks; the v0.1
default is no limit. The module-level setting is the single default location. `None`
values are absent, and unrelated keys outside the notation-key pattern are ignored.

In the string language, `F` is REQUIRED and explicit at every convolution-to-linear
boundary. In the flat encoding, `F` is derived: `from_params` inserts it before
the first following linear block, while `to_params` validates and drops it. There is
no `F{i}` key because its value would always be the same empty constant and would
carry no information.

`to_params` starts a new block at each `L` or `C`, attaches only representable
`B`, `A`, `P`, and `D` modifiers to the preceding anchor, and preserves component
argument text. It accepts modifier orderings that
are not canonical, but a default emission then reorders them. Exact string round trips
therefore require the source string to follow the selected orders. Duplicate modifier
types, modifiers before an anchor, pooling in a linear block, convolution after
linear, and `F` anywhere except immediately at a convolution-to-linear boundary are
unrepresentable. Only bare boundary `F` is representable. `Bs`, partial `F`, `Fu`,
and every component letter outside `L`, `C`, `B`, `A`, `P`, and `D` raise
`ParamsError` rather than discarding information.

The inverse validates component-stream syntax and block representability. It does not
resolve component arguments or propagate shapes; callers that require those checks
MUST also validate, build, or describe the resulting architecture.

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
| Missing adaptive-pool target | `Pqa` | `ParseError` |
| Linear component on a shaped running input | `L[4]` | `ArgumentError` |
| Spatial component on rank 1 | `C[4,k=3]`, `Pm[k=2]`, `Ds` | `ArgumentError` |
| Unavailable original-input symbol | `L[c]` on rank 1, `FL[s2]` on rank 2 | `ArgumentError` |
| Per-dimension count differs from spatial rank | `Pqa[4:2]` on `(3, 8)` | `ArgumentError` |
| Geometry count differs from spatial rank | `C[4,k=3:3:3]` on `(3, 8, 9)` | `ArgumentError` |
| Same padding with non-unit stride | `C[4,k=3,p=s,s=2]` | `ArgumentError` |
| Padding mode mixed with numeric dimensions | `C[4,k=3,p=s:1]` | `ArgumentError` |
| Invalid padding or padding-mode code | `C[4,k=3,p=x]`, `C[4,k=3,m=x]` | `ArgumentError` |
| Argument unavailable for resolved rank | `Pa[k=2,v=2]` on `(3, 8)` (`AvgPool1d`) | `ArgumentError` |
| Chained size expression | `L[d*2/3]` | `ArgumentError` |
| Expression in a geometry argument | `C[4,k=c*2]` | `ArgumentError` |
| Spatial arithmetic producing an output below 1 | `C[4,k=3]` on `(3, 2)` | `ArgumentError` |
| Transposed-conv output padding not below stride/dilation | `T[4,k=3,s=1,u=1]` | `ArgumentError` |
| Upsample scale/size neither or both supplied | `U`, `U[2.0,z=4]` | `ArgumentError` |
| Interpolation mode incompatible with rank | `U[2.0,m=b]` on `(3, 4)` | `ArgumentError` |
| Nearest interpolation with align corners | `U[2.0,a=T]` | `ArgumentError` |
| Upsampling produces an extent below 1 | `U[0.0]` | `ArgumentError` |
| Pixel shuffle channels not divisible by factor squared | `Up[2]` on `(6,4,5)` | `ArgumentError` |
| Pixel unshuffle extent not divisible by factor | `Uu[3]` on `(2,8,9)` | `ArgumentError` |
| Normalized trailing count outside sample rank | `Nla[3]` on `(3,4)` | `ArgumentError` |
| Groups do not divide channels | `Ngr[4]` or `S[4]` on six channels | `ArgumentError` |
| Embedding not first | `IE[4,v=10]` | `ArgumentError` |
| GLU dimension odd or out of bounds | `Agl[d=0]` on `(5,4)` | `ArgumentError` |
| Softmax2d rank other than 3 | `Asx` on `(4,6)` | `ArgumentError` |
| Fractional pool target selection invalid | `Pf[k=2]`, `Pf[k=2,t=3,r=0.5]` | `ArgumentError` |
| Fractional target plus kernel does not fit | `Pf[k=4,t=4:4]` on `(3,6,7)` | `ArgumentError` |
| Reflection amount not below input extent | `Zr[6]` on `(3,6,7)` | `ArgumentError` |
| Padding value count invalid for rank | `Zz[1:2:3]` on `(3,6,7)` | `ArgumentError` |
| Fold channel or block arithmetic mismatch | `Kf[z=4:5,k=2]` on `(11,12)` | `ArgumentError` |
| Dimension index outside sample rank | `F[3]` on `(2,3,4)` | `ArgumentError` |
| Flatten start follows end | `F[2,0]` | `ArgumentError` |
| Unflatten target product mismatch | `Fu[1,3]` on `(3,4)` | `ArgumentError` |
| Empty argument element | `L[o,,b=F]`, `L[4,]`, `D[,p=0.5]` | `ArgumentError` |
| Duplicate named argument | `L[4,b=T,b=F]` | `ArgumentError` |
| Size expression resolving below 1 | `L[d/100]` on input width 64 | `ArgumentError` |
| Nonpositive input dimension or output width | `L[4]` with input width 0 | `ArgumentError` |
| Convolution channels not divisible by groups | `C[9,k=3,g=2]` on `(4,8,8)` | `ArgumentError` |
| Pool padding above half the kernel | `Pm[k=2,p=2]` on `(3,8,8)` | `ArgumentError` |
| Rank-4 average or LP pool kernel exceeding input | `Pa[k=1:1:3]` on `(1,4,4,2)` | `ArgumentError` |
| Rank-4 fractional target at the rank-3 boundary | `Pf[k=2,t=5]` on `(1,6,6,6)` | `ArgumentError` |
| Circular amount above input extent | `Zc[7]` on `(2,6,6)` | `ArgumentError` |
| Embedding padding index outside vocabulary | `E[8,v=10,i=10]` | `ArgumentError` |
| Nearest upsampling above sample rank 4 | `U[2]` on `(2,2,2,2,2)` | `ArgumentError` |
| Instance normalization on one spatial element | `Nin` on `(3,1)` | `ArgumentError` |

Unknown named arguments and malformed values are detected during argument resolution,
not by `parse` alone. Raw mapped backend strings, such as a GELU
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
| `M` | Merge operators for branching |
| `R` | Recurrent components |

Digits remain ordinary value characters inside bracketed argument lists. Enum codes
for unimplemented reserved families are not fixed by v0.1.

The unallocated component-letter pool is `G`, `H`, `J`, `O`, `Q`, `V`, `W`, `X`,
and `Y`.

Any architecture string valid in v0.1 MUST remain valid, with identical meaning, in
every later NNBOLT version.

### Exclusions

NNBOLT covers the public `torch.nn` layers that can stand alone in `nn.Sequential`
with one tensor in and one tensor out. Containers, parallel wrappers, parameter and
buffer classes, constructor-option classes, and loss modules are outside that layer
domain. Every remaining exclusion has a structural reason:

| Backend family or class | Reason |
|---|---|
| RNN, LSTM, GRU, their cells, `RNNBase`, `RNNCellBase` | Paired output/state cannot flow as one Sequential tensor |
| Attention and Transformer family | Multiple tensor inputs or outputs |
| `MaxUnpool*` | Requires companion pooling indices |
| `Bilinear`, `CosineSimilarity`, `PairwiseDistance` | Requires two input tensors |
| Loss modules, including `AdaptiveLogSoftmaxWithLoss` and `NLLLoss2d` | Outside the layer domain because they require targets |
| `EmbeddingBag` | Requires an offsets tensor |
| `Lazy*` | Redundant because the shape engine supplies inferred sizes |
| `UpsamplingNearest2d`, `UpsamplingBilinear2d` | Deprecated aliases of `Upsample` |
| `CrossMapLRN2d` | Legacy duplicate of `LocalResponseNorm` |

Max-pool `return_indices` is deliberately unavailable because it would change the
single output tensor into the pair required by unpooling.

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
12. `L[d/3]AreL[o]`
13. `L[d*10]AreL[d*0.125]L[o]`

Examples 1 through 11 use rank-1 input width 10 and output width 3. Example 12
uses input width 9 and output width 3; example 13 uses input width 16 and output
width 3. `d` always denotes the original input width, including after an earlier
linear transition.

The golden model examples are:

- `L[o]` with input width 10 and output width 1.
- `L[64]AreL[o]` with input width 10 and output width 1.
- `C[32,k=3,p=1]BAreC[32,k=3,p=1]BArePm[k=2]C[64,k=3,p=1]BArePqa[1]FL[128]AreD[p=0.5]L[o]`
  with input shape `(3, 32, 32)` and output width 10.
- `C[16,k=3]BArePm[k=2]FL[o]` with input shape `(8, 64)` and output width 4.
- `C[8,k=3,p=1]BArePqa[2]FL[o]` with input shape `(2, 8, 8, 8)` and output
  width 3.
- `C[c*2,k=3]Pqa[s1/2:n]FL[o]` with input shape `(3, 16, 20)` and output
  width 2.
- `Pqa[4:2]` with input shape `(3, 16, 20)` and output width 2.
- `C[4,k=3:5]` with input shape `(3, 8, 10)` and output width 2, exercising a
  rectangular kernel.
- `C[4,k=3,p=s]` with input shape `(3, 8, 10)` and output width 2, preserving
  both spatial dimensions through same padding.

The remaining component examples are:

- `T[4,k=3,s=2,p=1,u=1]` on `(2, 5)`.
- `U[2.0]`, `U[2]`, and `U[z=6:7,m=b,a=F]` on `(3, 4, 5)`.
- `Up[2]` on `(8, 4, 5)` and `Uu[2]` on `(2, 8, 10)`.
- `Nla[2]`, `Ngr[1]`, `Nin`, `Nlo[3]`, and `Nrm` on `(4, 5, 6)`; `Bs` on
  `(4, 5, 6)`.
- `E[d,v=20]FL[o]` on integer-index input shape `(5,)`.
- `Agl[d=1]Ath[t=0.0,v=-1.0]Asmi[d=0]` on `(4, 6)` and `Asx` on `(4, 6, 7)`.
- `Da[p=0.2]` on `(4,)` and `Das[p=0.2]` on `(4, 6)`.
- `Pqm[2]` and `Pp[2.0,k=2]` on `(3, 6, 7)`; `Pf[k=2,r=0.5:0.5]`
  on `(3, 6, 8)`.
- `Zz[1:2]`, `Zr[1:1:2:2]`, `Ze[1]`, `Zc[1]`, and `Zf[1,v=-0.5]` on
  `(3, 6, 7)`.
- `S[3]` on `(6, 4)`, `Ku[k=2]` on `(3, 4, 5)`, and
  `Kf[z=4:5,k=2]` on `(12, 12)`.
- `I` on `(3, 4)`, `F[1,2]` on `(2, 3, 4)`, and `Fu[1,2:2]` on `(3, 4)`.
- `C[4,k=3]FL[d/c]` with input shape `(3, 8, 8)` and output width 2, a head
  sized by a symbol-operand expression.
- `Pqa[n]` on `(3, 8)`, a rank-2 keep-code target resolved to its concrete
  size for the 1d adaptive backend.
- `Fu[0,2:2:2:2]` on `(16,)`, four unflatten extents on one dimension.
