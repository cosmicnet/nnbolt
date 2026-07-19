# WO-10d — Component completeness and the executable inventory

Work order 10d of the NNBOLT development series. The work-order process is
described in `docs/work-orders/README.md`; the full sequence is in
`docs/ROADMAP.md`, whose "WO-10 corrections" section is the origin of this work
order: whole Sequential-compatible layer families are absent from the language
with no recorded decision. The rule this work order completes: **every
`torch.nn` layer that operates single-tensor-in/single-tensor-out inside
`nn.Sequential` is expressible, and every exclusion is documented with its
structural reason.** All constructor facts below were verified against the
installed backend (torch 2.13.0); where a fact could not be verified offline,
the task says so explicitly.

Proposed commit type: `feat:`

## New components and enums

Letter/enum/key assignments are proposals; flag disagreement before starting.
Reserved letters `T`, `U`, `N`, `E` become used; `Z`, `S`, `K`, `I` leave the
free pool. Every entry follows the established metadata conventions: value
classes, per-dimension flags, defaults and `default_from`, `supported_ranks`,
maps, and rank-keyed torch names.

| Notation | Backend | Arguments (key = backend) |
|---|---|---|
| `T[n,...]` | ConvTranspose1d/2d/3d (rank 2/3/4) | `k` required, `s`, `p` (**numeric only** — verified: the backend rejects non-zeros padding modes and *silently mangles* string padding into a character tuple, so the notation admits neither `m` nor `p=s`/`p=v` here), `d`, `g`, `b`, plus `u` = output_padding (default 0, per-dimension, `u < max(s, d)` per dimension validated at build) |
| `U[f]` / `U[z=...]` | Upsample (rank ≥ 2 — interpolation needs a spatial axis) | positional scale factor (unsigned decimal, per-dimension) XOR named `z` = size (ints, per-dimension); scale outputs are `floor(in · f)` and every result must stay ≥ 1; `m` = mode codes `n` nearest (default), `l` linear, `b` bilinear, `c` bicubic, `t` trilinear; `a` = align_corners (`T`/`F`) |
| `Up[r]`, `Uu[r]` | PixelShuffle / PixelUnshuffle (rank 3 only) | positional factor |
| `Nla[j]` | LayerNorm | optional positional `j` = trailing sample dims to normalize (default 1; sizes from the running shape); `e` eps, `a` elementwise_affine, `b` bias |
| `Ngr[g]` | GroupNorm | positional groups required (must divide the channel count — build-time validation); channels from the running shape; any rank ≥ 1 (verified); `e`, `a`, `b` bias |
| `Nin` | InstanceNorm1d/2d/3d (rank 2/3/4) | `e`, `m` momentum, `a` affine, `t` track_running_stats, `b` bias |
| `Nlo[s]` | LocalResponseNorm | positional size required; rank ≥ 2 (verified: the backend rejects 2D input); `a` alpha, `b` beta, `k` k |
| `Nrm[j]` | RMSNorm | as `Nla` minus bias; class-level `min_torch` (see task 6) |
| `Bs` | SyncBatchNorm (`B` gains an optional enum) | `B`'s arguments; forward verified working without distributed setup — document that synchronization only occurs under it |
| `E[w,v=...]` | Embedding | positional embedding width (size class — symbols legal); `v` = num_embeddings required; `i` padding_idx, `x` max_norm, `n` norm_type, `q` scale_grad_by_freq, `s` sparse. First-position rule; input is integer token indices (backend-enforced). The grammar states the composition note plainly: `E` output is channels-last, so `E → C` builds but is not the idiomatic temporal convolution — `E → F → head` is the idiomatic v0.1 form |
| `Agl` | GLU | `d` = dim (signed, default −1); shape rule halves that sample dimension; the dimension must be even |
| `Ath[t=...,v=...]` | Threshold | `t` threshold and `v` value required (signed decimals); `i` inplace |
| `Asmi` | Softmin | `d` = dim |
| `Asx` | Softmax2d | no arguments; running rank 3 **only** — verified: on a batched rank-2 sample (a 3D tensor) the backend softmaxes over the *batch* dimension, silently corrupt, so rank 2 is invalid here |
| `Da`, `Das` | AlphaDropout / FeatureAlphaDropout | `p`, `i`; `Das` requires rank ≥ 2 |
| `Pqa`, `Pqm` | AdaptiveAvgPool / AdaptiveMaxPool families | `Pq`'s semantics; **`q` is retired** — the enum splits into avg/max before anything is released |
| `Pp[n,...]` | LPPool1d/2d/3d | positional norm type (unsigned decimal) required; `k` required, `s` (`default_from` kernel), `c` ceil-mode; **no padding — the backend has none** |
| `Pf` | FractionalMaxPool2d/3d — **rank 3/4 only; no 1d exists** | `k` required; exactly one of `t` = output size (per-dimension ints) or `r` = output ratio (unsigned decimals in (0, 1), per-dimension; output is `floor(in · r)`, probe-verified); per dimension, target + kernel must fit the input (`t + k ≤ in + 1`, mirrored from the backend's forward error as a build-time validation) |
| `Zz`, `Zr`, `Ze`, `Zc`, `Zf[...,v=...]` | ZeroPad / ReflectionPad / ReplicationPad / CircularPad / ConstantPad (rank 2/3/4) | enum letters match the conv `m=` mode codes exactly (`z` zeros, `r` reflect, `e` replicate, `c` circular — CircularPad exists and is verified; `f` fill is the constant pad, requiring `v` = fill value, signed decimal); positional padding: scalar, per-dimension (rank values), or per-side (2·rank values) |
| `S[g]` | ChannelShuffle | positional groups; channels must divide evenly; rank ≥ 2 (verified: the backend rejects inputs without a spatial dimension) |
| `Ku[...]` | Unfold (input rank 3 only) | `k` required, `d`, `p`, `s`; shape `(C, H, W) → (C·∏k, L)` with `L` from the sliding-window arithmetic |
| `Kf[z=...,...]` | Fold (input rank 2 only) | `z` = output size (per-dimension) and `k` required; `d`, `p`, `s`; shape `(C·∏k, L) → (C, H, W)`, validated against the arithmetic |
| `I` | Identity | no arguments; shape-preserving |
| `F[a]`, `F[a,b]` | Flatten(start, end) | partial flatten over sample dims `a..b` inclusive (`b` default −1); bare `F` unchanged |
| `Fu[a,...]` | Unflatten (`F` gains an optional enum) | positional dim `a` and per-dimension sizes; the product must equal the original dimension |

## Cross-cutting semantics

1. **Sample-dimension indices** (new grammar definition, stated once): every
   dimension argument uses 0-based sample-dimension indices — dimension 0 is
   the channel/feature axis — with negative values counting from the end. The
   builder applies the batch offset when the backend counts the batch
   dimension. This covers `F`, `Fu`, and `Agl`, and **unifies the existing
   `Asm`/`Alm` `d=` argument** (extended to `Asmi`), which currently passes
   raw backend dims — today `Asm[d=0]` silently softmaxes the batch dimension,
   the same corruption class the `Asx` rank rule excludes. The only
   locked value, `d=-1`, means the same thing under both conventions, so no
   existing test changes; the grammar's `sm`/`lm` rows are updated and a test
   pins `Asm[d=0]` to channel softmax.
2. **Per-side padding order**: notation order is natural dimension order (the
   `s1` pair first), builder reverses to the backend's last-dimension-first
   tuple order. Verified: `ZeroPad2d((1,2,3,4))` pads W by (1,2) and H by
   (3,4).
3. **Transposed-conv arithmetic**:
   `out = (in − 1)·s − 2p + d·(k − 1) + u + 1` per spatial dimension (verified
   against the backend); `u < max(s, d)` per dimension is validated at build
   with a clear error (the backend defers this to forward).
4. **Upsample semantics**: scale and size are mutually exclusive (the backend
   accepts both at construction and fails later — validate at build); mode is
   rank-coupled (`n` any rank; `l` rank 2; `b`/`c` rank 3; `t` rank 4 —
   verified: `linear` rejects 4D input); `a=` is invalid with mode `n`. Scale
   output dimension is `floor(in · f)`.
5. **Reflection padding** requires each pad amount to be smaller than its input
   dimension (backend runtime rule — mirror it at build). `Up` requires
   channels divisible by `r²`; `Uu` requires spatial dims divisible by `r`;
   `S` requires channels divisible by `g`; `Agl` requires an even target
   dimension. All validated with clear errors.
6. **Backend-version honesty**: `Nrm` (RMSNorm) is newer than the torch floor —
   give it class-level `min_torch` with the best-known version and list it in
   the report for owner verification. The norm `bias` arguments (`Nla`, `Ngr`,
   `Nin`) exist at 2.13.0 but their introduction versions are unverifiable
   offline: implement a generic fallback that wraps a constructor `TypeError`
   for an unexpected keyword into `BuildError` ("argument requires a newer
   torch than installed"), so older backends fail clearly without asserted
   version numbers. List these arguments in the report.
7. **`Pf` randomness**: fractional pooling samples pooling regions internally —
   its forward tests must seed (`torch.manual_seed`) per AGENTS.md.
8. **Value classes for the new arguments** (the placement rule is
   metadata-declared, so every argument states its class). Size-class — symbols
   and expressions legal — for positions describing tensor extents: `T` output
   channels, `E`'s embedding width, the `z` size targets of `U` and `Kf`,
   `Fu`'s sizes, and `Pf`'s `t` targets. Literal for everything else: all
   groups arguments (consistent with `C`'s `g`), scale and shuffle factors
   (`U`'s positional, `Up`/`Uu`, `Pf`'s `r` ratios), `Pp`'s norm type, `E`'s
   `v` vocabulary (a data-domain constant, not a tensor extent), and every
   dimension-index or dim-count argument (`F`, `Fu`, `Agl`, `Nla`, `Nlo`).
9. **Params composites and round-trip safety**: the flat encoding's `D{i}`
   emitter currently recognizes only the hardcoded enum prefix `s` —
   generalize it to every registered `D` enum code (`s`, `a`, `as`) so
   `"a,p=0.5"` emits `Da[p=0.5]`; `P{i}` composites handle new pool codes
   generically already. Critically, `to_params` currently has **no whitelist
   of modifier types**: a new component inside a block would be stored under a
   key the emitter silently ignores, and any argumented or enumed `F` would
   have its arguments silently discarded as a boundary flatten — both silent
   data loss. `to_params` MUST accept only the representable modifier set
   (`B`, `A`, `P`, `D`) and a **bare** boundary `F`, raising `ParamsError` for
   every new component letter and for `Fu`/partial `F` (the encoding's
   extension is the out-of-scope follow-up). Round-trip tests cover the new
   codes in both families and the rejection of each unrepresentable case.

## The executable completeness inventory

`tests/test_completeness.py`: walk the public `torch.nn` module classes of the
installed backend and assert every one is exactly one of (a) buildable — its
name appears in the metadata's torch names; (b) excluded — listed in a
machine-readable exclusions table with a structural reason; (c) out of the
layer domain (containers, parallel/distributed wrappers, loss modules,
`Parameter`-like non-layers) by documented classification rules. The test is
**pinned**: it runs against torch 2.13 (skip with a clear reason on other
versions) so backend additions in future torch releases are reviewed
deliberately rather than breaking the suite.

The exclusions table (mirrored in the grammar's appendix, replacing the
reserved-letter rows for `T`, `U`, `N`, `E`):

- Recurrent family (RNN/LSTM/GRU, their Cells, and the `RNNBase`/`RNNCellBase`
  bases) — pair outputs cannot flow through a Sequential pipe.
- Attention/Transformer family — multi-tensor forward signatures.
- `MaxUnpool*` and `return_indices` — require a companion indices tensor.
- `Bilinear`, `CosineSimilarity`, `PairwiseDistance` — two input tensors.
- Loss modules including `AdaptiveLogSoftmaxWithLoss` — require targets.
- `EmbeddingBag` — requires an offsets tensor.
- `Lazy*` modules — redundant: the shape engine supplies every inferred size at
  build time.
- `UpsamplingNearest2d`/`UpsamplingBilinear2d` — deprecated aliases of the
  `U` component's backend (deprecation verified in their docstrings).
- `CrossMapLRN2d` — legacy duplicate of `LocalResponseNorm` (`Nlo`).
- `NLLLoss2d` — a legacy loss whose name escapes the loss-suffix rule; the
  classifier needs it (and any similar stragglers) listed explicitly rather
  than relying on the suffix alone.

## Binding constraints

The repository agent ruleset (`AGENTS.md`, repo root) applies in full: no git
writes; stop and report with a proposed commit message; all four gates pass
before proposing. New and modified functions — including private helpers —
carry full NumPyDoc docstrings. Coverage stays 100. The exception set is
fixed. Seed all randomness. No new dependencies.

## Authorized test revisions

The `Pq` → `Pqa` retirement renames every existing `Pq` usage in tests,
grammar, and params fixtures mechanically (same semantics, new code). The
grammar's "twenty-four activation codes are permanent" sentence is reworded
for additive growth — the freeze means codes are never renamed or removed and
valid strings never change meaning; the table itself grows. The `Asm`/`Alm`
dimension-argument unification (cross-cutting 1) changes no locked assertion.
No other existing assertion changes.

## Tasks

1. Metadata entries per the table; parser support where needed. Two structural
   extensions are expected and authorized: optional enums on `B`, `F`, and `U`
   (each letter valid bare and with a code); and optional *positional*
   arguments — a fixed-argument entry marked optional, absent without error —
   needed by `U` (bare scale) and `Nla`/`Nrm` (`j`, default 1). Report
   anything structural beyond these two.
2. Shape rules: transposed convolution, upsample (scale and size forms),
   pixel shuffle/unshuffle, layer/group/instance/local-response/RMS norms,
   embedding append-dim with the first-position rule, GLU halving, partial
   flatten and unflatten, fold/unfold arithmetic, padding growth, channel
   shuffle, and the divisibility/exclusivity/order validations of the
   cross-cutting section — plus bounds validation for every dimension-index
   and dim-count argument (`F`/`Fu`/`Agl` indices within the sample rank;
   `Nla`/`Nrm` `j` between 1 and the sample rank), each with a clear error.
3. `docs/grammar.md`: new component and enum tables, argument tables, shape
   semantics subsections, the sample-dimension-index definition, per-side
   padding order, invalid-forms rows for every new validation, the revised
   reserved-syntax appendix (only `R`, `M`, parens, and digits remain
   reserved; the free-letter pool shrinks accordingly), worked examples for
   each family, and the machine-mirrored exclusions appendix. Update
   `docs/ROADMAP.md`'s Beyond-v0.1 letter allocations to match (`T`, `U`,
   `N`, `E` leave the reserved list; `I`, `Z`, `S`, `K` leave the free pool).
4. Golden tests per family against hand-written backend modules — structure,
   parameter counts, forward shapes (seeded where stochastic); `Bs` forwards
   without distributed setup (verified above); embedding goldens use integer
   input tensors.
5. The completeness inventory test, pinned, with its classification rules.
   Extend the valid-architecture property strategies where co-generation is
   tractable (`T`, `U`, `Z`, and `N` members in conv stacks; `E`-headed
   linear cases); the stochastic and block-restructuring families (`Pf`,
   `Ku`/`Kf`) are covered by goldens and unit tests only.
6. Backend-version honesty mechanism and report list per cross-cutting item 6.
7. **`AI_USAGE.md`**: append one line for this work order, following the
   AGENTS.md AI-usage-log rules in full.

If any of this contradicts observed behavior, a locked test outside the
authorized revisions, or the backend's actual constructor semantics, STOP and
report instead of improvising.

## Acceptance criteria

- Every layer in the table builds, matches its golden, and lands its arguments
  on the backend module correctly.
- The completeness inventory passes: no public `torch.nn` layer class is
  unaccounted for.
- Every validation in the cross-cutting section raises its documented error.
- `docs/grammar.md` matches the implementation everywhere it speaks.
- All four gates pass; coverage remains 100%.

## Deliverables

A stopped, uncommitted working tree with the implementation, grammar updates,
tests, the `AI_USAGE.md` line, and the updated roadmap status row — plus a
report with the coverage confirmation, the authorized revisions actually made,
the backend-version list from cross-cutting item 6, any conflicts encountered,
and a proposed Conventional Commit message of type `feat:` with the appropriate
`Co-Authored-By` trailer.

## Out of scope

The API rename (planned polish), params-scheme extensions for the new
components beyond what falls out naturally (`A{i}`/`D{i}`/`P{i}` composite
values already carry new enum codes; new block-anchor letters are **not**
introduced here — if params cannot express a new component, note it in the
report for a follow-up decision), and any new dependency.

## On completion

Update this work order's row in `docs/ROADMAP.md` from `pending` to `done`
(include it in the proposed commit).
