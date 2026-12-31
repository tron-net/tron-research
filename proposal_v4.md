# Slate v4: predicting with a sparse planar field

The experiment asks whether a *shared* set of features can learn quickly while
only a few sites transmit per ID. In v3 most weights belong to competing law
pages. At 64 roughly balanced routes, a page sees only ~32 of 2,048 examples
per update. In v4 the feature maps are shared across all examples, and a site
at 25% occupancy can emit on ~512. This is an opportunity for more frequent
credit assignment, not a bound on sample efficiency.

## One plane

Let `D` be residual width, `N=rows·cols` the number of sites, `C` the
channels per site, `H=NC`, `L` depth. Proxy: `512, 4×8, 64, 2048, 9`;
tiny: `32, 2×2, 4, 16, 2`. In each independent plane:

```
u = rms(x)
v[t] = u[t] + B A u[t−1]                 (rank 8 proxy, 13 tiny)
(z, o, d) = W v[t]                        (three N×C fields)
s[i] = a[i]ᵀ z[i] + b[i]                 (charge)
f[i] = c[i]ᵀ o[i] + e[i]                 (conductance logit)
I = top k sites by s, optionally reject s ≤ threshold
p[i] = 1[i∈I] sigmoid(s[i])
g[i] = p[i] sigmoid(f[i])
```

The current token participates; the previous input is zero on reset. Selection
is per row, never across time. At ties use stable index order. Hard membership
is piecewise constant; gradients train the winning amplitudes, not the index.
Threshold mode is capped at k and can be silent. A silent row emits zero but
can still read history. The two maps for score and strength are learned
independently. Only selected blocks send, including their self path:

```
q[i] = tanh(z[i])
J[j] = p[j] q[j] + Σ_{i: j adjacent to i} h(i,j) g[i] q[i]
r = sigmoid(d)
M[t] = (1−r) M[t−1] + r J
x' = x + O (silu(o) ⊙ (J + prior(M))) / √L
```

Adjacent means one cardinal step, zero outside the rectangle. **Diffuse**
(default) uses `h=1/4`, a local low-pass contribution alongside the direct
path. **Transport** uses `+1/4` east/south and `−1/4` west/north: a signed
spatial difference cancels uniform interior input, retaining boundaries.
**Dual** uses diffuse edges but adds a second trace with `r/64`, averaging the
two prior reads. This trades state and bandwidth for longer credit paths.
**Event** replaces the clock rate by `r J²/(J²+.01)` componentwise. A
silent channel retains its value exactly until the next impulse or reset:
the attenuation of an earlier write is the product of the intervening
`1−rate` values, not a function of the number of silent steps. This can also
retain stale evidence. The .1 half-response amplitude is a hypothesis. With
incoming adjoints `dk, da` for keep and add, zero `dk` on resets, set
`drate=J da−dk`, then `dd=drate rate (1−r)` and
`dJ=da rate + drate r .02 J/(J²+.01)²`. The fused clock kernel uses these
relations; ordinary diffusion omits the second dJ term and uses `rate=r`. The
dense read gate and `O` map the resulting field into the next plane, whose
projection can recruit entirely different coordinates. No token-pair scores,
attention or expert-page lookup. Removing the lateral contribution tests
whether geometry adds anything beyond a bank of independent recurrent sites.

By induction over planes and time, `v`, selection and `J` use at most IDs
through t. Both scans are compositions of affine maps `(a,b)` acting as
`am+b`; later after earlier gives `(a₂a₁,a₂b₁+b₂)`. Zero the multiplier
**and** mask the prior read at a document start. This cuts both data and
gradient paths; a lagged input also cannot cross it. Stream tiles retain only
detached terminal traces and final `u` per plane. Each component of J is
bounded by 2, hence so is a zero-initialized trace by convexity. This is
not a bound on the residual or its Jacobian.

Use the learned v3 readout between final RMS and the tied dictionary. Keep
the optional verified literal successor mixture with the same document-scoped
addresses and bounded tape; no semantic table. A new independent stream starts
empty. The tape offers exact evidence for repeats beyond a short window; it
cannot resolve arbitrary paraphrases or survive every collision. Long decays
alone dilute rare events. A 256K stream is an execution target, not a recall
claim.

## Predictive field objective

For target `y[t]` (the next ID), optimize mean next-token NLL `L0` in nats.
Give the final plane's routing field a separate predictive task. Define
`b(y)=y mod N`, `P=softmax(s)`. In the chain rule for label entropy,
`H(Y|X)=H(b(Y)|X)+H(Y|b(Y),X)`. A categorical code for the first part has
expected length equal to its entropy plus a conditional KL. This motivates
an auxiliary code on the **actual routing scores**, with no new decoder:

* `next`: mean `−log P[b(y[t])]`. A shorter path from next-ID error to the
  decision about which nodes send. Congruence classes are cheap, not semantic.
* `ahead`: mean `−log P[b(y[t+1])]` for adjacent labels in the same document
  and tile only, zero for no pairs. Sharing P deliberately asks for features
  useful over two steps. Its unconstrained optimum together with `next` is a
  mixture of the two conditional marginals; it can hurt sharp prediction.
* `balance`: `N Σ_i (mean_t P_i − 1/N)²`, the chi-square divergence of
  marginal soft demand from uniform. This penalizes monopolies without
  demanding high entropy on each example. Inspect actual hard occupancy too.
* `budget`: mean over rows of `(mean_i sigmoid(s_i−threshold) − k/N)²`,
  a quadratic relaxation of a firing-rate constraint. It does not price
  actual GPU time. For exact top-k it regularizes margins, not the hard count.

These are labels or batch statistics **only in the loss**, never in logits,
state updates or inference. `L=L0+Σ stopgrad(w_j) L_j`. CE alone, one term,
fixed coefficients and adaptive weighting are separate experiments. For each
enabled term measure `g_j=∂L_j/∂s` and `g0=∂L0/∂s` on this pack, logging norms,
cosines, conflict signs, raw terms, effective weights and contributions.
Allocate a fraction `β` of the LM gradient norm across terms with nonnegative
prior shares `a_j`. Adaptive mode uses

```
w_j = 1[g0·g_j > 0] min(a_j, β a_j ||g0|| / ((Σ a) (||g_j||+ε)))
```

Set zero for no active terms. Fixed mode uses `a_j` directly. In the measured
coordinates, triangle inequality bounds adaptive interference in norm by
`β||g0||`, and first-order CE descent along the joint negative gradient is
at least that from CE alone. This is **local to the routing tensor**. A shared
parameter Jacobian, Adam preconditioning, hard route changes and finite steps
invalidate a global guarantee. Check actual parameter conflicts separately on
the tiny fixture. Reject the extra objective if held-out BPB does not improve
over CE alone at matched cost, including the gradient measurements.

## Cost and falsifiers

Per plane parameters `4DH + 2D·rank + 2H + 2N`; add `VD+D²` and `D+1`
for the optional copy gate. For bounded tile T and S traces, per ID work is
`O(L(DH+D·rank+N log N+kC+SH)+DV+D²)` plus `O(log T)` for the optional
sorted tape transactions. Transmission uses fixed `[T,k]` source indexes
and contiguous C-lane blocks, not a dense adjacency. For each emitting edge
`w q`, upstream δ contributes `wδ` to q and `δ·q` to w. Accumulate
overlapping destinations in FP32. Dense feature generation, output and scan
remain; k/N is **not** the fraction of total FLOPs. Even a rejected candidate
occupies a slot in the capped implementation.

Stream state costs `4L(SH+D)` bytes plus optional `24·slots+2·ring+120`
bytes and counters. Training saves `O(T[L(SH+D+kC)+V])` floats plus weights,
optimizer and bounded lookup scratch. Reuse tiles and discard outputs for
linear work in stream length and bounded live state. Backpropagation stops
between tiles. Finite precision can change near-tied routing choices.

### One backward pass

The default prior caps in order are `.12, .04, .02, .02`, with `β=.2`:
60% of the norm allowance to immediate prediction, 20% to lookahead, 10%
each to utilization and rate. These are tunable hypotheses, not fitted
constants. The explicit scalar API computes a partial CE reverse pass to s.
The screen avoids repeating it. Since the only path from parameters to each
auxiliary is through s, compute its small local derivative first. In the
ordinary backward pass intercept the CE adjoint `m g0` at s, divide by
microbatch fraction m to compute detached weights, and return
`m(g0 + Σ w_j g_j)` once. The chain rule gives the same parameter gradient,
including paths that bypass s. The CPU tests compare all parameters to the
scalar oracle; the GPU preflight checks the optimized path separately.

Why might this beat attention? On predictable local transitions a one-ID lag
and sparse impulses give direct short gradient paths. A repeated long suffix
can select a successor without paying for interactions with every intervening
position. If these paths substitute for pairwise mixing, fixed compute buys
more examples. If context depends on multiple arbitrary distant bindings,
compression can lose the deciding evidence. Measure all of:

1. Matched training FLOPs and total parameters vs a validation-tuned transformer;
   failure to match held-out BPB stops scaling. Compare equal-token runs separately.
2. Disable edges, disable tape, vary k and grid, compare diffusion to signed
   transport and dual timescales. A gain only with copying is not evidence for
   planar reasoning. Require ≥1% relative BPB reduction from the edges for
   a geometry claim, replicated across seeds.
3. Compare hard occupancy, gradient conflicts, BPB and wall time to CE-only.
   Lower auxiliary loss without better held-out predictions is a failed intervention.
4. Require recall under edits, interference and reset controls before claiming
   effective context; report throughput and peak memory even for negative results.

Relevant comparisons: [selective scans](https://arxiv.org/abs/2312.00752),
[multi-token prediction](https://arxiv.org/abs/2404.19737),
[conflicting gradients](https://arxiv.org/abs/2001.06782) and
[copying limits](https://arxiv.org/abs/2402.01032). These motivate controls;
none establishes a Slate result.
