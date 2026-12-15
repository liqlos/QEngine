# NOBUILD-CALIB: temperature scaling of the drafter (closed before a build)

2026-12-14, tree `/home/aleksei/Projects/homelab/ai/qengine`. Verdict: **do not build it.** Draft calibration (arXiv 2611.33111, "up to ~10%
acceptance length at almost no cost") changes the draft *distribution*; our drafter draws nothing, it takes an argmax,
and our verify is an exact-match greedy accept. A positive temperature is a strictly monotone map of the logits, so it
preserves the order and the drafted token with it: the mechanism has nothing to act on here. No `src/` change was kept
(the branch I had staged - `FLASH_DRF_T`, plus a calibrated top-K draw - was reverted; §5).

## 1. Why it is a no-op for a greedy pick

- The draft token is the argmax of the draft head's logits, on every path. `k_argmax_conf_final` (`flash_kernels.cuh:7192`, the `[qfn-mtp-conf]` head): `if (v > best || (v == best && i < idx))
  { best = v; idx = i; }` ... `tokens[mi] = idx == INT_MAX ? 0 : idx;` - the token *is* `argmax_i l_i`.
- Per card `k_argmax_conf_local` (`:7149`); without the confidence head, `argmax_local` (`ops.cuh:584`) then
  `argmax_final`: the same max, lowest index on a tie. The batched chain reuses that `head()` (`flash_batch.cuh:761`).
- Verify: `k_accept` (`flash_kernels.cuh:7125`), `while (a < k && vtok[a + 1] == otok[a] && otok[a] != EOS ...) a++;` -
  exact match, so a draft only proposes and every emitted token is the target's own argmax.

For T > 0, `softmax(z/T)_i` is a strictly monotone function of `z_i`: the ranking, the argmax and its tie index are
unchanged (`l_i/T` vs `l_j/T` keeps the sign of `l_i - l_j`), so **the drafted token cannot change**, and by the
exact-match verify neither can the text. A scale can only matter where the logits are turned into a *draw* - which is
exactly the paper's setting (its method section: "we do rejection sampling ... we accept the token if p(x_t) >= q(x_t),
otherwise we reject it with probability 1 - p/q and resample"), not ours.

The one thing in our engine a scale does move is not the pick but the *confidence gate*: `p(top-1)` of the same logits
decides how many drafts the MTP chain keeps (`k_conf0`/`k_conf_upd`, KMIN 3 / TAU 0.60 / KMAX 5). That is a draft-count
effect (rows verified per step), not draft quality, and the gate already sits at its measured optimum (`flash.cu:3705`).

## 2. The paper's own numbers

For a parallel/block drafter with confidence-based verification scheduling the gain is nil: the prior-art pass read
**+0.10% accepted length for a DFlash drafter and 0% for DSpark (Table 2)**, and the paper's ~+10% headline is EAGLE-3
on GPT-OSS-120B (Table 1: +10.6% accepted length, +9.9% throughput). Table 1 in the HTML I could read also lists
DFlash +9.3% and DSpark +9.5% *under rejection sampling with scheduling* - i.e. the two ingredients we do not have. The
part of that setup that a temperature can move is the scheduling, not the drafted token, which is the same conclusion.

## 3. What would make it meaningful

- **A sampling drafter**: draw the draft from `softmax(z/T)` over the top-k (or top-p step) instead of taking the
  argmax. Only then does T choose *which* token is drafted, and only then can calibration change acceptance.
- **A sampled verify**: under rejection sampling the accept probability is `min(1, p(x)/q(x))`, so a sharper `q` (the
  paper's underconfidence finding, T < 1) raises acceptance directly. A greedy exact-match verify maximises acceptance
  at the modal draft, so a draw can only lower the expected accepted length (`sum_i prod_{j<=i} a_j` is monotone in
  each per-position accept probability). Both halves have to change together; the drafter alone is not enough.
- **A confidence-scheduled verify** (the paper's DFlash/DSpark setup): calibrate `q = p(top-1)` and let it pick the
  draft count. That is the gate we already have, and it is tuned.

## 4. The one diagnostic worth keeping: the top-1 gap

Keep `l1 - l2` of the draft head's logits (the two largest, before any scaling), dumped per row under an env prefix
like the existing `FLASH_MTPCONF` dump (`Worker::mtpconf_rec`). `k_argmax_conf_local` already computes `l1` and
`sum exp(l - l1)` per row, so the gap costs one extra max and no plumbing. Read offline as `p(gap < 0.5 nats)` and as
the accept rate by gap bin. It answers, before any build, the question this note closes: the population of rows where a
sampled draft could differ from the argmax at all (small gap = flat top = room for a `q != argmax`), and later it picks
K for a top-k drafter. Zero cost when unset.

## 5. Status

`src/flash/flash_kernels.cuh` is back to HEAD (`git checkout`, my two hunks only; `flash_batch.cuh` had already lost my
four-line note to a concurrent edit and keeps its neighbours' changes untouched). Nothing was built or run (GPU
forbidden); the four-way `nvcc` compile gate I had started was killed. Nothing else in the tree.
