# Why action S coarsens D and action B coarsens D_B: material for review

Branch `exp/ls16-bases-review`, from main c0b60fa. The note is unchanged. This file holds the
derivation, the measurements, a proposed paragraph and the points a reviewer should attack.
The review decides whether the paragraph goes into Sec. `ls16comp` of `results.tex`.

Every number comes from `data/ls16_bases_20261230.tsv`, one row per solve, 74 rows. The column
`program` is the commit on `exp/basis-cause`, whose diagnostic switches stay out of main. The CUDA
kernels in `cuda_bridge/` are those of main.

## Outcome of the first review (2026-12-30)

The proposed paragraph is withdrawn. The reviewer's numbers were checked against the logs.

- Coarse D converges in action B on all four configurations once the Pauli-Villars factor has its own
  space {t}. Steps for 502, 602, 702, v2 with n = 16:

  | quark space | operator | PV space | steps |
  |---|---|---|---|
  | {s} | D | {t} | 48, 49, 51, 64 |
  | {B5 s} | D_B | {t} | 47, 51, 49, 57 |
  | {s, t} | D | {t} | 35, 84, 38, 69 |
  | {s, t} | D | the same {s, t} | 26, 48, above 120, above 120 |
  | {B5 s, t} | D_B | the same {B5 s, t} | 27, 34, 35, 33 |

  So coarse D fails in action B only together with one space for both factors.
- The term P^dag D_B z is an identity and nearly cancels the first term (0.1211 against 0.1213 for
  sigma = 0.0021). It is no error of the coarse operator and proves no cause.
- 702 in action B is slow, 1.6e-17 after 120 steps and still falling. It is no stall.
- The smoother is mixed into the comparison of the four corners. Action S with the 12 steps used for
  B does not converge in 120 steps (v2 3.3e-4, 702 3.3e-8, 602 7.1e-15). M5 = 1.8 with stout links
  takes 25 steps with 12 smoother steps and stops at 3.9e-4 with 8.
- All runs used RUTTICE_FROM_Q=0.1, a diagnostic switch. Without it {s, t} with D and PV {t} on v2
  goes from 69 steps to above 120.

- The term and the ratio kappa do not decide convergence. In action B on v2, {s, t} with D and PV {t}
  converges in 69 steps with kappa 1348 and a largest second term / sigma of 116. The shared run
  that does not converge has 1027 and 77.

What stays is the observation that one space {B5 s, t} with D_B converges in the eight cases.
The sections below are kept as they were reviewed.

## Setting

24^4, m = 0.001, 4^4 blocks, three levels, one right-hand side, GCR(2) to 1e-18, stopped at 120
steps. S has M5 = 1.0 and three stout steps, B has M5 = 1.8 and bare links. The configurations are
502, 602, 702 and v2. n is the number of test vectors. The setup solves its coarse systems to 1e-4,
which needs the branch `exp/setup-tolerance` and is also outside main.

D_B = D B5^-1 with B5 = b - cY. s and t are the two lifts of the note.

## Measurement 1: one method converges in both actions at L_s = 16

Steps / solve time in seconds, for 502, 602, 702, v2:

| action | coarse space | operator | n | steps | solve | setup |
|---|---|---|---|---|---|---|
| S | {s, t} for both factors (the note) | D | 16 | 19, 21, 25, 19 | 7.4, 8.8, 10.9, 7.9 | 183-195 |
| S | {B5 s, t} for both factors | D_B | 16 | 27, 28, 36, 25 | 10.4, 11.1, 14.4, 9.8 | 183-189 |
| B | B5 s and t split (the note) | D_B | 20 | 22, 28, 32, 30 | 10.8, 14.0, 16.3, 15.6 | 214-222 |
| B | B5 s and t split | D_B | 16 | 47, 51, 49, 57 | 22.5, 24.4, 23.6, 27.8 | 169-171 |
| B | {B5 s, t} for both factors | D_B | 16 | 27, 34, 35, 33 | 13.6, 16.8, 18.0, 16.6 | 199-201 |
| B | {s, t} for both factors | D | 16 | 26, 48, stall, stall | | 203-209 |

The space {B5 s, t} with D_B converges in all eight cases. The two methods of the note solve faster,
each in its action.

## Measurement 2: the same test vectors, only the last coarse space changed

Setup with {s, t} and D. Steps, or |r|^2 after 120 steps:

| coarse space | operator | B v2 | B 702 | S 702 |
|---|---|---|---|---|
| {s, t} | D | 2.9e-12 | 2.2e-17 | 25 |
| {B5 s, t} | D | 4.3e-17 | 9.7e-15 | 26 |
| {s, t} | D_B | 103 | 84 | 1.9e-12 |
| {B5 s, t} | D_B | 39 | 45 | 1.6e-5 |

The S 702 stall with D_B goes away (36 steps) when the setup uses D_B too. The other three
configurations of S converge even with the mixed setup (38, 32, 29 steps).

## Derivation: what coarsening D adds

P has orthonormal columns, w is a unit coarse vector. Split B5 P w into its part in range P and the
rest,

    B5 P w = P a + z,   a = P^dag B5 P w,   P^dag z = 0.

With D = D_B B5,

    D_c w = P^dag D P w = P^dag D_B P a + P^dag D_B z.

The first term is the coarse D_B applied to a. The second term exists only when D is coarsened. For a
low singular direction, |D_c w| = sigma, and the second term matters once it is comparable to sigma.

## Measurement 3: the 32 lowest coarse singular directions

kappa is the largest |D_q P w| / |D_c w| over the span of these directions, with D_q the coarsened
operator. It is close to xi_max of the note but is not the same number, because the note takes each
singular vector alone. "Image" is the smallest |D_q P w| of the 32 directions.

| case | operator | steps | kappa | image | second term / sigma above 20 |
|---|---|---|---|---|---|
| S 702, L_s 8 | D | 17 | 90 | 0.05 | 4 of 32 |
| S 702, L_s 16 | D | 25 | 178 | 0.04 | 3 |
| B 702, L_s 8 | D | 16 | 95 | 0.18 | 0 |
| B 502, L_s 16 | D | 26 | 482 | 0.66 | 9 |
| B 602, L_s 16 | D | 48 | 451 | 0.63 | 10 |
| B 702, L_s 16 | D | stall | 834 | 0.81 | 13 |
| B v2, L_s 16 | D | stall | 1027 | 1.02 | |
| B 702, L_s 16 | D_B | 45 | 378 | 0.35 | no second term |
| B v2, L_s 16 | D_B | 39 | 479 | 0.47 | no second term |
| M5 1.0 bare, v2, L_s 16 | D / D_B | 23 / 31 | 38 / 44 | 0.22 / 0.10 | |
| M5 1.8 smeared, v2, L_s 16 | D / D_B | 25 / 29 | 118 / 89 | 0.56 / 0.35 | |
| S v2, L_s 16 | D / D_B | 19 / 29 | 116 / 131 | 0.03 / 0.02 | |

## Proposed paragraph (withdrawn)

> Coarsening D_B on a single space, spanned by the lifts B5 s and t, converges in both actions at
> L_s = 16 on 24^4, in 25-36 iterations on all four configurations. Action S permits D in place of
> D_B, which takes 19-25 iterations. In action B the coarse D stalls on two of the four
> configurations. There we keep D_B and give each factor its own space, which halves the coarse
> dimension per test vector and leaves room for n = 20; the solve then takes 22-32 iterations.
> Coarsening D adds the term P^dag D_B z to the coarse operator. The two stalls have a largest ratio
> of 834 and 1027, and every converging solve we measured stays below 500.

## What is refuted

- The missing left low modes Gamma5 B5 s as the cause. Adding B5 s to the quark space with D stalls
  in all three cases (8.6e-7, 2.8e-6, 2.1e-11), and the control without it converges (108, 69, 27).
- Inexact coarse solves as the reason of the mixed S 702 stall: solving to 1e-4 and 1e-6 stalls too.
- "The low coarse directions are all spurious, therefore the solve stalls": 502 and 602 have no true
  low mode among the 32 and converge.
- kappa ordering the iteration counts: 502 (26 steps) has a larger kappa than 602 (48 steps).

## Points to attack

1. The bound 500 / 800 was read off after the data. It needs configurations it was not made from.
2. Is the second term the cause? In measurement 2, D to D_B removes the term and the stall, but the
   prolongation changes from P to B5^-1 P at the same time.
3. |D_q P w| uses D in one case and D_B in the other. B5 has singular values in [1, 2], so kappa of
   the two operators compares only up to such a factor.
4. No derivation says why the term grows only for M5 = 1.8 together with bare links.
5. One seed, one volume, one mass. The four corners are one configuration (v2), and action S there
   uses the smoother with 8 steps where the other three use 12.
6. For S 702 with the mixed setup, the true residual is 1e5 larger than the one GCR carries (1e12 with
   4^3 x 2 blocks). The other solves of the data checked differ by less than 30. Unexplained.
7. Does the paragraph agree with the November numbers in Table `ls16comp`, which used other settings
   of the bootstrap?
