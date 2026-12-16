# v13 square: registered confirmation of the walk law on N × N lattices (registration)

Written and committed before any run of this design. Decision P4 of `paper/v13-outline.md` (not in this public snapshot) (approved: full design).
Code `scripts/v13_square.py` (kernel `_sq` = `v13_counter._lat` plus the increment-form MRT `irb` of
`v11_controls._colx`; runner, seeds and records of `v13_counter`). Predictions: `results/v13s_pred.jsonl`, computed and
committed with this registration (addendum commit, before any run); they are frozen from then on.

## Question

Cost (b) of v13: under SR the conserved mean cross-flow of a periodic direction random-walks and displaces the flow,
with Var theta(t) = (k eps_u / 36 N_x N_y)^2 sum_{s≤t} D(s) (t − s + 1)^2 and D the single-step variance of the SR
kick of the total cross-momentum, sampled with no fit. Established on N_x = 1 (T1–T4 of `notes/v13-drift.md`; 37/38
out of sample). On square lattices only BF16 at U = 0.08 exists, for the standard and projected collisions (adversary
block A; the model comparison was not a registered criterion). Does the law, with D sampled on the square state,
predict theta_rms at one decay time on N × N lattices for every collision of the increment class, TRT at Lambda =
1/4, and standard BGK, at a second amplitude and in FP16?

## Design

Shear wave u_x = U sin(2 pi y / N) on N × N periodic nodes, D2Q9, shifted int36 storage, every operation rounded by
SR; fp64 companion from the same dithered state; 1 decay time; theta = phase of the Fourier coefficient of u_x of
(SR vs companion), as in the A block (`v13_counter.work`). Seed salt `sq13` (independent of every earlier run).

| cell | format | N × N | omega | chi | U | replicas |
|---|---|---|---|---|---|---|
| a | BF16 | 38 × 38 | 1.9499 (chi 0.03) | 0.03 | 0.02 | 32 |
| b | BF16 | 38 × 38 | 1.9499 | 0.03 | 0.08 | 32 |
| c | BF16 | 24 × 24 | 1.9797 (chi 0.03) | 0.03 | 0.08 | 32 |
| d | BF16 | 66 × 66 | 1.9496 (chi 0.01) | 0.01 | 0.08 | 16 |
| e | FP16 | 66 × 66 | 1.9496 | 0.08 | 0.08 | 16 |

Collisions at every cell: std/bgk (population BGK), proj/bgk (projected increment), irb/bgk (increment-form MRT:
relax, divide by the norms, apply M^T), std/l4 (population TRT at Lambda = 1/4). 20 runs.

Predictions: per run, D sampled at 0, 0.1, 0.2, 0.4, 0.6, 0.8, 1 decay times on the fp64 trajectory of the same square
lattice from the exact initial state, each state rounded to the format by SR, 256 single SR steps of that collision
against one fp64 step, variance of the total J_y kick (eps_u^2); linear interpolation in decay time; theta_pred =
sqrt(Var theta(T)), T = ceil(1 / (nu k^2)). Also recorded: the store floor sum_nodes sum_i c_iy^2 ulp(G_i)^2 / 6 and
the theta it implies (theta_floor).

Deviation from the P4 text, decided before this registration: 16 replicas (not 32) at the two 66 × 66 cells, to keep
the core-hour estimate times 3 under the cap (sampling error of theta_rms ≈ 18 % with 16 replicas, ≈ 13 % with 32).

## Criteria (theta_rms measured at one decay time over replicas, ratio r = measured / predicted)

- **S1 (law, increment class and TRT).** For each of proj/bgk, irb/bgk, std/l4: r in [1/1.5, 1.5] at ≥ 4 of the 5
  cells. Pass if all three collisions pass.
- **S2 (standard BGK, against its own D).** Expected r in [1.0, 1.6] (on N_x = 1 the walk of std over a run is 1.7×
  its single-step rate in variance, i.e. r ≈ 1.3). Reported; it passes if r in [1/1.5, 1.6] at ≥ 4 of 5 cells.
- **S3 (floor).** For proj/bgk and irb/bgk, D(t) / floor(t) in [0.6, 1.6] at ≥ 80 % of the 35 snapshots each
  (single steps; the floor statement of K15 on squares).
- **S4 (amplitude and format scaling, from the predictions only, no fit).** theta_pred(b) / theta_pred(a) within 25 %
  of 4 (U ratio) for proj/bgk and irb/bgk; theta_pred(e) / theta_pred(d) within 25 % of 1/8 (eps ratio) for the same.
  (A check that the sampled D follows eps^2 U^2 on squares as on N_x = 1.)
- **F (falsifier).** If, for any non-standard collision, r lies outside [1/2, 2] at ≥ 3 of the 5 cells, the law is
  falsified on square lattices for that collision.

Pooled numbers reported whatever the verdict: geometric mean and range of r per collision; displacement Y_rms =
theta_rms N / 2 pi (lattice spacings per decay time); rms error over the wave amplitude sqrt(E / E_sig); E_ph / E;
mean and spread of beta_mod; theta_walk (integrated mean flow) against theta.

## What I write in each case

- **S1 passes (and F does not fire).** Cost (b) in the main text with the square-lattice numbers of this design
  (and block A) in the abstract and III C; K16 becomes "registered on square lattices: BF16 at two amplitudes, FP16 at
  one, four collisions".
- **S1 fails without F.** The law is stated as established on N_x = 1; square lattices "measured": two sentences
  with the ranges of r and of theta_rms; the abstract keeps no square numbers.
- **F fires for any collision.** As the previous case, and the collision(s) named as not described by the law on
  square lattices; I stop and report before writing (it changes the conclusion).
- S2 / S3 / S4 change only the wording of the standard-BGK factor, the floor sentence and the scaling sentence.

## Cost and how it is run

Rates measured in block A on the shared host (SR + companion, per node-step-replica): std 2.3 µs, proj 3.0 µs; irb
assumed 3.6 µs (its single-step cost is about 1.2× proj in `_colx`); FP16 taken at the BF16 rate. Estimate
(`v13_square.py estimate`): 14.0 core-h for the runs; the predictions took 0.08 h on 8 workers; times 3: ≈ 42 — the cap is 40
measured core-hours: if the measured total reaches 40 before the 66 × 66 cells finish, the unfinished runs are
reported as not run (no criterion is re-defined). Order: selftest and smoke (13 × 13, 8 replicas) → predictions
(committed, pushed) → runs, largest first. Host B, CPU only, private tsp queue, one job at a time, `nice -n 19`,
8 workers (4 if the total load exceeds 16).

## Addendum (before any run): checks and the frozen predictions

- `selftest` on the shared host: `_sq` is bit-identical to `v13_counter._lat` on a 5 × 12 lattice (std, proj; BGK,
  Lambda = 1/4; SR, RNE, RZ) and to `v11_controls._colx` coll 4 (irb) on N_x = 1 (BGK and Lambda = 1/4; SR, RNE, RZ;
  FP16, BF16); in fp64, irb equals std to 3e-15 over 500 steps on 6 × 16; the irb companion keeps total J_y to 2e-15.
- Smoke (13 × 13, chi 0.1, 8 replicas, salt `sq13`, not part of the design): theta_rms / theta_pred = 1.36 (std),
  1.63 (proj), 1.03 (irb), 1.00 (std/l4); with 8 replicas the sampling error of theta_rms is ≈ 25 %.
- Predictions `results/v13s_pred.jsonl` (20 rows, one per run; D at seven snapshots, 256 draws each), frozen with
  this commit: theta_pred ranges 0.0073–0.33 rad.
