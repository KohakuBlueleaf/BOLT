# The light-cell contract: what a cell must answer, and what that costs

The study behind this document is `reference/cell_contract/`. Its checks (section 4) run with the package in
`reference/`; the study's README says which program gives which number and how long it takes.

Each statement carries one of four marks:

- **[P]**: proved here, under the assumptions stated;
- **[D]**: derived, not checked by a script;
- **[C]**: checked by a script (the check is named);
- **[G]**: a guess.

Symbols follow `formulation.md` (MATH below): a cell c with region C_c and boundary Γ_c. In-rays x_c and out-rays y_c
live on the boundary, with the flux measure ν. The cell's operator is M_c with source s_c, from (RESP) and (SRC). The
hand-over is H, and the global equation is y = M H y + s, from (CELL).

## 1. The problem and the answer

**The problem.** Today a cell exists only as a binned linear map on its faces, y_c = M_c x_c + s_c. Its table is built
by tracing lines inside the cell and keeping only bin aggregates.

Everything the renderer traces goes through one acceleration structure over all triangles: camera rays, read-out
lines, shadow segments, its path tracer. These rays hit the cells' contents directly. Four things follow:

1. A stored cell cannot answer "this ray enters; which rays leave".
2. The global algorithm sees every cell's content.
3. "With every cell traced, Pluma is path tracing" has no mechanism behind it.
4. A cell without triangles (a formula surface, a medium, a learned operator) is invisible to the camera and to the
   shadow rays. The solve still uses its operator, so the two halves of the renderer describe different scenes.

So, as defined so far, the cell is not modelled for the traced solution. That is a defect of the
definition, not of an implementation.

**The answer.**

1. **A cell has one operator, and every form is a way to access it.** The operator is the exact transport kernel
   k_c(r' ← r) between the cell's boundary rays. The ray form evaluates that kernel pointwise. The field form is its bin
   projection, F_c = P_h M_c P_h. Integrating the ray form gives the field form; nothing recovers the ray form from the
   field form, because the structure inside a bin is gone [P]. So the ray form is the cell's obligation, and the field
   form is a cache of it.
2. **The recommended contract (K4, corrected).** A light cell answers queries on boundary rays only:
   - `trace(ray)` returns the ray's sharp branches (finitely many weighted out-rays) and any emission met on them, or an
     **opaque handle** where a branch meets a smoothing event;
   - on a handle, `sample` gives one continuation, `connect` aims toward an external point (for next-event estimation),
     and `read` gives the smoothed radiance from the cell's field state;
   - `transmit` returns the straight branch (for shadow rays);
   - an emitting cell also gives emitter samples.

   A cell may also hold a field form on its face bins. That field form carries **only light already smoothed at least
   once**, through the cell's **full** operator. The label "smoothed yet" **travels with the light** across boundaries;
   it never belongs to the cell.

   The global algorithm does three things: it carries rays between boundaries (the hand-over is the identity), it solves
   the field on the bins, and it asks cells. It never touches a cell's content. The drawing made by `reference/cell_contract/figs.py` shows it.
3. **It holds.**
   - The partition by the smoothing event is exact, complete and free of double counting [P]; in exact linear algebra it
     reproduces the solution to 3e-16 [C, iv-b].
   - With every cell traced it is path tracing with next-event estimation and the classical specular rule, term by term
     in expectation [D]. The traced picture equals the reference path tracer within noise, in total (+0.14 % ± 0.16 %)
     and per path class, with **0** content accesses outside cell code [C, i].
   - A hybrid, where some cells are only a table, equals the reference wherever the camera does not look through a
     stored cell. Where it does, the error is that cell's bin blur, and it shrinks as the bins refine [C, ii].
   - **The field mode runs end to end in 3D** [C, v]. Every cell's field form is the bin average of its own ray form,
     the source comes from `deposit`, the solve is on the bins, and classes ≥ 2 are read through the handles:
     - classes 0 and 1 are untouched;
     - the picture is within 0.2 % of the reference at 4 × 16, 16 × 64 and 64 × 256;
     - classes ≥ 2 carry a smooth bias at bin scale, 0.3-0.6 % of the mean pixel, with a correlation length of 1.2-3.1
       px;
     - the one large per-class term (class ≥ 3, -1.3 % at every level) is a leak of the bin-uniform field through the
       1 mm gap behind the walls; with the gap at 1 µm it is within 0.15 %.
   - **One cell can drop to plain path tracing while the rest stay field** [C, vi]. The other cells' field forms hash
     bit-identical, and only that cell's own answer changes. The traced cell must still give the field around it its
     exit light: `deposit` and its in-field pushed through its own walk.
   - **The traced estimator is the reference estimator path by path** [C, vii]. With matched random numbers the classes
     agree to about 3e-5.
4. **(a) How many ways are there to define the contract?** The candidates differ only in which access to the one kernel
   the cell owes:

   | candidate | what the cell owes | verdict |
   |---|---|---|
   | K1 | pointwise rows (the ray form) | holds |
   | K5 | bin integrals (the field form) | fails |
   | K3 | its factorisation into first events (a "ray contact interface") | exact, but fails the contract's requirements |
   | K2 | rows and integrals side by side | fails without a partition; with one it is K4 |
   | K4 | rows and integrals, partitioned by the smoothing event | holds; recommended |

   - **K4 is K1 plus a field cache and the label.**
   - **K3 is exact but exposes every event to the global algorithm**: point, normal and material, 6.1 event records per
     path in the toy [C]. It cannot hold a cell that has an operator but no events (a table, a learned or closed-form
     model), and it gives no field form. **It is the right interface one level down: between overlapping contents inside
     one cell.**
   - **K5 alone loses** the structure inside a bin, the camera inside a cell and next-event estimation. Its traced limit
     is a walk on bins, not path tracing.
   - **K2 without a partition** carries sharp light in bins or counts it twice. With the partition it is K4.
5. **(b) Can the field form and the ray form be integrated?** Yes, exactly. The integration is a **partition of paths**,
   not one merged representation:
   - there is one kernel and there are two carriers;
   - the carrier switches once, at the first smoothing event, from rays to the field (sharp to smooth, one way);
   - the field then carries the smoothed light through every cell, sharp cells and empty space included.

   The two forms are consistent when the field form is the bin projection of the ray form. Today's patch tables are not
   that projection: under light from above they are about 3 % off for a diffuse box and about 70 % off for the light
   through a glass sphere, at any line density [C, iii]. The consistent form, built from each cell's own ray form,
   runs the field mode end to end [C, v]; the figure made by `reference/cell_contract/figs_field.py` shows it.

## 2. The candidates

### 2.0 Common definitions and the three facts every candidate is judged by

**Kernel.** For a cell c, (M_c x)(r') = ∫ k_c(r', r) x(r) dν(r) over in-rays r, plus s_c(r') [P, MATH Prop. 1]. The
kernel k_c is a non-negative measure. It has atoms: free passage, and the mirror and glass branches.

**Reciprocity.** Assume (A1), and use basic radiance L/n² inside dielectrics. Then the path weight is symmetric under
reversal, so k_c(r', r) = k_c(r̄, r̄'), where r̄ is the reversed ray [P]. Hence a backward query (from the camera) and a
forward query (from a lamp) are one query on reversed rays. A contract needs only one ray query.

**Events.** An event inside a cell is either sharp or smoothing:

- **sharp**: the response is a finite set of branches (a mirror, a smooth dielectric, unscattered passage through a
  medium, free passage);
- **smoothing**: the response is a continuous lobe (a diffuse or rough surface, scattering in a medium).

The label belongs to a BSDF *component*, so a material may be split, for example into a clear-coat delta plus a diffuse
base. Each cell chooses its own classification.

Split the kernel by the number j of smoothing events inside the piece of path:

  k_c = k_c^S + Σ_{j≥1} k_c^(j),    s_c = s_c^S + Σ_j s_c^(j).

Write M^R = Σ_j M^(j), and so s^R = Σ_j s^(j).

**Fact 1: two carriers [P].** The system

  y⁰ = M^S H y⁰ + s^S,      u = M H u + M^R H y⁰ + s^R

has a unique solution, and y⁰ + u = y*, the solution of (CELL). Here y⁰ is carried by the paths with no smoothing
event, and u by the paths with at least one.

*Proof.*
- **Sum.** Adding the two equations gives y⁰ + u = M H (y⁰ + u) + s. Uniqueness of (CELL) (MATH Thm 3a) gives
  y⁰ + u = y*.
- **Existence.** Since 0 ≤ M^S ≤ M entrywise, the Neumann series of M^S H is dominated by that of M H and converges; the
  same holds for u.
- **Meaning.** Give each smoothing event the variable λ, so M(λ) = M^S + Σ λ^j M^(j). The regrouping of MATH Thm 3(b)
  holds term by term, so the class-k part of y(λ) = (I - M(λ)H)^{-1} s(λ) is its λ^k coefficient. Then y⁰ = y(0) is
  class 0, and u = y(1) - y(0) is the sum of the classes ≥ 1.
- **One class per path.** Each path has exactly one count of smoothing events, so it lies in exactly one class (MATH
  6.4, FACT). ∎

The coupling is lower triangular: sharp light feeds the field through the source M^R H y⁰, and never the other way.

**Fact 2: the label belongs to the light, not the cell [P].** Try instead the per-cell rule: "a path piece goes to the
field if it met a smoothing event inside this cell".

Light smoothed in cell c' that crosses cell c along a sharp-only piece then has no carrier, or two:

- **(A) No carrier.** Let F_c carry only M^R_c. The field then obeys v = M^R H (y⁰ + v) + s^R. Every path whose piece
  between two consecutive smoothing events crosses a sharp-only piece of some cell is lost. **Empty space is a sharp
  cell** (its operator is free passage, M^S), so this loses almost all of class ≥ 2.
- **(B) Two carriers.** Let F_c carry the full M_c, and let the read at a sharp cell also follow the ray through it. Then
  M^S H u is counted twice.

In a traced renderer the same mistake reads as follows: reset the label at every boundary, and every next-event
estimate whose shadow ray crosses a boundary is counted twice.

[C, iv-b: (A) -27.9 %, (B) +64.5 % of the pixel; iv-a: break 1 counts +57.5 % of the picture twice, predicted +57.2 %.]

**Fact 3: one label per event, and every class owned [P].**
- **One label.** If an event is sharp in the ray form but smoothing in the field form, the sharp light through it is
  carried twice [C, iv-b: +71 %].
- **Every class owned.** Each class needs an evaluator:
  - class 0: camera chains that end on an emitter;
  - class 1: the first smoothing event reading sharp in-light. That takes next-event estimation for straight segments
    plus a chain through sharp branches for the rest (caustics), or deposits from the lamp end;
  - class ≥ 2: the field.

  Without the chain, caustics through glass, water and the mirror have no owner [C, iv-a: break 2, -4.0 % of the
  picture, predicted -3.6 %].

**What "contents invisible" means and how it is checked.** The global algorithm makes no intersection test with a
cell's content, and reads no point, normal or material from it.

In the reference implementation (`bolt.guard`), every primitive test and every material read calls a guard. The guard counts the access as *outside*
unless the code running is the owning cell's own code (`with enter(key)`). A renderer satisfies the contract when it
finishes with 0 outside accesses [C, i].

**The global algorithm** knows the cell boundaries, the adjacency, the camera, and which cells emit. It carries every ray
with a weight and a label (smoothed events so far, and sharp events since the last smoothed one). The hand-over is the
identity on rays (MATH (HAND)): a crossing only continues the ray with its weight unchanged.

### 2.1 K0: today's renderer (the baseline, not a contract)

**(1) Definition.**
- A cell gives a field form (its table of lattice lines with internal patches and the material matrix B).
- The renderer traces everything through one global structure over all triangles. The read-out reads the field form at
  the global hit points.
- Nothing is hidden.

**(2) Exactness.**
- The solve is exact up to the field's representation error (MATH 8) [D]. The reads use exact global visibility.
- "Fully traced" exists as a separate global path tracer, not as a composition of cells. A hybrid with a sampled cell
  has no mechanism.
- A cell whose content is not in the global structure (formula, medium, table) is solved by its operator but missed by
  every ray: the camera sees through it as if empty, and shadow rays ignore it. That inconsistency has no bound [D].

**(3) Kinds of cell.**
- Mesh, mirror, glass: yes, as global triangles.
- Formula surface, medium: only by making them global primitives, so they stop being cells.
- Stored-matrix-only: no (no rays can see it).
- Nested: not defined.

**(4) Counts.**
- Build: a global BVH, O(T log T), plus L_c line tests a cell (L_c = n_dir A_⊥/δ²; 98,304 in the toy, at 1.1·10⁶ tests
  under the BVH model).
- Solve application: nnz + N_p(2D)² multiply-adds (6.1·10⁵ for the open box).
- Pixel read: one global camera ray plus K_r gather lines through the global structure (about 4.4·10³ operations at
  K_r = 256).
- Traced path: n_seg tests against the global structure (328 brute-force tests a path in the toy, against all 30
  primitives).
- Memory: T + BVH plus the table.

**(5) Where it fails.** It is not a contract: cells cannot be specialised without the global tracer learning about them.

### 2.2 K1: the ray form is primary

**(1) Definition.** A cell answers one query,
`walk(r) → (EXIT: out-ray r_out, weight w; or DEAD) + emission e`.

The walk is the cell's **whole** interior path:
- finitely many weighted branches at sharp events (a sampled branch, or a split);
- one sampled continuation at a smoothing event, with weight f cos / p;
- emission collected along the way.

The inputs are a boundary in-ray, or a ray starting inside the cell (a camera). The weights are in radiance throughput.
Emitting cells also give emitter samples (MATH Q4).

The global algorithm only hands EXIT rays to the neighbour. The field form, if wanted, is derived by the system: push
N_e ν-uniform rays per in-entry through `walk` and bin where they leave. The estimate converges to P_h M_c P_h.

**(2) Exactness.**
- **Fully traced.** The composition is MATH's estimator (PTEST), which is path tracing with BSDF sampling only. The
  boundaries multiply the weight by 1, and E[score] = Σ_m ⟨ψ, K^m L_e⟩ term by term (MATH Prop. 4) [D].
  [C, i: K1 against the reference, +0.28 % ± 0.40 %, outside accesses 0.]
- **No cross-cell next-event estimation.** A walk inside cell c cannot aim at an emitter in another cell without a
  callback, so K1 is unbiased but noisy for small lamps. Its L1 noise is 7.8 % against K4's 2.8 % at equal samples [C,
  i].
- **Camera inside a cell.** Supported: `walk` accepts an interior origin [C, i: camera inside the fog cell].
- **Read of a point inside a cell in stored mode.** The camera ray's walk leaves the cell, and the binned in-field is
  read there. That is one sample of the "read faces" quadrature (MATH 5), unbiased with respect to the binned field and
  noisy [D].
- **Hybrid.** Traced cells walk; stored cells answer by row sampling (MATH (HYB)) [C, ii].
- **The field form derived from walks is a Monte Carlo table.** At N_e = 2048 rays an entry, its own L1 noise is about
  2 % under smooth in-fields (12.6·10⁶ walks a cell) [C, iii]. Sharp light carried in that table is binned, so K1 needs
  the label of K4 to keep sharp light out of the field.

**(3) Kinds of cell.**

| kind | under K1 |
|---|---|
| mesh | yes (cell-local BVH) |
| mirror | yes (one branch) |
| glass sphere | yes (branch tree) |
| rough | yes (sampled lobe) |
| formula water | yes (root finding) |
| fog | yes (free flight) |
| stored-matrix-only | only by row sampling, which is K5 inside K1 |
| nested | merge into one cell, or a composite cell running an inner world |

**(4) Counts.**
- Build: a cell-local BVH, O(T_c log T_c). A field form costs n_b N_e walks × 1.29 segments (1.85·10⁸ tests at the
  BVH model; it has no patch factorisation, so it is dense, n_b² = 3.8·10⁷ entries).
- Pixel read in stored mode: K_r samples × (walk + 1 table read).
- Traced path: 57 brute-force tests and 8.7 hand-overs a path [C, i].

**(5) Where it fails.**
- It has no low-noise field form for scattering cells: walks give a Monte Carlo table, and the cell does not expose
  internal unknowns.
- It has no next-event estimation.
- It has no way to read a point inside a stored cell from its internal state.

These are costs, not losses of exactness. K1 plus "one bit per returned ray (smoothed inside?)" plus a handle is K4.

### 2.3 K2: two forms side by side

**(1) Definition.**
- The cell gives a field form F_c (applied by the solve) and K1's `walk`.
- Consistency, F_c = P_h M_c P_h, is a condition to check.
- The solve uses F_c; reads, the camera end and the lamp end use `walk`.

**(2) Exactness.** Without a rule saying which form carries which paths, there are two cases [D, from Facts 1-2]:

- **(a) The solve carries all light, including the lamp's.** Sharp light (class 0, class 1 and the caustics) is then
  binned. Through the glass sphere the patch table is about 70 % off in the exit distribution [C, iii], so caustics and
  views through glass inherit an O(1) representation error.
- **(b) The reads also evaluate those classes by rays.** They are then counted twice (break B / C type) unless the
  binned share is subtracted. The old page did exactly this: E = W(S - S_dir) + D_land. That fixes class 1 and is
  K4's partition for one class.

So K2 is exact only with the partition, and with it K2 is K4. The consistency condition is **not** needed for the
composition to be exact once every class has one carrier. It bounds the error instead, through MATH's (HYB) perturbation
estimate, and check (iii) measures it.

**(3)-(4) Kinds and counts.** As K4.

**(5) Where it fails.** Read literally, side by side without a partition, it either blurs or double-counts sharp light.

### 2.4 K3: first-event interface (a "ray contact interface")

**(1) Definition.** A cell answers
`first(r, t_max) → EXIT(point on the face, face) | EVENT(point p, normal n, material record, emission L_e, medium flag)`.
For a medium, the event is a sampled collision.

The global algorithm does the scattering itself: it samples the BSDF it was handed. It also does the next-event
estimates: it computes cos·G from p and n, and runs shadow tests by `first` calls with t_max.

**(2) Exactness.**
- **Fully traced.** This is path tracing exactly: the same estimator as a global tracer, with the traversal split into
  per-cell intersectors (a two-level structure) [D]. [C, i: +0.42 % ± 0.27 %.]

  > **Correction.** An earlier version of the K3 shadow walk advanced a ray twice in one pass. The fix is in
  > `bolt.world._shadow_k3`; K3 was at +1.55 % before it.
- **Hybrid.** A stored cell has no events, so a hybrid needs a different query for it.
- **Field form.** The cell offers none. The global algorithm must build one by tracing lines with its own scattering
  code, so the "operator" is the global's, not the cell's.
- **Camera inside a cell.** Supported.

**(3) Kinds of cell.**
- Supported: mesh, mirror, glass, rough, formula water (an event at the root), fog (sampled collisions), and procedural
  rain (sampled collisions with drops).
- **Not supported:** a stored or learned operator, or any cell modelled by its operator rather than by its events. It
  must invent events, which is "modelling the whole interface".
- **Nested or overlapping: natural.** The nearest event over the overlapping contents is the composed first event. That
  is why K3 is the right **internal** interface when a medium and an object share a cell.

**(4) Counts.**
- Build: a cell-local BVH. A field form costs L_c × E[events] × (c_x(T_c) + 1 global BSDF sample).
- Traced path: 95.6 brute-force tests and 28 `first` calls a path (one per crossing and per event) [C, i].

**(5) Where it fails. Contents are visible.** The global algorithm read 9.6·10⁶ event records (6.1 a path) in check
(i) [C]. Operator-only cells are impossible, and no field form exists. Exact, but not a light-cell contract.

### 2.5 K4: integrated by the smoothing event (recommended, corrected)

**The per-cell version and why it is corrected.** A first statement of K4 had the field carry "light that has met a smoothing vertex
inside the cell". That is the per-cell label, and Fact 2 shows it is wrong. With it, smoothed light crossing empty space
or a mirror between two smoothing events has no carrier (-27.9 % in iv-b), or two (+64.5 %). The corrected K4 uses the
**global** label.

**(1) Definition.** All queries take rays on the cell's boundary, or an interior origin where marked. Weights are
radiance throughput. h is an opaque integer, valid until the next global step.

| query | answer |
|---|---|
| `trace(r)` (interior origin allowed) | `EXIT(r_out, t, n_sharp)`, or `HANDLE(h, t, n_sharp)`, or `EMIT(t·L_e)`, or `DEAD`: the ray followed along sharp branches only (finitely many; a deterministic list, or one sampled with weight branch/probability) |
| `sample(h)` | as `trace`, for one continuation drawn from the smoothing event's lobe, weight f cos / p |
| `connect(h, q)` | for an external point q (an emitter sample): the weight f cos_p / ∣p − q∣² times the visibility and transmittance inside c, and `EXIT` toward q, or `DONE` (q is inside c), or `BLOCKED` |
| `read(h)` | the radiance the smoothing event sends back along the ray, carried by smoothed light: from the cell's field in-light u and its internal state (MATH (READ), restricted to u) |
| `transmit(r)` | the straight branch only: its transmittance to the exit, or 0 (shadow rays) |
| `emitter_sample(n)`, `emit_toward(q, d)`, `receive(r, q)` | emitting cells: sample points with a density; radiance × cos/p_A toward d; occlusion inside the emitting cell (MATH Q4) |
| `apply(u_in)`, `deposit(r, t)` | optional field form F_c on the face bins, for **smoothed light only**, through the cell's full M_c; `deposit` puts the out-light caused by never-smoothed light that reaches its first smoothing event inside c into the field's source |

The global algorithm:
- carries every ray with its weight and the label (ς = smoothing events so far, σ = sharp events since the last one);
- at a handle, does next-event estimation through `connect`, `transmit` and `receive`;
- counts an `EMIT` iff ς = 0 or σ ≥ 1;
- solves u = F H u + b on the bins, with b from `deposit` (lamp-end particles, or each cell's own connections) plus the
  cells' own smoothed emission.

What crosses the boundary: rays with weight and label, field values on bins, and emitter sample points q. Never
surfaces, normals, materials or the cell's events.

**(2) Exactness.**
- **The solve** is Fact 1: exact for continuous fields [P], and with binned fields exact up to the field's
  representation and quadrature errors (MATH (ERR)). Run end to end in 3D [C, v]:
  - classes 0 and 1 are unchanged;
  - classes ≥ 2 have a smooth bin-scale bias of 0.3-0.6 % of the mean pixel;
  - a refinement-independent leak where content lies closer to a cell face than one bin (-1.3 % of class ≥ 3 in the
    room);
  - at fine bins, the build's own Monte Carlo noise.
- **Class 0** is evaluated by rays [D]: exact for deterministic branch lists, unbiased for sampled ones.
- **Class 1** is evaluated by the first smoothing event's next-event estimate plus the chain through sharp branches
  [D]: unbiased.
- **Classes ≥ 2** carry the field's error. The representation error of u is a question of the read-out, outside this document.
- **Camera read of a point inside a cell.** The camera ray reaches the boundary; `trace` follows sharp branches to the
  first smoothing event; `read(h)` returns L^{≥1}(p, v), plus next-event estimation for class 1. This is MATH (READ)
  and (CAM) with the class split [D]. The cell answers; the global algorithm never sees p.
- **Camera inside a cell.** `trace` with an interior origin [C, i: the camera sits in the fog cell].
- **Lamp end.** Emitter cells give samples and emission atoms. The field's source is the deposit of never-smoothed light
  at first smoothing events, by gathering (`connect`) or by particles (`trace` forward, then `deposit`, using
  reciprocity) [D].
- **Fully traced limit.** Replace every field form by `sample(h)`. The result is path tracing with next-event estimation
  at smoothing events, sampling or splitting at sharp events, the classical rule "count an emitter iff no smoothing
  event yet, or at least one sharp event since the last", and boundaries that multiply the weight by 1.
  E[class-k score] = Λ_k, term by term [D]. Checked [C, i, iv-a]:
  - total +0.14 % ± 0.16 % over 3 × 2048 spp against 22,528 reference spp;
  - per class: +0.27 ± 0.38 %, +0.02 ± 0.16 %, -0.21 ± 0.15 %, +0.25 ± 0.14 %. The largest difference of a reference
    run from REF_a is 1.9 standard errors (class 0). K4's three runs spread by 0.53 % in class 3, against about 0.21 %
    expected from their errors; one of them (seed 909) is +0.76 %, 3.1 standard errors;
  - one pixel at 3·10⁵ samples per renderer agrees in every class to 0.5 %;
  - with matched random numbers, every class agrees to about 3e-5 [C, vii];
  - 0 outside accesses.
- **Hybrid.** Two forms, both covered:
  - **walk-based:** traced cells by `sample`, stored cells by row sampling of their table. E = path tracing on the world
    where M_c is replaced by its table for stored cells (MATH (HYB)) [C, ii].
  - **solve-based:** stored cells use their table in the solve; a traced cell's field form comes from rays pushed
    through `trace` on demand. That is a deterministic quadrature, equal to the table to 1.1e-15 (an earlier
    operator-swap study, M2 against M1) [C, earlier study].
- **Mixed field mode: one cell traced, the others field** [D, C vi]. A traced cell answers its own handles by `sample`;
  paths continue into the field cells and are read there. **What it must still provide to the field around it:**
  1. `deposit`: its share of the source, i.e. the never-smoothed light first smoothed inside it, binned at its own
     exit;
  2. its exit field from its in-field, P_h M_T (H u), at every solve iteration. It can compute this by pushing the
     in-field through its own walk, with no stored form (`Field.push`: equal to the stored product to 1.8e-15, at
     116 pushes = 4.6·10⁷ walks against 3.9·10⁵ once);
  3. nothing for the reads of other cells: they read their own in-field, which holds T's exit light.

  It no longer needs `read`.
- **Light leaving a traced cell re-enters the field at ITS exit** [D].
  - The label travels with the light (Fact 2), so T's smoothed exit light has ς ≥ 1. It is part of u on every
    boundary it crosses from T's exit on.
  - The cells it then crosses carry it through their F0 (free passage, sharp branches), and the reads that look
    toward T read it there.
  - Deferring the deposit to the next smoothing event elsewhere is exact only if every one of those consumers carries
    that light as rays instead; that would make the field around T traced too.
  - Checked [C, vi]: under the deferral, u_N + r = u holds to 7e-13 (nothing created or lost), but the field misses
    r = 18.0 % of the smoothed boundary flux, and the picture loses 5.6 % (15.3 % of classes ≥ 2).

**(3) Kinds of cell.**

| kind | `trace` | handle (`sample` / `connect` / `read`) | field form |
|---|---|---|---|
| diffuse mesh | cell-local BVH; free passage or a handle at the first hit | cosine lobe; NEE; read from patches or faces | its own patch table [C, iii: about 3 % representation error under top light] |
| flat mirror | one branch | none | P_h M P_h by the lattice through its branch (deterministic) [C, iii: the patch table is 5-17 % off] |
| glass sphere | branch tree (reflection / refraction / internal), weights F, 1 - F | none | P_h M P_h by the lattice through its branches [C, iii: the patch table is about 70 % off under top light] |
| rough object | wide lobe: a handle; narrow lobe: labelled sharp, one sampled branch | GGX sample / evaluation | dense B block (rank 3-60 measured earlier); mid roughness is unsolved (representation, not contract) |
| formula water (no triangles) | root finding on the height field; two branches; the basin floor gives a handle [C, i] | as diffuse | P_h M P_h by the lattice; "operator modelling" may give it in closed form |
| fog (medium) | unscattered branch with weight T = e^{-σ_t ℓ}; a scattering point on the segment gives a handle [C, i] | phase sample; NEE with transmittance | smooth, as diffuse |
| stored-matrix-only (a full member: the table is its operator) | declares its whole response smoothing at entry | `sample` = row sampling; `read` = its table (bin-constant) or its model (continuous in r'); **no** `connect` (shadow rays through it count as blocked; the chain carries that light); **no** interior origin | itself |
| nested / overlapping | merge into one cell (the fog cell holding a cube) [C, i], or a composite cell running an inner world (closure under composition [D]); overlap needs the contents' first-event interface (K3) inside the cell | | Schur complement of the inner field forms [D] |

A statistical cell (rain) answers rays by sampling a configuration ξ. Two cases [D]:
- a fresh ξ at every crossing: the walk then computes (I - M̄H)^{-1}s, the mean-operator solution, which is not the mean
  image;
- a fixed procedural ξ: exact for that configuration.

Which one "consistent" means is open (section 5).

**(4) Counts.**
- Build: a cell-local BVH plus the field form.
  - Scattering cell: its patch table, L_c line tests (1.1·10⁶ at the BVH model).
  - Sharp cell: P_h M P_h by the lattice through its branches (L_c × branches, deterministic).
  - **The consistent form for any cell**, the bin average of its own ray form [C, v]: 393,216 walks a cell
    (1024 / 64 / 4 rays an entry at 4 × 16 / 16 × 64 / 64 × 256). For the open box that is 2.0 segments a walk,
    8·10⁵ segments, 1.0·10⁷ brute-force tests, or about 9·10⁶ tests at the BVH model: about 8× its patch table's line
    tests.
    - It has no representation floor of its own; the patch table's floor is 3-70 % [C, iii].
    - It carries Monte Carlo noise that grows as the rays an entry fall: 0.08 / 0.22 / 0.77 % of the mean pixel in the
      picture at the three levels.
- Field-mode frame [C, v, counts]:
  - source: 2²¹ particles, 3.9·10⁷ tests;
  - solve: 1.5·10⁸ / 1.3·10⁹ / 2.2·10⁹ multiply-adds;
  - a path: 33.6 brute-force tests, 0.97 reads, 1.6 next-event estimates; K4 traced takes 75.6 tests and the
    reference 328.
- Solve application: as K0 (6.1·10⁵ for the open box).
- Pixel read: n_x hand-overs (2.8 cells crossed per camera ray, measured), plus c_x(T_c), plus one `read` row, plus one
  next-event estimate.
  - The read row of a floor point reads 238 face entries; 139 of them hold 90 % of the weight, 202 hold 99 % [C,
    counts].
  - In all, about 270 operations, against about 4.4·10³ for a 256-line gather.
- Traced path: 75.6 brute-force tests, 6.9 hand-overs and 7.1 shadow hand-overs a path [C, i].
- Memory: Σ(T_c + BVH_c) plus the field form.

**(5) Where it fails.**
- **Mid roughness.** A lobe narrower than a bin but wider than a ray is either a field with an O(1) representation
  error, or a sampled branch with high variance. This is a representation gap, not a contract gap.
- **Next-event estimation needs an external point to cross.** The emitter sample q enters the vertex's cell; the vertex
  stays hidden.
- **A cell that is only a table is a full member of the contract** (decided). The table defines its own
  operator: a kernel constant inside each bin. Its ray form is row sampling. What it cannot do is look sharp (it is
  blurred at bin scale when looked at or through) or hold a camera inside, and next-event estimation does not pass
  through it.
- **Statistical cells** need the sense of consistency fixed.
- **Content closer to a cell face than one bin** [C, v]. The bin-uniform field puts light where the content leaves none,
  for example behind a wall 1 mm inside a face, and it leaks: 0.24 % of the field's flux a cell pass. This error does
  not fall with refinement; it falls only when a bin boundary lies on the content (with a 1 µm gap the class ≥ 3
  deficit goes from -1.3 % to within 0.15 %). This is a representation gap, not a contract gap.
- **A consistent build at fine bins needs rays in proportion to the entries.** At 64 × 256 with four rays an entry, the
  build's own noise (0.77 % of the mean pixel) exceeds the field's bias.

### 2.6 K5: the field form is primary; the ray form samples the field

**(1) Definition.** A cell gives only F_c (a table on its face bins, N samples or a sparse matrix a row). The ray form
comes from the table:
1. find the out-entry o of the arriving ray;
2. pick an in-entry i from row o (probability ∝ W[o, i], weight Σ_i W[o, i]);
3. continue with a ray drawn ν-uniformly inside entry i.

There is no interior query, no handle and no straight branch.

**(2) What it loses.** Each crossing of a stored cell replaces k_c by P_h k_c P_h [P: averaging over the out-bin and the
in-bin is exactly the two projections]. Concretely:
- **(i) All structure inside a bin.** A reflection in a mirror, a view through glass or empty space, and a contact
  shadow are blurred to one position bin (h/√P) times one direction bin (2π/D). The correlation of the exact exit with
  the exact entry inside a bin is also lost.
- **(ii) The camera inside the cell.** The table has no interior.
- **(iii) Next-event estimation through or inside the cell.**
- **(iv) Its traced limit.** It is a Markov chain on bins and converges to path tracing only as the bins refine, in L¹,
  never pointwise at a discontinuity (MATH 8.3 iii).
- **What survives:** the energy (column sums), linearity, positivity, passivity.

Error class: representation of the operator, propagated by MATH (HYB). [C, ii] (table below):

| stored cells | pixels | (P, D) = (4, 16) | (16, 64) | (64, 256) | (256, 1024) |
|---|---|---|---|---|---|
| A: four cells beside the camera, looked through | 389 px crossed | +7.07 % (L1 23.8 %) | +3.07 % (L1 18.9 %) | +0.36 % (L1 13.8 %) | -0.51 % (L1 11.1 %) |
| | 379 px not crossed | -0.18 % | +0.06 % | +0.02 % | -0.52 % |
| B: open-box cell, seen directly | 63 px crossed | -3.05 % (L1 11.2 %) | -1.57 % (L1 9.8 %) | +1.22 % (L1 9.2 %) | +1.13 % (L1 8.5 %) |
| | 705 px not crossed | -0.15 % | -0.03 % | -0.54 % | +0.10 % |

The noise-only L1 of the crossed pixels is 10.8 %, 9.6 %, 8.7 % and 8.0 % at the four levels for set A, and 8.5 %, 8.7 %,
8.3 % and 8.4 % for set B (set B's crossed pixels reach the noise floor by (256, 1024)). The spread of these
comparisons is about ± 0.3 % (null runs).

**(3) Kinds of cell.** Any kind can be stored. A stored mirror, glass sphere or empty cell cannot be looked at or
through. A stored medium cannot hold the camera.

**(4) Counts.**
- Build: whatever generator made the table.
- Solve application: nnz, or n_b² dense once its patches are eliminated (3.8·10⁷ for P = 16, D = 64).
- Pixel read: one table read (bin-constant).
- Traced path: 1 bin lookup + 1 row sample + 1 ray in a bin a crossing.
- Memory: the table (dense 3.8·10⁷ entries a cell; sparse with patches 6.7·10⁴).

**(5) Where it fails.** As a contract on its own it fails generality: no camera inside, no sharp view. As a cell **inside
K4** it is a full member (decided): the table is its operator, a kernel constant inside each bin, and
its ray form is row sampling.

## 3. Comparison

| | exactness | what a cell must provide | kinds it admits | build (one cell) | solve application | pixel read | traced path | contents invisible | reduces to path tracing |
|---|---|---|---|---|---|---|---|---|---|
| K0 | solve: field error; reads: exact geometry; cells without triangles inconsistent | a table; triangles in the global structure | mesh, mirror, glass | global BVH + L_c tests (1.1e6) | nnz + N_p(2D)² (6.1e5) | global ray + K_r gather lines (4.4e3) | n_seg global tests (328 measured) | no | no mechanism |
| K1 | traced: exact (path tracing, BSDF sampling only) [C]; stored: Monte Carlo table, sharp light binned | `walk` | all but stored-only (that is K5 inside K1) | BVH_c; field form by n_b N_e walks (1.85e8), dense | n_b² (3.8e7) | K_r walk samples (4.7e3) | 57 tests | yes [C: 0] | yes, without NEE |
| K2 | exact only with a partition (then = K4); otherwise sharp light binned or double-counted | table + `walk` + consistency | as K4 | as K4 | as K4 | as K4 | as K4 | yes | via K1 |
| K3 | traced: exact [C]; no field form of its own | `first` (event records) | mesh, analytic, formula, medium, procedural; **not** operator-only cells | BVH_c; field form by the global (1.6e6) | as K0 | as K0 (4.4e3) | 95.6 tests, 28 calls | **no**: 6.1 event records a path read by global code [C] | yes, exactly |
| K4 | exact partition [P, C]; traced: the reference estimator path by path [C, vii]; field mode: classes ≥ 2 at 0.3-0.6 % bin-scale bias [C, v]; hybrid: the stored cells' error [C] | `trace`, `sample`, `connect`, `read`, `transmit`, (Q4), optional field form (`apply`, `deposit`) | all; a table-only cell is a full member (its operator is the table, its ray form row sampling; it cannot look sharp or hold a camera); any cell may drop to traced [C, vi] | BVH_c + field form (1.1e6 patch table, or the consistent form: 3.9e5 walks, ≈9e6 BVH-model tests) | nnz × 3 a sweep; 115 sweeps (1.3e9 at 16 × 64) | measured field mode: 33.6 tests + 0.97 reads + 1.6 NEE a path; model: n_x + c_x + 1 read row (238 entries) + NEE (≈270) | 75.6 tests, 6.9 + 7.1 hand-overs | yes [C: 0] | yes, term by term, with NEE [C, vii] |
| K5 | P_h k P_h at every crossing; no camera inside; no NEE | a table | any (blurred) | its generator's | n_b² dense (3.8e7) or nnz | 1 table read (bin-constant) | ≈3 operations a crossing | yes | only as the bins refine |

The counts are those of the toy (P = 16, D = 64, h = 0.5 m, δ = 3.125 cm, the open-box cell). "Tests" are brute-force
ray-primitive tests; the BVH model is c_x(T) = 2 log₂T + 4. The formulas are in section 2; `counts.py` evaluates them for the toy (its program is not in
this repository: it needs the patch tables of check (iii)).

Reading the table:
- **Pixel read.** The candidates differ most here. K4's field-mode read is one row of about 240 entries, against a
  gather of K_r lines through a global structure.
- **Traced path.** The counts are close; cells only replace one traversal by a two-level one.
- **Build.** The cost a cell pays for its field form depends on its kind:
  - a scattering cell's own patch table is cheap but carries internal representation error;
  - a sharp cell's field form must be the lattice through its branches;
  - a field form derived by walks (K1) is about 170× dearer and noisy.

## 4. The checks

Environment: Python with numpy and torch and the package in `reference/`; see `reference/cell_contract/README.md`.

**The scene.** The toy room (`bolt.toy_room`): 1.5 × 1.0 × 1.5 m, 3 × 2 × 3 cells of 0.5 m, 32 × 24 pixels. Its cells hold:
- a triangle-mesh open box;
- a two-sided mirror;
- a glass sphere;
- a height-field water basin (a formula, no triangles);
- a fog cell holding a cube;
- the camera inside a fog cell;
- an area lamp.

**The reference.** `bolt.path_tracer` is a global path tracer: one primitive list, next-event estimation, the classical
specular rule, and per-class tallies. The contract renderers are `bolt.world` (global side) and `bolt.cells` (cell
side). A run writes its records to the study's `records/` folder.

**Check 0: the reference itself** [C]:
- against an independent path tracer of an earlier package, on the scene without water and fog: +0.09 % ± 0.31 %
  (that tracer and this part of the check are not in this repository);
- with against without next-event estimation (`check_ref.py`; full room, 4096 / 8192 spp), six independent pairs:
  mean +0.08 % ± 0.12 % (the error of the mean from the pairs' own spread). The pairs give -0.11, +0.01, +0.44, -0.12,
  -0.18 and +0.46 %; their standard deviation, 0.29 %, matches the 0.26 % each pair quotes. Classes 0, 1, 2 and ≥ 3:
  +0.30 ± 0.34 %, -0.12 ± 0.14 %, +0.09 ± 0.17 % and -0.07 ± 0.12 %, every class within one standard error. A single
  pair is one draw from this spread: the first run of this check gave -0.61 % at 2048 / 4096 spp.
- the error itself (`check_error.py`): over 24 independent seeds of the reference at 256 spp, the empirical standard
  deviation of the picture total is 1.03 (with next-event estimation) and 0.95 (without) times the standard error one
  run quotes, inside the range 0.71 to 1.29 that 24 seeds allow.

**Check (i): the fully traced limit** (`check_i_traced.py 2048`, about 6 minutes; `check_i_k4repeat.py`,
`check_i_null.py` and `check_i_pool.py` for the statistics) [C]. Every cell answers rays and the global algorithm touches
no content.

| renderer | total against REF_a | content accesses outside cells |
|---|---|---|
| K4 | -0.21 ± 0.27 %; repeats +0.35 ± 0.27 % and +0.04 ± 0.27 %; pooled +0.14 ± 0.16 % | **0** |
| K1 | +0.28 ± 0.40 % | **0** |
| K3 | +0.42 ± 0.27 % | **9.6e6** (by design: event records) |
| REF_b (null) | -0.11 ± 0.27 % | n/a |

- **Null spread.** Six more reference runs against REF_a have an empirical standard deviation of the total of 0.23 %;
  each comparison quotes 0.27 %, of which REF_a's own part is common to all six, so their spread should be about
  0.24 %. For class 0 it is 0.64 % against 0.59 %. When first recorded, the quoted errors were 0.16 % and 0.38 %:
  they summed the errors of a pixel's three channels as if the channels were independent, although they come from
  the same paths, and so were too small by a factor of about 1.7. That, and not a heavy tail of the estimators, was
  the gap between the spread and the quoted error.
- **Pooled per-class K4** (6144 spp) against the pooled reference (22,528 spp): +0.27 ± 0.38 %, +0.02 ± 0.16 %,
  -0.21 ± 0.15 % and +0.25 ± 0.14 % for classes 0, 1, 2 and ≥ 3.
- **One pixel** (looking through the fog-and-cube cell at the floor) at 3·10⁵ samples gives, for classes 1, 2 and 3:

  | renderer | class 1 | class 2 | class 3 |
  |---|---|---|---|
  | REF | 0.3227 | 0.1722 | 0.2432 |
  | K4 | 0.3221 | 0.1718 | 0.2443 |
  | K3 | 0.3222 | 0.1714 | 0.2427 |

  Each class's standard error is 0.0003-0.0012.

**Check (ii): the hybrid** (`check_ii_hybrid.py 1024`, about 10 minutes) [C]. Numbers are in the table of 2.6.
- **Table against exact projection.** The stored table (N = 64 samples a row, content no longer used) at (16, 64) gives
  +4.38 % on crossed pixels for set A (exact projection +3.07 %), and -0.87 % for set B (projection -1.57 %). The
  difference is the table's own sampling error.
- **Outside accesses:** 0 in every run.

**Check (iii): field form against ray form** (`check_iii_consistency.py`, about 2 minutes; not in this repository: it
builds the patch tables with an earlier package) [C]. Each cell is alone in a
0.5 m cell, at P = 16 and D = 64. The first form is today's patch table with its patches eliminated,
R = Pbb + Pbs (I - B Pss)^{-1} B Psb. The second is the bin average of the ray form, from 2048 rays an in-entry
(12.6·10⁶ walks, Monte Carlo L1 noise 1.8-2.7 % per entry and 0.2-0.5 % per position).

Light enters from the top face. "Free" means exits that touched nothing; "touched" means everything else; the
percentages are the L1 difference per out-position (in parentheses: per out-entry).

| cell | energy out / in (table, ray) | free part: 1×, 8×, 64× lines | touched part: 1×, 8×, 64× lines |
|---|---|---|---|
| open box (diffuse) | 0.8330 / 0.8335 | 3.6 → 1.0 → 0.9 % (21 → 12 → 7 %) | 5.3 → 2.8 → 2.8 % |
| glass sphere | 1.0000 / 1.0001 | 3.3 → 1.0 → 0.9 % | 68.5 → 69.7 → 69.5 % |
| mirror | 0.9828 / 0.9826 | 3.5 → 1.3 → 0.8 % | 8.7 → 5.8 → 5.4 % |

So the energies agree to 0.1 %. The free-passage difference is quadrature, shrinking with the line density, mostly in
the direction distribution. The touched part keeps a floor that more lines do not remove: the internal patch projection
(MATH (REL), M^h ≠ P_h M P_h). That floor is small for the diffuse box and O(1) for light through glass. Under uniform
radiance a lossless cell returns uniform radiance whatever its table, so that field hides the error (the glass's
touched part there is 6 %).

**Check (iv): the partition.**

(iv-b), exact linear algebra (`check_iv_linear.py`, numpy, under 1 s) [C]:
- **The setup.** A chain of 10 cells (lamp, empty, diffuse, empty, half mirror, glass, box with internal bounces, empty,
  diffuse, empty) with 8 states a face and direction. Each quantity is resolved by class with a generating function.
- **K4.** The two-carrier split agrees with the exact pixel in all 12 printed digits, and max |y⁰ + u - y| = 3.3e-16 over all
  interface states. y⁰ is class 0, and u is exactly the classes ≥ 1.
- **Break A** (field carries M^R only): classes 0-1 exact, class 2 0.026 against 0.162, total -27.9 %.
- **Break B** (read takes the field and the ray at sharp cells): +64.5 %.
- **Break C** (the glass labelled differently in the two forms): +71.3 %.

(iv-a), in the renderer (`check_iv_partition.py 1024`, about 3 minutes) [C]:
- **The correct K4** is check (i).
- **Break 1** (label reset at boundaries): the picture rises by +57.53 % ± 0.66 %. The prediction, the next-event
  contributions of the correct run whose connection crossed a boundary, is +57.19 %. The excess by class is +0.01 %,
  +22.3 %, +13.2 % and +22.1 % of the picture: every class except 0, as derived.
- **Break 2** (no chain through sharp branches after a smoothing event): the picture falls by -4.02 % ± 0.47 %. The
  prediction, the reference's tally of emitter hits through sharp vertices after a smoothing event, is -3.56 %. That
  tally is itself heavy-tailed (caustics), and class 0, which break 2 does not touch, differs by 0.58 % between the two
  runs, the size of the noise.
- **Outside accesses:** 0 in all three runs.

**Check (v): K4's field mode end to end** (`check_field.py P D`, about 2 minutes a level; `check_field_noise.py P D`;
`check_ref_thin.py`; the figure from `figs_field.py`) [C]. This is the field mode of 2.5 run in full on the room:
- **Field forms.** Every cell's F_c = P_h M_c P_h is built from its own ray form. In each in-entry, one ray goes in each
  sub-cell of an lp² (position) × ld² (direction) lattice, jittered inside the sub-cell and ν-uniform. Each ray is
  pushed through the cell's own `trace` and `sample` until it leaves. F0 holds exits that met no smoothing event inside
  the cell; F1 holds the rest.
- **Budget.** 393,216 rays a cell at every level: 1024 an entry at 4 × 16, 64 at 16 × 64, 4 at 64 × 256.
- **Determinism.** The jitter and the choices at events come from a generator seeded by the cell's key alone. A cell's
  form is therefore a function of its own content, and it hashes bit-identical when rebuilt.
- **Source.** 2²¹ lamp-end particles, traced by `trace` to their first handle; that cell's `deposit` walks the
  smoothed continuation to its exit, binned as b1 (one smoothing event) and b2 (more).
- **Solve.** u1 = F0 H u1 + b1 and u2 = F H u2 + F1 H u1 + b2, Jacobi to 1e-12 (12-15 and 101-102 iterations).
- **Picture.** The three phases of `bolt.field`:
  - class 0 by rays;
  - class 1 by the first handle's next-event estimate plus the chain;
  - classes ≥ 2 by `read(h)`: the walk inside the handle's cell (`sample`, next-event estimates at its own handles)
    reads the in-field where it leaves, u1 to class n + 1 and u2 to class ≥ n + 2. This is MATH (READ) restricted to
    smoothed light.

  Two renders of 4096 spp each (seeds 11 and 12). Outside accesses: 0 in every build, deposit and render.
- **Error character.** Each render is compared with an independent half of the reference (8192 and 14,336 spp). The
  bias part of the error map is mean(e_a · e_b), from two independent renders against two independent references. It
  needs no noise model, and the traced control comes out at 0.

The fixed lattice of sub-cell centres, tried first, is biased: +0.2 % flux from the cosine weight in a coarse direction
lattice, and -0.1 to -0.4 % of a cell's energy from light entering near a face's edges. The jitter removes both: the
totals agree across lattices to 0.1 %.

Results, against the pooled reference (22,528 spp), both renders pooled (8192 spp). Classes 0 and 1 are the same paths
at every level, because the reads draw no random numbers; their offsets are the reference's own noise (check vii shows
the estimators are identical).

| level | class 0 | class 1 | class 2 | class ≥ 3 | total | bias of classes ≥ 2, rms (2-se bound) | correlation length | position bin |
|---|---|---|---|---|---|---|---|---|
| 4 × 16 | +0.60 ± 0.34 % | -0.10 ± 0.14 % | -0.51 ± 0.10 % | -1.29 ± 0.07 % | -0.16 ± 0.14 % | 0.57 % (0.67 %) | 3.1 px | 3.2 px |
| 16 × 64 | same | same | +0.05 ± 0.10 % | -1.18 ± 0.07 % | -0.06 ± 0.14 % | 0.30 % (0.45 %) | 2.7 px | 1.6 px |
| 64 × 256 | same | same | -0.41 ± 0.11 % | -1.35 ± 0.08 % | -0.16 ± 0.14 % | 0.45 % (0.57 %) | 1.2 px | 0.8 px |

The bias rms is in % of the mean pixel. The position bin is given in pixels at the median first-hit depth (1.13 m).
The noise of one 4096-spp render is 1.0-1.4 % of the mean pixel for classes ≥ 2, and 4.2-4.4 % for the picture.

- **The class ≥ 3 deficit of about 1.3 % at every level is a leak through the gap behind a wall.** The walls stand 1 mm
  inside the room's outer cell faces. A field spread uniformly over a bin also puts light into that gap, and from
  there it leaves the room.
  - Measured: 0.24 % of the field's flux leaves through the outer faces in one pass, the same at 4 × 16 and 16 × 64.
  - It does not shrink as the bins refine: the share of edge bins (2/n) times the gap's share of an edge bin
    (1 mm / (h/n)) is 2 mm / h, independent of n [D].
  - With the walls 1 µm inside instead (`ROOM=thin`, its own reference of 2 × 8192 spp), class ≥ 3 is +0.07 ±
    0.08 %, +0.14 ± 0.08 % and -0.07 ± 0.08 % at the three levels; class 2 is +0.10 ± 0.11 %, +0.69 ± 0.11 % and
    +0.44 ± 0.11 %; total -0.21 %, -0.11 % and -0.19 % (± 0.15 %).
  - So this is the field-representation term of MATH (ERR), (P_h w* - w*), for content that lies closer to a cell face
    than one bin. It converges only when a bin boundary lies on the content.
- **What remains after the leak.**
  - Class ≥ 3 is within 0.15 %.
  - Class 2 is off by +0.1 to +0.7 %, not monotone over these three levels. These differences between levels are
    matched (same paths), so they are real differences of u1, larger than its Monte Carlo spread at 4 × 16 and
    16 × 64 (below). u1 carries light smoothed once (bright, lamp-lit spots seen through free passage), and a read
    weights it inside a bin with a kernel that is not constant there.
  - The per-pixel bias of classes ≥ 2 is 0.55 %, 0.33 % and 0.33 % (thin).
- **Spatial character: a smooth bias at bin scale, not noise.**
  - Its autocorrelation falls to 1/e at 3.1 px at 4 × 16 (C(1) = 0.58, C(2) = 0.47, C(4) = 0.28), about one position
    bin.
  - At 16 × 64 it falls at 2.7 px; at 64 × 256 at 1.2 px, which is close to the bins and to the field's own noise
    (below).
  - The traced control has no bias part.
  - The picture's own error map is dominated by the noise of classes 0 and 1 at this sample count.
- **The field's own Monte Carlo parts.** Two fields that differ only in the deposit seed, or only in the build seed,
  are rendered with the same paths; the difference pictures are matched. Per field, rms in % of the mean pixel (the
  difference divided by √2), with the correlation length:

  | level | from the deposit (2²¹ particles) | from the build's walks | class shifts from one build to another (classes 2, ≥ 3) |
  |---|---|---|---|
  | 4 × 16 | 0.04 % (2.4 px) | 0.08 % (1.9 px) | -0.09 %, -0.04 % |
  | 16 × 64 | 0.08 % (0.9 px) | 0.22 % (0.9 px) | +0.02 %, +0.15 % |
  | 64 × 256 | 0.22 % (0.7 px) | 0.77 % (0.7 px) | +0.28 %, +0.29 % |

  At 64 × 256, four rays an entry and 1.2 particles an entry make the field's own noise larger than its bias. Its
  correlation length is the bin. A consistent build at fine bins needs rays in proportion to the entries.


**Check (vi): mixed, one cell traced** (`check_field_mixed.py solve` and `render`, at 4 × 16, about 2 and 4 minutes)
[C]. T = (1, 0, 1), the fog cell holding the grey cube, in the middle of the picture.
- **What stays the same.** The other 17 cells' field forms, built again in the mixed setup, hash bit-identical to the
  all-field build. T has no field form. The source b comes out bit-identical. The solution differs from the all-field
  one by 1.8e-15 (relative, max over entries), which is the order of summation.
- **Only T's own answer changes.** With matched random numbers (check vii, keyed Russian roulette), (a) - (c) is exactly
  0 for classes 0 and 1. The classes ≥ 2 sums of paths whose first smoothing event lies in any other cell change by at
  most 2.7e-15 relative. Those whose first event lies in T change by 0.56 %. 538 of 768 pixels are unchanged to 1e-14.
- **Does (a) lie between (b) and (c)? Only partly, and the change is small.**

  | run | class 0 | class 1 | class 2 | class ≥ 3 | total |
  |---|---|---|---|---|---|
  | (c) all field (8192 spp) | +0.60 ± 0.34 % | -0.10 ± 0.14 % | -0.51 ± 0.10 % | -1.29 ± 0.07 % | -0.16 ± 0.14 % |
  | (a) T traced (8192 spp; class 0 differs from (c) only because the traced paths shift the generator's stream) | +0.01 ± 0.34 % | -0.12 ± 0.14 % | -0.42 ± 0.11 % | -1.23 ± 0.07 % | -0.37 ± 0.14 % |
  | (b) all traced, check (i) pooled (6144 spp) | +0.27 ± 0.38 % | +0.02 ± 0.16 % | -0.21 ± 0.15 % | +0.25 ± 0.14 % | +0.14 ± 0.16 % |
  | (b) all traced through `render_field` (1024 spp) | -0.44 ± 0.85 % | +0.51 ± 0.36 % | +0.09 ± 0.35 % | +0.30 ± 0.32 % | +0.03 ± 0.35 % |

  - The unmatched runs put (a) between (b) and (c) in classes 2 and ≥ 3, by less than two standard errors.
  - The matched difference (a) - (c) (2048 spp) is more precise. It is +0.11 % in class ≥ 3 (toward the reference) but
    -0.12 % in class 2 (away from it). Together that is +0.01 % of the picture.
  - The reason is structural. T's handles carry 10.6 % of the classes ≥ 2 light, and a path continued from T by
    `sample` still reads the field at the next field cell it reaches. So switching T removes only the error of
    reading the field at T's own handles. The field's own deficit (the leak of check v) stays in every read made
    elsewhere, including the reads of T's own continued paths.
  - To bring a picture to (b), the cells must be switched where the field's error enters, which here is every cell
    whose faces lie behind a wall.
- **Solve cost of a traced cell.** T's exit field is computed by pushing its in-field through its own walk at every
  iteration (`Field.push`): 116 pushes, 4.6·10⁷ walks and 5.3·10⁸ brute-force tests. A stored form costs 3.9·10⁵ walks
  once. The push equals the stored product to 1.8e-15.
- **Energy: re-entry at T's exit, not at the next smoothing event** [D, C]. The alternative carries T's exit light as
  rays (through the other cells' unsmoothed parts F0, and T's whole response) to its next smoothing event elsewhere,
  and deposits it there (`Field.solve_next_event_variant`).
  - The identity u_N + r = u holds to 7e-13: no light is created or lost between the two bookkeepings.
  - The field u_N leaves out r, 18.0 % of the smoothed flux on the boundaries (9.7 % on T's own exits).
  - Reads that see only u_N lose 15.3 % of classes ≥ 2, which is 5.6 % of the picture (two renders with the same
    seed differ only by their reads; the loss equals the read of r to 3e-13).

**Check (vii): matched random numbers, the reference against K4** (`check_matched.py`, about 1.5 minutes) [C]. Every
random number is keyed by what it decides (`bolt.keyed_random`):
- the path id;
- the smoothing events so far;
- the sharp events since the last one;
- the purpose (camera, continuation, emitter sample, dielectric branch, fog flight);
- for a fog flight, the fog cell.

So the reference and the cells draw the same number for the same decision, in any order and with any batching. In
this mode both have Russian roulette off, and both cut paths after 24 smoothing events. The reference flies through each
fog box with its own keyed number; that is the same law, since the flight is memoryless. Four path sets of 16 spp:

| class | K4 - REF (relative) | largest of the four |
|---|---|---|
| 0 | 0 exactly | 0 |
| 1 | -1.7e-5 ± 1.4e-5 | 6.0e-5 |
| 2 | -1.0e-5 ± 2.8e-5 | 8.8e-5 |
| ≥ 3 | -1.4e-5 ± 1.3e-5 | 5.3e-5 |
| total | -0.8e-5 ± 1.0e-5 | |

In two of the four sets every pixel agrees to 3e-7. In the other two a few paths part at a grazing hit or a boundary
snap, and the largest single-pixel difference is 13 % of a class's mean pixel. Outside accesses: 0.

The traced K4 estimator is the reference estimator, path by path. The class offsets of check (i) (up to 0.27 %) were
noise. **The resolution reached is about 3e-5 of a class.** The same keys make the field, mixed and traced runs
matched (check vi).

**Pictures for showing** (`show_render.py`; for the articles' figures, not for statistics):
- The same room and camera at 256 × 192 pixels, each rendered once, in `records/show_{ref,traced,field,mixed}.pt`.
- The four runs are the reference (128 spp), every cell traced (32 spp), the field mode at 16 × 64 (64 spp), and mixed
  with the fog-and-cube cell traced (48 spp).
- Each file holds the picture, its split into the four path classes and, for the last three, the per-pixel difference
  to the reference.
- Every statistic in this document comes from the 32 × 24 runs.

**Counts of the field mode, one frame from scratch** (`counts_field.py`; counts only) [C]. The units are:
- ray work: brute-force ray-primitive tests (a cell tests its own content; the reference tests the whole scene);
- the solve: multiply-adds, iterations × nnz × 3 channels;
- reads: field look-ups.

The consistent build is the same at every level: 393,216 walks a cell, 7.08·10⁶ walks, 1.28·10⁷ segments and
4.93·10⁷ tests in all. The deposit is 2²¹ particles, 1.02·10⁷ segments and 3.85·10⁷ tests.

| level | entries (18 cells) | nnz | solve: iterations, multiply-adds | memory (values) |
|---|---|---|---|---|
| 4 × 16 | 6,912 | 4.3·10⁵ | 14 + 101, 1.5·10⁸ | 1.3·10⁶ |
| 16 × 64 | 110,592 | 3.8·10⁶ | 14 + 101, 1.3·10⁹ | 1.2·10⁷ |
| 64 × 256 | 1,769,472 | 6.5·10⁶ | 12 + 101, 2.2·10⁹ | 3.0·10⁷ |

A path costs:

| renderer | tests a path | segments | other |
|---|---|---|---|
| field mode | 33.6 | 6.8 | 0.97 reads, 4.9 `trace`, 1.6 `sample`, 1.6 `connect`, 3.9 hand-overs, 2.0 shadow hand-overs |
| K4 traced | 75.6 | | |
| reference | 328 | | |

The per-pixel noise of the picture at 1 spp, relative to the mean pixel, is 276 % (field), 288 % (traced) and 289 %
(reference). Class 0, which the three share, dominates it.

At equal error, the error is the rms over pixels relative to the mean pixel; the field mode's bias is that of
classes ≥ 2 (check v):

| error | field mode, 16 × 64 (bias 0.30 %) | K4 traced | reference |
|---|---|---|---|
| 4 % | 4.8·10³ spp: 2.1·10⁸ tests + 1.3·10⁹ multiply-adds + 3.6·10⁶ reads | 5.2·10³ spp: 3.0·10⁸ tests | 1.3·10⁹ tests |
| 2 % | 2.0·10⁴ spp: 5.9·10⁸ tests + 1.3·10⁹ + 1.5·10⁷ reads | 1.2·10⁹ tests | 5.3·10⁹ tests |
| 1 % | 8.4·10⁴ spp: 2.3·10⁹ tests + 1.3·10⁹ + 6.2·10⁷ reads | 4.8·10⁹ tests | 2.1·10¹⁰ tests |
| 0.5 % | 4.8·10⁵ spp: 1.3·10¹⁰ tests + 1.3·10⁹ + 3.6·10⁸ reads | 1.9·10¹⁰ tests | 8.4·10¹⁰ tests |

- At 4 × 16 (bias 0.57 %), 0.5 % is below the floor.
- At 64 × 256 (bias 0.45 %), 0.5 % needs 1.6·10⁶ spp.
- The field mode's gain over K4 traced is the shorter path, about 2.2× in tests. It is eaten by its fixed cost at
  large errors (the solve's multiply-adds at fine levels) and by its bias floor at small ones.
- Against the reference, the factor of about 4 comes from the cells' local tests, not from the field.

**Counts of the candidates** (`counts.py`, not in this repository; see section 3).

## 5. What remains open

Each item names the one experiment it needs. Settled by checks (v)-(vii) and moved out of this list:
- the field mode of K4 in 3D (check v);
- what a traced cell owes the field around it, and where its light re-enters (checks vi and 2.5);
- the statistics of per-class comparisons (check vii: matched, resolution about 3e-5).

**Questions of scope** (each changes the question, so none is decided here):

1. **Next-event estimation needs the emitter sample point q to cross into the vertex's cell.** This changes the
   contract's surface. The alternative is that the emitter cell offers directional samples from a boundary entry, so
   that only rays cross.
   *Experiment:* implement both in the traced renderer and compare variance at equal counts.
2. **Statistical cells: in which sense consistent.** The mean-operator solution (I - M̄H)^{-1}s, or the mean image over
   configurations? This changes the question for rain.
   *Experiment:* a statistical slab with K independent configurations; the mean image against the image with the mean
   operator.
3. *(Decided: a table-only cell is a full member; see 2.5 (5).)*

**Technical**:

4. **The leak of the bin-uniform field near content that lies closer to a face than one bin** [C, v]. It is -1.3 % of
   class ≥ 3 in the room at every level, and it does not refine away. Two remedies keep the contract; neither is tried:
   - the cell declares which part of each face its interior can reach, so the field is not spread behind the content;
   - bin boundaries are placed on such content.
   *Experiment:* the room with its 1 mm gaps, field mode with a reachable-face mask from each cell, against the thin
   variant (records/ref_thin.pt).
5. **Class 2 at +0.1 to +0.7 % after the leak, not monotone over 4 × 16, 16 × 64 and 64 × 256** [C, v]. The light
   smoothed once is bright and concentrated; a read weights it with a kernel that is not constant inside a bin.
   *Experiment:* the read's kernel against u1's variation inside the bins, per cell, at two more levels between 4 × 16
   and 64 × 256 with the build noise held below 0.05 %.
6. **The consistent build's own noise at fine bins** [C, v]. With 393,216 walks a cell it is 0.08 / 0.22 / 0.77 % of the
   mean pixel at the three levels, and from 2²¹ particles 0.04 / 0.08 / 0.22 %. This goes with item 7: what quadrature
   at the smoothing events (rays in proportion to the entries, or the cell's own deterministic inner solve) keeps it
   below the bias at fine bins, and at what count.
   *Experiment:* 64 × 256 with 4, 16 and 64 rays an entry and 2²¹-2²⁵ particles; the noise against the counts.
7. **A noisy field form inside the iterative solve.** This covers K1-derived tables, and traced cells that push their
   in-field with fresh rays each sweep instead of the fixed seed of check vi. Does the iteration amplify or average a
   cell's Monte Carlo error?
   *Experiment:* one cell's push with independent rays per sweep, against the frozen push; the bias and variance of u.
8. **Mid roughness (lobes of about 0.05-0.2).** A field with a large representation error, or a sampled branch with high
   variance; either keeps the contract.
   *Experiment:* a GGX cell over that range, error against counts for the handle-plus-field form and the sampled-branch
   form.
9. **Composite (hierarchical) cells.** Closure under composition is derived [D], not implemented.
   *Experiment:* the fog-and-cube cell as an inner two-cell world answering `trace`, against the merged cell.
10. **The cost of hand-overs in a fine grid of cells.** An empty cell's ray form is the identity, and the global
    algorithm may skip it given an "identity" flag.
    *Experiment:* hand-overs per path against the cell size, with and without the skip.
