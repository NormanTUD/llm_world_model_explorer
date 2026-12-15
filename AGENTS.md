# AGENTS.md

This file is the contract for future work on `worldllm`. Read it before changing
code. If a request conflicts with this file, ask first; do not silently weaken a
guarantee.

## 1. What this project is

`worldllm` is a tiny, inspectable world-model lab. It trains a small
decoder-only transformer on text generated from an explicit ontology graph, then
lets the user inspect the internals: concept geometry, probes, causal effects,
persistence/topology, milestones, semantic correctness and random
graph-derived test sequences.

The point is not to build a large LLM. The point is to make a small model’s
internal world model **legible, testable, visual and honest**.

The user communicates in German. Keep chat replies in German unless asked
otherwise. The application UI, code, docstrings, README and this file stay in
English.

## 2. Non-negotiable principles

1. **Do not fake results.** Never hard-code a metric, hide a failure, or call an
   approximation exact. If something is approximate, label it approximate and
   explain the sampling limit.
2. **Truth is checked against the ontology.** Generated corpus sentences must be
   derivable from the graph. Model outputs are judged by the semantic checker,
   not by vibes.
3. **The model never sees the graph during training.** It sees only the text
   corpus. The `.ontology.json` sidecar is used by the checker/analysis after
   generation.
4. **CPU must always work.** GPU is an accelerator, never a hard requirement for
   the app to boot or for tests. GPU auto-detection and `--require-gpu` are
   useful; silent GPU failure is not acceptable.
5. **Keep GPU code in `worldllm.py`.** Do not recreate a separate
   `worldllm_torch.py` or split torch into another module. The user explicitly
   rejected that design.
6. **Explain in human English.** Metrics alone are not enough. Every analysis
   view should say what it shows, how to read it, and what the current result
   most likely means.
7. **Do not overclaim.** Say “consistent with”, “suggests”, “in this snapshot”,
   not “proves” unless there is a real proof.
8. **Preserve user trust.** No surprise destructive actions, no committing unless
   explicitly asked, no secrets in the repo.

## 3. Product standards / UX

The user wants a scientific instrument that is also pleasant to use.

- Dark, polished, “gorgeous” UI. Do not regress to plain `<pre>` dumps when a
  real table/visual is possible.
- Plots must be **hoverable**, with exact step/value. Loss, LR, semantic and
  big-picture plots must support **wheel zoom, drag pan, double-click/R reset**.
- Milestones must be **labelled and hoverable**, not anonymous markers.
- Every long-running action needs a visible loading state: “training probe …”,
  “pushing grid through the model …”, disabled button, then a result/error.
- Never split prose into per-word spans with padding. That produced ugly,
  broken-looking spacing. Render normal prose and use an explicit “evidence”
  button where needed.
- Keep focus during live re-renders. If a select/input is changed with arrow
  keys, the focused control must remain focused and usable.
- Resume must restore the dashboard state (examples, semantic checks, histories,
  latest metrics) before the first render. If that state is unavailable,
  regenerate it immediately; never leave a resumed run stuck on “waiting for the
  first …”.
- Use contrast-aware colours. The logit lens uses a dark-blue→gold probability
  scale with text colour switching at the midpoint; do not go back to low-
  contrast white-on-blue cells.
- Provide a global search in the far-left sidebar (`Ctrl/Cmd+K`) over tabs,
  Atlas subtabs and key cards.
  Selecting a result must navigate to the view and highlight the target card;
  update the URL hash as well.
- Braid analysis must compute its reported distances/speeds in the real
  high-dimensional residual states, use PCA only for display, make layer/time
  the new axis, and explain in lay English that crossings depend on projection.
- Provide a GUI **Git pull** action with visible spinner, “already up to date”
  and error output, and reload the same hash view after the new build is active.
  A successful pull of changed files must request a training reload explicitly
  (not rely only on polling), including when training is paused.
- Explain arrows/graphs. A beautiful graph the user cannot interpret is a bug.
  Graphs must use the available canvas; do not let force-layout outliers squeeze
  the useful structure into a tiny corner.
- Every clickable example prompt (Playground quick prompts, example generation,
  sampling) must use concepts that actually exist in the active ontology. Build
  these prompts from the graph; do not hard-code unrelated animals such as
  `whale` for the 50-word world.
- Example prompts must not end with `can`: the next token would be a verb, and
  verbs are not part of the desired example repertoire. Use is-a, not-a, has,
  chain and property-style prompts instead.
- Prefer labels like “readable / near baseline / not readable” next to numbers.
- Semantic-check tables list wrong sentences first and keep correct checks in a
  separate collapsible section; the overview should expose correct/total and
  top1/top5 counts at a glance. Sort wrong rows by severity: more wrong top-5
  candidates first, then higher wrong-probability mass, then alphabetical prompt.
- Keep static report and live dashboard behaviour clearly separated. Live-only
  tools (random tests, grid topology, milestones, playground) must not silently
  appear broken in the static report.
- Encode the active main tab / Atlas subtab in the URL hash so reload restores
  the view. Include a visible build version; the browser must reload when the
  server reports a new version. Training should save/resume automatically when
  source files change (`--no-auto-reload` disables this).
- Every server instance must have a unique `server_guid`. Serve `/health` with
  `ready`/`server_verified`/GUID, self-test the new instance after binding, and
  only reload the browser after it is truly ready and the GUID changed.

## 4. Architecture map

- `worldllm.py` — the application. CLI, data/tokenizer, NumPy/autograd
  transformer, training, GPU backend, live web server, dashboard HTML/CSS/JS,
  semantic checker, random tests, probes, grid topology, Atlas, milestones.
- `atlas_analysis.py` — dependency-light NumPy analysis: distributions,
  parameter/activation stats, Betti curves, **exact Rips persistence**, probe
  training, milestone comparison.
- `prolog_world.py` — dependency-free Prolog world: valid consistent program
  generator with simple atom names, ontology-to-Prolog conversion, syntax and
  consistency validator, definite-clause Prolog engine, corpus/query helpers
  and next-token answer checking. Generated `.pl` programs are SWI-Prolog
  compatible; the built-in engine is an honest definite-clause subset (facts,
  rules, conjunction, recursion; no cuts/negation/arithmetic), not full SWI.
- `generate_ontology_50.py` — graph-true corpus generator and ontology sidecar.
- `start_test_run` — tuned defaults: 500 KB dataset, one-cycle LR, GPU
  requirement if `nvidia-smi` exists.
- `enable_gpu.sh` — Python 3.12 venv + CUDA torch installer/verifier.
- `README.md` — user-facing documentation.
- `LATENT_ATLAS_PLAN.md` — research/design/build log and stage history.
- `TASKS.md` — persistent task checklist and verification log.

Keep these files in sync with behaviour changes.

## 5. Ontology and generator rules

The 50-word world is generated by `generate_ontology_50.py`.

Hard rules:

- Every sentence must be **true under the graph**.
- The generator must not use pronouns (`it`, `they`, `he`, `she`, …) and must not
  use `so`. It may join true clauses with `and`; joining is the only
  sentence-level operation.
- No invented relations. If a fact is not in the graph/facts registry, do not
  write it.
- Register true atomic clauses, then allow only conjunctions of registered
  clauses. Reject anything else.
- Validate the final text clause by clause before writing. Print rejected
  candidates.
- The sidecar `.ontology.json` must match the graph used to generate the text.
- `ontolgy` files must stay deterministic with a fixed seed for a given target
  size, unless the user explicitly asks for randomness.
- The checker may support pronouns/`so` for **user/model output**, but the
  generator itself must not depend on them.

Semantic checker standards:

- `is_a`, `not_a`, `not_every`, `can`, `cannot`, `has`, `property`, conditional,
  chains and conjunctions must all be handled.
- Resolve `it`/`they` from the previous subject.
- A bare negator such as `not` is not a complete answer. Semantic probing must
  continue to a dot or `and` and check the resulting clause against the ontology.
- `X is Y so it is Z` is **premise + conclusion**. If the premise is not in the
  ontology but the conclusion follows from the premise, report the premise as
  `unknown` and the conclusion as valid/conditional, never both as “no matching
  fact”.
- Distinguish `true`, `false`, `unknown`. Overall correctness requires every
  clause true and a final dot.
- `not_a`: true only when the two concepts are disjoint (not equal, no ancestor
  relation, not a skip pair).
- `not_every X is Y`: false only when Y is X or an ancestor of X; otherwise true.
- Context parsing must split plain `and` as well as `, and`; otherwise object
  phrases leak across clauses.

## 6. Plot, atlas and topology standards

- Loss/LR/semantic/ big-picture plots: hover, zoom, pan, reset, labelled
  milestones, exact values.
- “All dims” grid means a coordinate sweep over every embedding dimension, not a
  full Cartesian `resolution^C` grid. State this in the UI.
- Grid topology must show the **state trajectory** in one plot: input → layer 1
  output / layer 2 input → … → last layer, with directional arrows and a
  selectable number of movement points. Never require the user to mentally join
  separate per-layer clouds.
- Selected 2–3 dims means a Cartesian grid over those dimensions and the plot
  shows those **same output dimensions**, not PCA.
- All-dims mode shows results via PCA.
- TDA must use the **exact H0/H1 Rips persistence** implementation in
  `atlas_analysis.rips_persistence`:
  - GF(2) boundary-matrix reduction over vertices, edges and triangles;
  - barcodes and landscapes from real persistence intervals;
  - deterministic farthest-point sample, currently capped at 64 points for
    runtime. Show the sample size; never call the sampled result “all points”.
- Do not replace exact persistence with Betti-curve approximations unless the UI
  explicitly labels it approximate.
- Random ontology tests must sample only **entity/thing relations** (is-a,
  not-a, can, cannot, has). Do not use adjective/property targets such as “hot”
  or “big” in random tests; they are not things.
- The “Internal neighborhoods ↔ ontology” panel must state explicitly that
  nodes are ontology concepts, positions are PCA of internal residual concept
  vectors, and visible clusters are not layers/heads. Prefer an explicit
  internal-graph extraction (kNN from concept vectors, compared with the real
  graph) over unexplained clusters.
- Adjacency analysis must label every matrix and allow choosing the stream and
  k-neighbourhood. Do not present a single unlabeled similarity heatmap as “the”
  graph. Distinguish real ontology, residual kNN, MLP activation kNN and model
  behaviour. Keep one shared node order (hierarchy / alphabetical / PCA) across
  matrices so block structure is interpretable.
- Probe lab must cover all usable ontology relations, not just parent:
  direct parent, root depth, transitive is-a membership, can-verbs, possession,
  properties. Train both linear and nonlinear probes, use a stratified test
  split, report majority baseline, confusion matrices and a plain-English
  explanation of how to read the result.
- Model summary must be a real nested HTML module table with indentation,
  connectors, shapes, parameter counts and share bars. Do not go back to a
  `<pre>` tree as the primary model view.

## 7. Training / GPU rules

- Defaults should produce a usable ontology-learning run without extra flags.
- `start_test_run` defaults: 50-word world, ~500 KB corpus, 3 layers, 4 heads,
  128 dims, 30 epochs, one-cycle LR, content loss + curriculum, auto GPU check.
- LR must visibly rise then fall by default. `onecycle` = first 30% warmup, then
  cosine decay. Do not silently return to the old “looks flat for most of a long
  run” cosine schedule as default.
- `--require-gpu` must fail clearly if the GPU backend is not active.
- Print a real device/backend line. If CUDA is selected but not active, warn
  loudly; never pretend.
- `worldllm.py doctor` must report Python, torch, CUDA, GPU names/VRAM,
  capability, smoke test and selected backend.
- If a GPU bootstrap fails, retain diagnostics and a clear next step.

## 8. Commands you should know

```bash
# Regenerate true corpus + sidecar
python3 generate_ontology_50.py --out /tmp/ontology_world_50.txt

# Compile / shell syntax
python3 -m py_compile worldllm.py atlas_analysis.py prolog_world.py generate_ontology_50.py
bash -n start_test_run enable_gpu.sh

# Fast semantic/ontology alignment + Prolog suite
python3 -m unittest discover -s tests -v

# Train (short CPU smoke run)
python3 worldllm.py train --run smoke --out /tmp/worldllm-runs \
  --data /tmp/ontology_world_50.txt --device cpu --steps 60 \
  --batch-size 16 --block-size 64 --layers 2 --heads 2 --dims 64 \
  --mlp-mult 2 --lr 8e-4 --lr-schedule onecycle --warmup 0 \
  --eval-interval 30 --sample-interval 30 --quality-count 20 --no-plot

# Prolog programs, exact execution and answers (arbitrary count/depth)
python3 worldllm.py prolog --count 5 --seed 1337 --depth 4 --out /tmp/prolog-programs
python3 worldllm.py prolog --count 1 --out /tmp/prolog.pl --query "pfad(a, e)"

# Prolog-mode training (generates a valid consistent Prolog corpus + dict)
python3 worldllm.py train --run plog --out /tmp/worldllm-runs --prolog \
  --device cpu --steps 60 --batch-size 16 --block-size 64 \
  --layers 2 --heads 2 --dims 64 --mlp-mult 2 --lr 8e-4 \
  --lr-schedule onecycle --warmup 0 --quality-count 20 --no-plot
python3 worldllm.py prolog --run plog --runs-out /tmp/worldllm-runs \
  --count 2 --query "pfad(a, e)"

# Content-quality suite
python3 worldllm.py test --run smoke --out /tmp/worldllm-runs --checkpoint last

# Random graph-true sequence tests (UI + CLI)
python3 worldllm.py random --run smoke --out /tmp/worldllm-runs \
  --checkpoint last --random-count 20 --seed 1337 --max-clauses 2

# Semantic check
python3 worldllm.py check --run smoke --out /tmp/worldllm-runs --checkpoint last

# GPU diagnostics
python3 worldllm.py doctor

# GPU setup on the user's workstation
./enable_gpu.sh
```

`worldllm.py test` and `random` must resolve the run’s data from `--data`, then
the checkpoint payload, then the run’s `config.json`, then the default. Do not
crash when `--data` is omitted.

## 9. Verification / definition of done

A feature is not done when it renders once. It is done when:

1. It compiles: `py_compile` and `bash -n`.
2. It passes `python3 -m unittest discover -s tests -v` (semantic/ontology
   alignment, thousands of cases, fast enough for pre-commit).
3. It has a real smoke test on a fresh short run where applicable.
4. It works in a real browser (Playwright) with **no `pageerror` and no
   unexpected console errors**.
5. It works in the static report if it is part of the static report.
6. Loading/error states were tested, not only the happy path.
7. The semantic/generator guarantees still hold. Re-validate all generated
   sentences after generator changes.
8. `README.md`, `LATENT_ATLAS_PLAN.md` and `TASKS.md` are updated.
9. Remaining limitations are stated honestly in the final answer.

Minimum verification for changes touching UI:

```bash
python3 -m py_compile worldllm.py atlas_analysis.py prolog_world.py generate_ontology_50.py
bash -n start_test_run enable_gpu.sh
# then run a real short training run with --web-port and test with Playwright
```

Check at least: no JS errors, model table, plot hover/zoom/reset, milestone
labels, Atlas load, grid modes, relation probes, random tests, playground
branches and focus retention when relevant.

## 10. Code style / implementation rules

- Prefer the existing NumPy/autograd helpers over adding dependencies. Do not
  add a package without checking that the repo already uses it or that it is
  genuinely necessary.
- Keep analysis pure and reusable in `atlas_analysis.py`; keep UI/plumbing in
  `worldllm.py`.
- Keep semantic result tuple shapes stable unless all consumers are updated.
  Known shapes:
  - semantic check result: `(prompt, prediction, rule, ok, category,
    alternatives, any_ok)`;
  - examples: `(prompt, continuation, words, correct, rule, branches)`.
  Unpack with `item[:4]` / `item[3]`, never `for *_, ok`.
- Use deterministic seeds for tests and generated data.
- Avoid giant single-purpose HTML strings when a helper is cleaner, but follow
  the existing embedded-page pattern.
- No comments unless they explain a non-obvious invariant or user-facing
  guarantee.
- Keep diffs focused. Do not rewrite unrelated code.

## 11. Known limits (keep honest)

- Grid “all dims” is a coordinate sweep, not a full Cartesian explosion.
- Exact persistence runs on a farthest-point sample of ≤ 64 points for speed.
- Probe relation coverage depends on having at least two examples per class.
- GPU execution has not been validated in the current dev environment; CPU is.
- The 50-word generator currently produces ~46 distinct text words.
- Static reports intentionally omit live-only tools (random tests, grid
  topology, milestones, playground). The Prolog tab in a static report shows
  the saved program, dictionary and executed answers; live generation, custom
  queries and model-prediction refresh are disabled there with an explicit note.
- The built-in Prolog engine covers definite clauses (facts, rules,
  conjunction, recursion) and is not full Prolog; generated programs are
  acyclic, safe and SWI-Prolog compatible, but cuts/negation/arithmetic are not
  executed by the built-in engine.

If a future request changes any of these, update this file and the docs in the
same change.
