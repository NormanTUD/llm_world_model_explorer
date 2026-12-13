# World-model explorer — next work

This file is the persistent plan for the UX / analysis pass. Keep it in sync
with the opencode todo list.

## 1. Plot interaction

- [ ] Loss / LR / semantic / big-picture plots support mouse hover.
- [ ] Hover shows exact step, metric value and the milestone label at that step.
- [ ] Wheel / drag zoom and pan, with a visible reset button and keyboard reset.
- [ ] Milestones render as labelled markers (not anonymous diamonds).
- [ ] Semantic-accuracy plot gets the same hover/zoom/milestone behaviour.
- [ ] Big-picture plot shows all saved milestones with labels and hover details.

## 2. Training health

- [ ] Detect loss stagnation from recent train/val history.
- [ ] Report patience, slope, noise and best step.
- [ ] Suggest concrete actions: LR, batch size, data/curriculum, model width/depth,
      regularisation, restart from best, more steps.
- [ ] Show the diagnosis in the dashboard and terminal summary.

## 3. Model summary

- [ ] Replace the preformatted model block with a real HTML table.
- [ ] Nested module rows with visual indentation and connector lines.
- [ ] Show shape, parameter count, activation and notes per submodule.
- [ ] Keep the copy-friendly plain-text/JSON fallback in Config/raw data.

## 4. Playground + logit lens

- [ ] Playground shows several candidate continuation paths visually.
- [ ] Each branch shows probability, next tokens and a readable path.
- [ ] Logit lens uses a perceptually meaningful colour scale for probability,
      not white/grey on blue.
- [ ] Add a legend explaining the colour scale and why it is used.

## 5. Semantic correctness

- [ ] Resolve `it` / `they` inside multi-clause sentences from the premise.
- [ ] Handle `X is Y so it is Z` as premise + conclusion.
- [ ] Mark each clause separately: premise false, conclusion valid/invalid.
- [ ] Do not report the conclusion as “no matching fact” when it is entailed.
- [ ] Add regression sentence `a whale is a mammal so it is an animal.` and
      variants to the quality tests.

## 6. Ontology generator

- [ ] Remove `it` / pronoun templates.
- [ ] Generate only graph-derived true statements.
- [ ] Optionally join compatible statements with `and`; never change truth.
- [ ] Validate every generated sentence against the graph before writing.
- [ ] Keep deterministic, reproducible output and report rejected sentences.

## 7. Keyboard / focus UX

- [ ] After changing a stream/block select, keep the control focused.
- [ ] Arrow keys continue navigation on the same control.
- [ ] Audit all selects/inputs for focus loss caused by re-rendering.
- [ ] Add visible focus rings and keyboard hints.

## 8. Latent Atlas visualizations

- [ ] PCA token-direction view with arrows and labels.
- [ ] Nearest-token neighbourhood panels.
- [ ] Optional Voronoi map of the selected 2-D projection.
- [ ] Explain the arrows: ontology → internals graphs.
- [ ] Add linear and nonlinear probe training (ontology known).
- [ ] Reconstruct ontology from the internal world model only.
- [ ] Show reconstructed vs real ontology side by side.

## 9. New grid-topology tab

- [ ] Layer checkboxes.
- [ ] Sample high-dimensional grids over selected dimensions.
- [ ] Push samples through attention + FFN for selected layers.
- [ ] Compute TDA (Betti, barcodes, landscapes, persistence summaries).
- [ ] Compare the same construction between milestones.
- [ ] Add explanations and hover details.

## Acceptance

- `python3 -m py_compile worldllm.py atlas_analysis.py generate_ontology_50.py`
- `bash -n start_test_run enable_gpu.sh`
- Static report + live report load without JS errors.
- Plot hover, zoom, milestone markers tested with Playwright.
- Semantic regression tests pass for pronoun/chain cases.
- Generator validation rejects any sentence not entailed by the ontology graph.
