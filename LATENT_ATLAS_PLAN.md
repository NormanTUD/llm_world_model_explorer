# Latent Atlas — research + build plan

Goal: make visible, inside the `worldllm` browser dashboard, how the generated
ontology is represented inside the tiny transformer. The working hypothesis is a
family of **linear homomorphisms** from the graph (the *situs* that generated the
text) into the model's internal states. The result must be beautiful, legible,
presentation-grade, publication-ready, and every number must be inspectable.

## Research anchors (read before coding)

- Park, Choe, Veitch — *The Linear Representation Hypothesis and the Geometry of
  LLMs* (ICML 2024, arXiv 2311.03658): concepts as directions; causal inner
  product; probes ↔ steering vectors.
- Gurnee & Tegmark — *Language Models Represent Space and Time* (arXiv 2310.02207):
  linear world-coordinate representations, individual "space/time neurons".
- Marks & Tegmark — *The Geometry of Truth* (COLM 2024, arXiv 2310.06824):
  difference-in-mean probes, linear truth directions, causal interventions.
- Kornblith et al. — *Similarity of Neural Network Representations Revisited*
  (ICML 2019, arXiv 1905.00414): CKA for layer-to-layer comparison.
- Meng et al. — *Locating and Editing Factual Associations in GPT* (NeurIPS 2022,
  arXiv 2202.05262): mid-layer FFN as a locus of factual recall; causal tracing.
- Elhage et al. — *A Mathematical Framework for Transformer Circuits* and
  *Toy Models of Superposition* (Transformer Circuits, 2021/2022): residual
  stream as a shared linear channel, QK/OV circuits, superposition.
- nostalgebraist — *logit lens* (2020): apply final norm + unembedding at every
  layer to read the residual stream as a distribution over next tokens.
- Ha & Schmidhuber — *World Models* (arXiv 1803.10122): compressed spatial and
  temporal internal models, imagination rollouts.
- Ding et al. — *Understanding World or Predicting Future? A Comprehensive
  Survey of World Models* (arXiv 2411.14499): internal representation vs future
  prediction as the two functions of a world model.
- Hafner et al. — *DreamerV3* (arXiv 2301.04104): latent world model + imagined
  trajectories.
- Abnar & Zuidema — *Quantifying Attention Flow in Transformers* (arXiv
  2005.00928): attention rollout / attention flow.
- Belrose et al. — *Tuned Lens* (arXiv 2303.08112): layer-wise affine
  translators for more reliable latent predictions than the logit lens.
- Zhang & Nanda — *Activation Patching in Language Models* (arXiv 2309.16042):
  causal localization metrics and corruption methods.
- Wang et al. — *Interpretability in the Wild* (arXiv 2211.00593): path patching
  and circuit discovery.
- Bansal et al. — *Revisiting Model Stitching* (arXiv 2106.07682): alignment /
  stitching as a representation comparison tool.
- Facco et al. — *TwoNN intrinsic dimension* (Scientific Reports 2017): local
  manifold dimension from two nearest neighbours.
- Belrose et al. — *LEACE* (arXiv 2306.03819): perfect linear concept erasure,
  the theoretical basis for concept-direction ablation.

## Conceptual model shown in the UI

Let `G = (V, E)` be the ontology tree (nodes = concepts, directed edges
`child -> parent`), and let `H_l in R^C` be the residual stream at layer `l`.
For each concept `v` build a concept vector

    h_l(v) = mean_{templates t, occurrence of v in t} H_l(v, t)

Then test for a linear graph homomorphism. Ideal case: there exists an affine
map `T_l` (or a shared relation direction `d_l`) such that

    h_l(parent) ≈ T_l h_l(child)        or      h_l(parent) ≈ h_l(child) + d_l

We report honest, cross-validated versions:

- relation-direction concentration (cosine resultant length of parent−child),
- diagonal-affine map `h_parent ≈ a ⊙ h_child + b`, 5-fold CV R²,
- parent prediction by leave-one-out nearest centroid (vs majority baseline),
- structural alignment: Spearman correlation between concept-vector cosine
  similarities and graph ancestor indicators,
- per-layer linear probes for the `is-a` relation.

## Visual programme (what the user must be able to *see*)

1. **Situs graph** — the ontology itself, with nodes and is-a edges.
2. **Concept geometry** — concept vectors in global PCA 2D/3D; graph edges drawn
   between them; residual of the linear map shown as error vectors.
3. **Token trajectories** — residual stream of chosen sentences through layers,
   in the same PCA space; layer-by-layer motion, raw + 2D/3D.
4. **Raw dimensions** — heatmaps of residual states (tokens × dimensions) and
   real dimension slices (dim i vs dim j, 3D dim i/j/k), not only PCA.
5. **Component atlas** — attention head heatmaps, attention entropy; FFN hidden
   activation heatmaps and top units; how FFN separates/merges concepts.
6. **Layer similarity** — CKA matrix: what each layer preserves or rewrites.
7. **Logit lens** — what the residual stream "says" at every layer.
8. **Where is `cat is a animal`?** — probes, relation directions, and causal
   steering curves (add / ablate the is-a direction and watch `mammal`/`animal`
   probability move).
9. **Raw data access** — download the complete JSON used to draw every plot.

## Mathematical presentation

Every method card has a LaTeX formula rendered with KaTeX. Right-clicking a
formula opens a custom menu that shows the exact raw LaTeX and a copy action.
Fallback: if KaTeX is unavailable the raw formula is displayed in monospace.

## Iteration log (critique → improvement)

All 25 stages were executed. The short notes below record the critique that
drove each change, not just the feature.

- [x] 01 Foundation: `forward_capture` records residual streams, attention,
  pre/post-GELU FFN, final norm and logits.
- [x] 02 Naive PCA plot; critique: points without temporal order or identity.
- [x] 03 Add token trajectories + stream colouring; critique: spaghetti → dim
  unselected streams, ring the selected stream, label only there.
- [x] 04 Add concept graph overlay; critique: too much at once → split panes.
- [x] 05 Split into Geometry / Trajectories / Heads & FFN / Evidence / Raw /
  Live trace.
- [x] 06 Add raw residual heatmaps; critique: values unreadable → colourbar,
  tooltip, row/column sampling.
- [x] 07 Diverging colour scale for signed residual values; sequential scales
  for attention, FFN and CKA.
- [x] 08 Add 3D PCA; critique: a static 3D view is a lie → drag rotation,
  depth sorting and perspective.
- [x] 09 Real-dimension 2D/3D slice with independent x/y/z selectors.
- [x] 10 Attention head heatmaps; critique: one head hides the circuit →
  prompt/block/head selectors + last-query row for all heads.
- [x] 11 FFN activation atlas; critique: dense wall of numbers → top units and
  a token geometry in FFN space.
- [x] 12 CKA layer matrix with interpretation and formula.
- [x] 13 Logit lens table with per-cell probability shading.
- [x] 14 Linearity metrics: relation concentration, 5-fold CV diagonal R²,
  leave-one-out centroid probe, majority baseline, structural Spearman ρ.
- [x] 15 Causal steering curves with a selected stream and all-stream
  background curves.
- [x] 16 Per-edge residual overlay: dashed segment from `h(child)+d` to
  `h(parent)` makes the linear homomorphism error visible.
- [x] 17 Explicit taxonomy chain: `cat → mammal → animal → thing` next-token
  probabilities across every stream.
- [x] 18 Live prediction trace: last-position residual stream per generated
  token, logit lens, residual norms, final-token attention, top FFN units.
- [x] 19 Raw data access: download JSON, copy JSON, preview, method citations.
- [x] 20 KaTeX formulas plus right-click raw-LaTeX menu; offline fallback.
- [x] 21 Static report embeds the final analysis snapshot and disables
  server-only controls.
- [x] 22 Clarity pass: empty states, caveat notes, baseline phrasing, legends.
- [x] 23 Visual pass: dark publication palette, consistent cards, responsive
  single-column fallback, no horizontal overflow at 720 px.
- [x] 24 Honesty pass: tiny-model caveat, baseline comparison, global-direction
  caveat, all metrics downloadable.
- [x] 25 End-to-end validation with Playwright: geometry, 3D drag, dimension
  slices, attention/FFN/CKA, evidence/chain, raw pane, math menu, live trace,
  offline KaTeX fallback, mobile layout.

## As-built summary

- Backend in `worldllm.py`: `_forward_capture`, `_build_atlas`,
  `_trace_prediction`, `LiveWebDashboard.atlas()`, `/atlas`, traced `/predict`.
- Frontend in `worldllm.py`: `ATLAS_CSS`, `ATLAS_HTML`, `ATLAS_JS`, plus the
  Playground residual-stream panel.
- New tab: **Latent Atlas** (sidebar, group *Interpret*). The default sub-tab
  is **Objects ↔ internals**, a 1:1 correspondence table (real object ↔ raw
  fingerprint ↔ decoded word ↔ token-embedding cosine ↔ nearest other), with
  self-decode / parent-decode / token-alignment / parent-probe curves across
  streams. The Atlas now opens on the final stream and exposes the selected
  stream in a badge in the toolbar, the concept card, and the objects pane; the
  situs graph is explicitly labelled layer-free.
- Live endpoint `/atlas` caches by training step; static reports embed the
  final snapshot as `window.__ATLAS_DATA__`.
- The residual monitor is part of every Playground prediction and has its own
  Atlas sub-tab.
- **Arrows: ontology → internals** sub-tab: five explicit arrow views —
  bipartite ontology↔internal map (hover nearest-neighbour/preservation),
  soft-flow ribbons to internal clusters (K selector), is-a operator quiver
  (true / learned / residual + alignment summary), per-object layer fan
  (child→parent arrows + parent-cosine curve), and radial token→concept
  attribution arrows with top-contributor list. This is the most direct answer
  to “show me the arrows from ontology states to internal states”.
- **Behavior & surgery** sub-tab: behavioural world-model audit over every
  ontology edge (predicted vs true edges, confusion matrix, model-belief
  graph), concept-direction surgery per layer, internal single-linkage
  dendrogram, and decodability-vs-causality scatter. These are deliberately
  different from activation probing: they ask what the model *does*, not only
  what its states contain.
- **World-model lab** sub-tab: internal k-NN graph vs ontology, counterfactual
  relation matrix, precision@k, graph-distance margins, causal zero-ablation of
  layers and heads, effective rank + TwoNN intrinsic dimension, Procrustes
  alignment to final stream and graph spectrum, representation-vs-graph-distance
  scatter, residual write decomposition, and attention rollout. Plus direct
  logit attribution in Evidence, tuned-lens vs logit-lens, and head-role
  fingerprints in Heads & FFN. This directly tests the "world model" claim:
  does the internal geometry preserve graph distances, and which components
  causally carry a relation?
- Validation: `python3 -m py_compile worldllm.py generate_ontology_50.py`;
  Playwright/Chromium smoke test over all six Atlas sub-tabs, 3D drag,
  dimension slices, attention/FFN/CKA, evidence/chain, raw pane, right-click
  math menu, live trace, offline KaTeX fallback and a 720 px mobile viewport —
  zero console/page errors, no horizontal overflow.
- Warm start / resume (added after a second research pass):
  `--resume` now auto-selects the latest run when `--run` is omitted;
  `--init-run` and `--init-from` start a **new** run from an existing native
  checkpoint, copy compatible transformer tensors, remap token embeddings by
  token string, resize position embeddings, reset the optimizer, and record
  `warm_start`, `init_from`, `init_step` and remap statistics in `config.json`.
  Research anchors: PyTorch *Saving and Loading Models* (warm-starting with
  `strict=False`, optimizer reset), Hugging Face *Fine-tuning* (`from_pretrained`
  then continue training), and the same checkpoint contract used by the Atlas.

## Remaining limitations / next ideas

- Per-edge steering (one direction per relation) is not yet implemented; the
  current steering uses the mean over all is-a edges.
- KaTeX is CDN-loaded; offline mode falls back to readable raw LaTeX.
- A truly trained checkpoint is needed for meaningful probe numbers; the
  instrument is intentionally honest about random-model baselines.
- Attention rollout / circuit patching would be a natural next layer.
- External PyTorch/Hugging Face checkpoints are not directly loadable; the native
  worldllm checkpoint format is required. An optional converter could be added.

## Stage 2 — semantic corrections + network localization

- **Semantic fix:** `not every X is Y` is true whenever Y is not an ancestor
  of X (including disjoint and descendant cases); it is false only when Y is X
  or an ancestor of X. This fixes the pathological example
  `not every mammal is a nose`, which is logically true.
- **Clickable situs:** every ontology node in the graph becomes a focus point.
  Clicking it sets `focusNode`, highlights the node and its correspondences in
  the bipartite map, concept PCA, layer fan and localization panel.
- **Network localization:** for the focused concept, show per-layer
  residual-neuron profiles (top dimensions), MLP-unit profiles (top hidden
  units), the nearest internal concept per layer, and a layer × concept
  co-activation heatmap. This answers “where is this concept, and which neurons
  carry it?”.
- **Visual language:** selected concept is ringed/pulsed in every view; top
  neurons and units are shown as glowing cells; layer rows make it visible
  whether a concept is concentrated in the second/fifth layer or distributed.
- **Implemented:** `concept_mlp_vectors` in the atlas payload, clickable SVG
  nodes in the situs and behavioural graphs, `Network localization` card in
  Geometry, and automatic focus synchronization across Concept PCA, Objects,
  World-model lab, Arrows and Behaviour views.
- **Regression:** 800 sampled `not every` sentences and 2,000 random corpus
  sentences all evaluate true after the semantic fix; `not every mammal is a
  nose` now correctly evaluates true.
- **Milestones / control:** automatic milestones for spacing, 8/15/22/27 of 30
  correct sentences and validation-loss thresholds; stored atlas + parameter,
  activation and TDA stats; A/B comparison; joint-PCA and raw-dimension
  geometry with A→B arrows; English clickable narrative; milestone prompt
  testing. Control tab pauses/resumes, caps CPU affinity, caps process memory,
  saves milestones, and “Update now” writes `dashboard_state.json` plus a full
  `latest_snapshot.json`.

## Stage 3 — ontology regeneration and data-size control

- `worldllm.py train --recreate_ontology_file 5mb` (also
  `--recreate-ontology-file`) parses `500kb`, `5mb`, `1gb` or a raw byte count.
- It regenerates the ontology file used by the run **before** tokenization and
  training. If the file is already within ~5 % of the target and the
  `.ontology.json` sidecar exists, regeneration is skipped.
- The generator is auto-detected from the filename (`*50*` →
  `generate_ontology_50.py`, `*small*` → `generate_ontology_small.py`,
  otherwise `generate_ontology_world.py`); `--ontology-generator PATH`
  overrides it.
- `./start_test_run` forwards the flag unchanged, so
  `./start_test_run --data ontology_world_50.txt --epochs=1000
  --recreate_ontology_file=5mb` works as requested.

## Stage 4 — LAN-visible dashboard

- The live dashboard now binds to `0.0.0.0` by default (`--web-host`), prints
  the localhost URL, discovered LAN IPv4 URLs and the detected public/WAN IP,
  and shows a security warning because there is no authentication. The public
  URL additionally needs router port forwarding / firewall opening.
- `--web-host 127.0.0.1` restores local-only behavior. Control endpoints
  (pause, milestone save, resource caps, predictions) share the same binding,
  so firewall/trusted-network caution is required.

## Stage 5 — visual polish

- Global theme pass: softer panel shadows, accent bars on card headings, hover
  lift on KPI/cards/milestone chips, consistent focus rings, refined sidebar,
  topbar and button gradients.
- Plot pass: line charts now have gradient area fills, glow, dots, zero lines,
  y-axis labels and hover tooltips; bar charts have rounded bars, value labels
  and hover; heatmaps have cell gaps, rounded frames and mid-point colorbar
  labels; the loss/accuracy SVGs have area fills, last-point markers and cleaner
  axes.
- `esc` alias avoids the classic `h` shadowing bug between the HTML escaper and
  canvas height in all plotting functions.

## Stage 6 — ETA and 100-sentence content-quality check

- The Overview now has a **schedule · ETA** panel: overall ETA, next-epoch ETA,
  next content-quality-check ETA and next-eval ETA, each with a progress bar,
  remaining-step text and paused/finished state. The topbar also has an `eta`
  chip.
- Content quality is now a balanced **100-sentence suite** built from the
  ontology (`is_a`, `not_a`, `not_every`, `can_verb`, `can_see`); `--quality-count`
  controls the size. It drives the semantic ring, semantic table and new
  quality milestones (`quality_25/50/75/90`).
- Live examples remain a separate 30-prompt stream (`--sample-count`).

## Stage 7 — milestones on the loss plot

- The dashboard state now carries the stored milestone list. The sidebar mini
  loss plot and the large loss plot mark every milestone with a gold diamond and
  a dashed vertical step line; hovering a diamond shows its label and step.
- The Plots tab has a milestone panel listing every stored milestone with step,
  content quality, spacing, β1 and effective rank.
- This is wired both for live updates and “Update now”; static reports keep the
  markers from the last snapshot.

## Stage 8 — in-file GPU backend

- No separate backend file: `TorchWorldModel` / `TorchTrainer` live inside
  `worldllm.py`, wrapped in an optional `TORCH_AVAILABLE` block.
- `--device auto` detects CUDA/MPS through PyTorch; if a GPU is present but
  PyTorch is missing, the bootstrap installs it once. The NumPy parameters are
  mirrored after every step, so dashboards, Atlas, sampling and checkpoints are
  unchanged.
- On CPU-only machines (including this one) the code path is exactly the old
  autograd + NumPy backend. `--device cpu` forces it.
- Environment controls: `WORLDLLM_TORCH_INDEX`, `WORLDLLM_NO_GPU_BOOTSTRAP`.
- Bootstrap bug fixed: GPU/PyTorch installation now also runs when the base
  dependencies were already present (previously the early `_deps_available()`
  return skipped it). `python3 worldllm.py doctor` prints torch/CUDA/backend
  diagnostics.
- `enable_gpu.sh` provides a one-command fix: recreates the venv with Python
  3.12, installs torch from cu128/cu126/cu124 (or `WORLDLLM_TORCH_INDEX`), runs a
  CUDA matmul smoke test and then `worldllm.py doctor`.
- GPU enforcement and verification: nvidia-smi enumeration, torch/CUDA device
  count/name/VRAM/capability, GPU tensor smoke test, parameter-device assertion,
  first-step loss/grad/memory verification, dashboard device/GPU-memory chips,
  `GPU NOT ACTIVE` warning, and `--require-gpu` (auto-added by
  `start_test_run` when nvidia-smi exists).

## Stage 9 — extended checks and test tooling

- Content-quality suite expanded to ten categories: is-a, not-a, not-every,
  can, can-see, can-not, has, property, chain/transitivity and conditional.
- Results now carry a category. The Semantic tab renders per-category accuracy
  bars and a category column in the full table. Terminal tables include the
  category too.
- New `worldllm.py test --run ... --checkpoint best` command prints overall
  accuracy, per-category accuracy and the first failing checks.
- Fixed correctness counting for examples and 5-tuples results.

## Stage 10 — multiple candidate paths

- Semantic checks now evaluate the model's **top-5 word candidates** per prompt,
  not only the greedy argmax. Results carry per-candidate token/probability/
  correctness plus a top5-any-correct flag.
- Dashboard category cards show both top-1 and top-5 accuracy; the semantic
  table has a top-5 path column with green/rose candidate badges.
- Live examples also include the top-5 next-word branches with probabilities.
- Terminal test/sample tables and the `test` command show the top-5 column and
  overall top1/top5 scores.

## Stage 11 — one-cycle learning rate

- New default `--lr-schedule onecycle`: LR rises linearly for the first 30% of
  the run, then cosine-decays to `--min-lr`.
- `start_test_run` now uses one-cycle LR, so the plotted curve visibly rises
  and then falls instead of staying near the peak for most of a long run.
- Verified on a 60-step run: `5.6e-5 → 9.9e-4 → 4.6e-4 → 1.0e-4`.
- Other schedules (`cosine`, `linear`, `constant`, `step`, `plateau`) remain
  available and use the fixed `--warmup` argument.

## Stage 12 — readable milestone comparison

- Replaced the word-by-word clickable narrative (which produced uneven visual
  spacing) with normal prose cards and an explicit **evidence** button.
- Added a comparison-window overview: A/B step, label, kind and elapsed time.
- Added a **why this milestone exists** section: automatic threshold, manual
  snapshot, multiple simultaneous conditions, and time between snapshots.
- Added **likely drivers** heuristics: LR decay/increase, validation-loss
  movement, parent-axis vs local-neighbour reorganisation, quality↔spacing
  coupling, manifold simplification, and graph-alignment changes.
- Added a caveat that milestones do not store data order, curriculum stage or
  hyperparameter edits, so the report never overclaims causality.
- The metric table now renders the report's formatted deltas (percentages,
  points, LR, loss, β1, effective rank) with green/rose tone badges.

## Stage 13 — interactive plots and training health

- Loss/LR/semantic/big-picture plots have hover hit points, labelled milestone
  diamonds, wheel zoom, drag pan, double-click/R reset.
- Overview adds a loss-stagnation diagnosis with a recent-window slope, best
  step distance, and concrete actions (best checkpoint, regularisation, LR
  phase, capacity, batch, data/curriculum).
- Model summary is now a nested HTML module table with visual indentation,
  parameter counts and share bars instead of a preformatted tree.

## Stage 14 — model-side reconstruction and grid topology

- Objects tab: token-embedding PCA with direction arrows, nearest-token table,
  optional Voronoi map.
- World tab: model-only ontology reconstruction from the relation matrix next
  to the real graph; linear ridge and nonlinear MLP parent-probe lab.
- Arrows tab: explicit “how to read” guide.
- New Grid topology tab: 3-D residual grid, cumulative block pushforward,
  Rips β0/β1, approximate H1 barcodes, persistence landscapes, milestone
  comparison.
- Playground: top-5 visual branch tree; logit lens uses a dark-blue→gold
  probability scale with contrast-aware text.
- Semantic checker: premise/conclusion chain handling, pronoun resolution,
  unknown-concept state, negated conclusions.
- Ontology generator: no pronouns/`so`, clause-registered truth validation,
  optional `and` joining only.

## Stage 15 — real end-to-end hardening

- Fresh generated ontology, fresh CPU training run and live browser test.
- Real HTTP checks for atlas, prediction branches, grid topology, probes,
  milestone comparison and static report.
- Fixed live UX: lower default reconstruction threshold, explicit probe/grid
  loading states, disabled run buttons while computing, faster grid default.
- Verified no JS page errors in live model pages and regenerated static report.

## Stage 16 — random ontology sequences

- New `Random tests` tab and `worldllm.py random` command.
- Targets are sampled from true ontology facts (is-a, not-a, can, cannot, has,
  property), optionally joined with `and`, and re-validated before use.
- Two checks per target: cloze top-1/top-5 validity and full sampled-generation
  truth.
- Fixed context parsing for `and`-joined corpus sentences, which previously
  produced object phrases like “and a fish can see a plant”.
- Fixed `test`/`random` data-path fallback to the run's saved config.

## Stage 17 — all-dims grids and full relation probes

- Grid topology has two modes: selected 2–3 dimensions (direct output plot) and
  all embedding dimensions (coordinate sweep, PCA display).
- Replaced approximate H1 intervals with exact Rips persistence (H0/H1) using a
  GF(2) boundary-matrix reduction on a deterministic farthest-point sample.
- Probe lab now trains linear and nonlinear probes for all usable ontology
  relations, with human-readable explanations and confusion matrices.

## Stage 18 — thing-only random tests and internal graph extraction

- Random tests exclude adjective/property targets; only entity relations are
  sampled.
- Random results are compact and distinguish “target true by graph” from
  “model continuation true/false”.
- World-model lab now includes an explicit internal graph extraction: real
  ontology graph vs. kNN graph built only from internal concept vectors, with
  force/PCA layouts and precision/recall.
- Fixed edge normalization that previously hid all real ontology edges from the
  extraction statistics.

## Stage 19 — fast automated ontology/checker suite

- Added `tests/test_semantic_alignment.py`, generating a fresh corpus and
  checking thousands of true/false cases against the same checker used by the app.
- Coverage includes is-a closure, disjointness matrix, capabilities, possession,
  properties, pronoun chains, unknown-premise conditionals and 1,500 random
  graph-true targets.
- Added `.githooks/pre-commit` and a GitHub Actions workflow.
- Playground now treats prompts ending in `.`/`!`/`?` as check-only and reports
  `conditional` when a premise is unknown but the conclusion is entailed.

## Stage 20 — ontology-valid examples and random-test hygiene

- Playground quick prompts are now generated from the active ontology instead of
  hard-coded examples.
- Live examples and CLI sampling use the same graph-derived prompt builder.
- Random tests exclude adjective/property targets and expose the true target
  separately from the model’s continuation.
- The automated suite checks that clickable prompts only use real concepts.

## Stage 21 — resume continuity

- Resume now hydrates examples, semantic results/history and latest metrics from
  `dashboard_state.json` before the first render.
- Missing/incomplete state triggers an immediate fresh sample + semantic check.
- Verified on a real resumed run: no “waiting for the first sample/check” state.

## Stage 22 — example prompt repertoire

- Removed capability (`can`) prompts from generated examples and quick prompts;
  they require a verb, which is not part of the desired example repertoire.
- Resumed examples are filtered so old `can` prompts do not reappear.
- Test suite asserts no clickable prompt contains `can`.

## Stage 23 — combined layer-motion plot

- Grid topology now renders a single input→layer→layer movement plot with
  directional arrows, layer colouring and selectable movement-point count.
- The output of layer n is explicitly the start of the n→n+1 segment.
- Shared PCA in all-dims mode keeps every layer in one coordinate system.

## Stage 24 — internal graph scaling

- Replaced max-absolute force-layout scaling with robust 4th/96th percentile
  normalization.
- This prevents a single outlier from collapsing the useful internal graph into
  a tiny top-left cluster.
- Verified the rendered graph spans almost the full canvas.

## Stage 25 — route persistence and seamless updates

- URL hash stores the active main tab / Atlas subtab; reload restores it.
- Sidebar shows the build hash; `/state` carries the same version.
- Browser auto-reloads on version mismatch.
- Training detects source changes, saves a checkpoint, shuts down the dashboard
  and re-execs with `--resume` on the same run/port.
- `--no-auto-reload` opts out; live-tested end-to-end.

## Stage 26 — global search and adjacency matrices

- Added a top-bar search with keyboard navigation and aliases for analysis views.
- Search results switch the main tab/Atlas subtab, update the hash and highlight
  the target card.
- Added adjacency heatmaps for the real graph, residual kNN, MLP activation kNN
  and behavioural parent probabilities.

## Stage 27 — adjacency matrix options

- Expanded adjacency analysis to eight labelled matrices covering real graph,
  symmetric/directed residual kNN, MLP activations, model probabilities/top-1,
  residual-minus-real and cross-layer mean.
- Added stream/layer and k-neighbour controls.
- Search navigation auto-loads the Atlas snapshot before focusing the card.

## Stage 28 — adjacency ordering

- Added shared hierarchy / alphabetical / PCA ordering across all adjacency
  matrices.
- Added real is-a closure and graph-distance ≤2 matrices.
- Ten labelled matrices now expose direct graph structure, internal kNN,
  MLP-neuron structure and model read-out side by side.

## Stage 29 — semantic continuation for negators

- Semantic checks now complete a predicted negator/partial clause until a dot or
  `and` and validate the full ontology statement.
- Candidate completions are exposed in the UI as hover titles.
- This avoids treating `not` as a wrong standalone next-word prediction.

## Stage 30 — braid analysis

- Added a token-strand braid view with layer/time as a new dimension.
- Computes real high-dimensional moves, paths, norms and separations; PCA is
  used only for the 3-D/2-D visualisation.
- Projected crossing events, token paths and per-layer tables are shown with a
  layperson explanation and a projection-dependence caveat.

## Stage 31 — GUI git pull

- Added a top-bar Git pull button using `git pull --ff-only` in the script repo.
- Added a modal spinner/status overlay for success, up-to-date and error paths.
- Changed pulls wait for the new `/state` build version before reloading the same
  hash route.

## Stage 32 — left search and plot navigation

- Moved global search into the far-left sidebar and expanded its index.
- Clicking the sidebar mini loss plot opens the full Plots tab.
- Search results still auto-load Atlas when needed and preserve the hash route.

## Stage 33 — reliable pull restart

- Git pull now explicitly requests a training reload when files changed.
- Reload requests are checked every step and inside the paused loop.
- Negator semantic completion is restricted to negator/connector tokens, avoiding
  long step-0 sampling stalls that delayed auto-reload.

## Stage 34 — semantic failure-first UI

- Semantic checks now show wrong sentences at the top in a dedicated section.
- Correct checks are collapsed separately; counts for correct/wrong/total and
  top1/top5 sit directly under the score.
- Category bars remain below the tables.

## Stage 35 — restart argument fix

- Fixed `_auto_reload_argv` treating boolean `--resume` as if it consumed the
  next argument, which swallowed `--run` and left the run id as a stray
  positional argument (`unrecognized arguments: 002`).
- Added a regression test for `--resume --run 002`.

## Stage 36 — wrongness severity ordering

- Wrong semantic rows are sorted by wrong top-5 count, then wrong probability
  mass, then prompt alphabetically.
- Wrong rows display their wrong-candidate count and probability mass.

## Stage 37 — legacy restart compatibility

- `main()` now ignores a stray duplicated run id produced by older restart
  command builders, while still rejecting genuinely unknown arguments.
- Added regression test for `--resume --run 002 002`.

## Stage 38 — server GUID and readiness

- Every server instance gets a unique GUID, exposed in the page, `/health` and
  `/state`.
- Added `/health` with readiness, self-test verification, version, run, step and
  pid; server verifies itself after binding.
- Browser and Git pull only reload after the new server is verified/ready and
  its GUID differs; timeout leaves the page alone and reports an error.

## Stage 39 — Prolog mode and executable deductive probing

- Added `prolog_world.py` with a dependency-free valid consistent Prolog
  generator (simple atoms `a`, `b`, `c`, `kante/2` facts, `pfad/2` rules),
  syntax/logical-consistency validation, ontology conversion, an honest
  built-in definite-clause interpreter and corpus/query helpers.
- Added global `--prolog` switch and standalone `prolog` CLI; arbitrary program
  counts, deterministic seeds and reasoning depth up to 22 (ProloNg-style
  long-horizon probing, arXiv:2610.11592).
- `train --prolog` auto-generates a Prolog corpus and tokenizer, stores the
  dictionary/sidecar/config dict, and uses executed Prolog answers as ground
  truth for next-token prediction checks (proof-extension view of next-token
  prediction, arXiv:2608.08145).
- Dashboard gained a Prolog tab with a graph-theoretic ↔ Prolog switch, live
  generation/execution, model-prediction comparison and static snapshot support.

## Open questions / risks

- Tiny model may not encode much; be honest and show random-model baseline.
- Word-char tokenizer means spaces are tokens; all positions must be labelled.
- Global PCA can hide layer-specific geometry; offer per-layer toggle later.
- KaTeX is CDN-loaded; need graceful fallback for offline use.
- Full raw JSON can be large; keep prompts bounded (8 prompts, ≤ 32 tokens).
- Static report must embed the last analysis snapshot, not re-fetch.
