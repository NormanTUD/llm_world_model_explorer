# World-model explorer — next work

This file is the persistent plan for the UX / analysis pass. Keep it in sync
with the opencode todo list.

## 1. Plot interaction

- [x] Loss / LR / semantic / big-picture plots support mouse hover.
- [x] Hover shows exact step, metric value and the milestone label at that step.
- [x] Wheel / drag zoom and pan, with a visible reset button and keyboard reset.
- [x] Milestones render as labelled markers (not anonymous diamonds).
- [x] Semantic-accuracy plot gets the same hover/zoom/milestone behaviour.
- [x] Big-picture plot shows all saved milestones with labels and hover details.

## 2. Training health

- [x] Detect loss stagnation from recent train/val history.
- [x] Report patience, slope, noise and best step.
- [x] Suggest concrete actions: LR, batch size, data/curriculum, model width/depth,
      regularisation, restart from best, more steps.
- [x] Show the diagnosis in the dashboard and terminal summary.

## 3. Model summary

- [x] Replace the preformatted model block with a real HTML table.
- [x] Nested module rows with visual indentation and connector lines.
- [x] Show shape, parameter count, activation and notes per submodule.
- [x] Keep the copy-friendly plain-text/JSON fallback in Config/raw data.

## 4. Playground + logit lens

- [x] Playground shows several candidate continuation paths visually.
- [x] Each branch shows probability, next tokens and a readable path.
- [x] Logit lens uses a perceptually meaningful colour scale for probability,
      not white/grey on blue.
- [x] Add a legend explaining the colour scale and why it is used.

## 5. Semantic correctness

- [x] Resolve `it` / `they` inside multi-clause sentences from the premise.
- [x] Handle `X is Y so it is Z` as premise + conclusion.
- [x] Mark each clause separately: premise false, conclusion valid/invalid.
- [x] Do not report the conclusion as “no matching fact” when it is entailed.
- [x] Add regression sentence `a whale is a mammal so it is an animal.` and
      variants to the quality tests.

## 6. Ontology generator

- [x] Remove `it` / pronoun templates.
- [x] Generate only graph-derived true statements.
- [x] Optionally join compatible statements with `and`; never change truth.
- [x] Validate every generated sentence against the graph before writing.
- [x] Keep deterministic, reproducible output and report rejected sentences.

## 7. Keyboard / focus UX

- [x] After changing a stream/block select, keep the control focused.
- [x] Arrow keys continue navigation on the same control.
- [x] Audit all selects/inputs for focus loss caused by re-rendering.
- [x] Add visible focus rings and keyboard hints.

## 8. Latent Atlas visualizations

- [x] PCA token-direction view with arrows and labels.
- [x] Nearest-token neighbourhood panels.
- [x] Optional Voronoi map of the selected 2-D projection.
- [x] Explain the arrows: ontology → internals graphs.
- [x] Add linear and nonlinear probe training (ontology known).
- [x] Reconstruct ontology from the internal world model only.
- [x] Show reconstructed vs real ontology side by side.

## 9. New grid-topology tab

- [x] Layer checkboxes.
- [x] Sample high-dimensional grids over selected dimensions.
- [x] Push samples through attention + FFN for selected layers.
- [x] Compute TDA (Betti, barcodes, landscapes, persistence summaries).
- [x] Compare the same construction between milestones.
- [x] Add explanations and hover details.

## Acceptance

- `python3 -m py_compile worldllm.py atlas_analysis.py generate_ontology_50.py`
- `bash -n start_test_run enable_gpu.sh`
- Static report + live report load without JS errors.
- Plot hover, zoom, milestone markers tested with Playwright.
- Semantic regression tests pass for pronoun/chain cases.
- Generator validation rejects any sentence not entailed by the ontology graph.


## Verification log

- `python3 -m py_compile worldllm.py atlas_analysis.py generate_ontology_50.py`
- `bash -n start_test_run enable_gpu.sh`
- Generated `/tmp/ontology_world_50.txt`: 499,992 bytes, 11,515 sentences,
  0 pronoun/`so` tokens, 0 false sentences when re-checked against the sidecar.
- Playwright: model tree table renders, 3 interactive plot wrappers, wheel zoom
  changes the SVG viewBox, probe returns linear/nonlinear results, token-PCA
  neighbours render, Voronoi toggle works, grid tab runs, playground shows the
  branch tree, focus stays on `atlas-world-layer` after arrow-key changes.
- `worldllm.py test --quality-count 12` still runs end-to-end.

## Real end-to-end run (2026-12-13)

- Fresh generator output: `/tmp/e2e/ontology_world_50.txt`, 499,992 bytes,
  11,515 sentences, 46 unique words, 0 pronoun/`so`, 0 false sentences.
- Fresh CPU training: 2 layers / 2 heads / 64 dims, 90 steps, live dashboard
  on port 8772, real milestones at step 0 and 30.
- Real live endpoints exercised through the browser: `/atlas`, `/predict`
  (5 branch roots, 30 rendered branch nodes), `/grid_info`, `/grid_topology`
  (2 layer cards, barcodes/landscapes), `/probe` (linear + MLP), `/milestones`,
  `/milestone_compare` (11 claims, 8 triggers, 11 deltas).
- New-code fixes verified live: reconstruction threshold default 0.01, probe
  loading placeholder, grid loading placeholder + button disable, grid default
  resolution 3, no JS page errors.
- Static report regenerated with the new code and exercised: model tree table,
  3 interactive charts with milestone labels, zoom, Atlas embedded data,
  reconstruction threshold 0.01, no JS page errors.
- `worldllm.py test --quality-count 12` runs end-to-end on the new run.

## 10. Random ontology sequences

- [x] Generate fresh graph-true targets, validated clause by clause.
- [x] Cloze mode: top-1/top-5 candidate validity against the ontology.
- [x] Generation mode: sample a continuation and check the whole sentence.
- [x] Live **Random tests** tab with seed, count, clause count and result table.
- [x] CLI `worldllm.py random ...` for saved runs.
- [x] Fixed semantic-context parsing so `and`-joined training sentences no
      longer leak whole clauses into `can_objects` / `property_facts`.
- [x] Fixed `test --run` data resolution to read the run's `config.json` when
      `--data` is omitted.

## 11. Grid modes, exact persistence, all-relation probes

- [x] Grid topology supports **selected 2–3 dims** and **all dims**.
- [x] Selected mode plots the selected output dimensions directly (2D or 3D).
- [x] All-dims mode uses a coordinate sweep over every embedding dimension and
      displays the result in PCA.
- [x] Replaced approximate Betti intervals with exact H0/H1 Rips persistence
      from a GF(2) boundary-matrix reduction (farthest-point sample ≤ 64).
- [x] Barcodes and landscapes now come from the real persistence intervals.
- [x] Probe lab trains every valid ontology relation: parent, depth, transitive
      is-a membership, can-verbs, possession and properties.
- [x] Each relation gets linear + nonlinear probes, stratified test split,
      English explanation, verdict and expandable confusion matrices.

## 12. Thing-only random tests and internal graph extraction

- [x] Random tests now sample only entity/thing relations: is-a, not-a, can,
      cannot, has. Adjective/property targets such as “hot”/“big” are excluded.
- [x] Random result table is compact: no duplicated prompt column; prompt is
      available on hover, target is explicitly marked “true by graph”.
- [x] Added **Internal graph extraction** in World-model lab: real ontology graph
      vs. kNN graph built only from internal concept vectors, force-directed or
      PCA layout, with precision/recall and graph-distance stats.
- [x] Clarified “Internal neighborhoods ↔ ontology”: nodes are ontology
      concepts, positions are PCA of internal residual concept vectors, and
      visible blocks are internal-similarity regions, not token/attention blocks.
- [x] Fixed real-edge normalization in internal graph extraction (edges are
      child→parent, so filtering by index order erased all real edges).

## 13. Fast semantic/ontology alignment test suite

- [x] `tests/test_semantic_alignment.py` generates a fresh true corpus and checks
      thousands of positive/negative cases in under two seconds.
- [x] Covers generated corpus, is-a closure, not-a matrix, capabilities,
      possession, properties, pronoun chains, unknown-premise conditional logic
      and 1,500 random graph-true targets.
- [x] `./.githooks/pre-commit` runs compile + suite; configured via
      `git config core.hooksPath .githooks`.
- [x] GitHub Actions workflow runs the same suite on every push/PR.
- [x] Playground complete-sentence prompts are now check-only: no extra word is
      generated, and unknown premise + valid conclusion shows as `conditional`,
      not `wrong`.

## 14. Ontology-valid clickable prompts

- [x] Playground quick prompts are fetched from `/ontology_prompts` and built
      from the active graph; hard-coded `whale` examples are removed.
- [x] Live examples and CLI sampling use graph-derived prompts when a semantic
      context exists.
- [x] Test suite asserts every clickable prompt uses only real concepts and that
      `whale` never appears in the 50-word world.

## 15. Resume dashboard state

- [x] Resuming a run hydrates `dashboard_state.json` examples, semantic results,
      semantic history and latest metrics before the first web render.
- [x] If the saved state is missing/incomplete, the resumed run generates a fresh
      sample + semantic check immediately, so Examples/Semantic never stay on
      “waiting for the first …”.
- [x] Verified live on a resumed real run: Examples shows step-60 examples and
      Semantic shows step-60 checks immediately.

## 16. Example-prompt repertoire cleanup

- [x] Removed `can` prompts from generated examples and clickable quick prompts,
      because they end before a verb and verbs are outside the desired example
      repertoire.
- [x] `DEFAULT_PROMPTS` is filtered to remove capability prompts as well.
- [x] Resumed dashboard state filters old `can` examples.
- [x] Test suite asserts no clickable prompt contains `can`.

## 17. One combined grid movement plot

- [x] Grid topology now shows one movement canvas from input through every
      selected layer, not only separate per-layer clouds.
- [x] Each segment is drawn as an arrow; the output of layer n starts the next
      segment into layer n+1.
- [x] Movement point count is selectable (8, 16, 32, 64, all).
- [x] Layer order is encoded by a blue→gold colour ramp; input points are grey.
- [x] All-dims mode uses one shared PCA for input and every layer, so the motion
      is visible in one coordinate system.

## 18. Internal graph canvas scale

- [x] Force-directed internal graph now uses robust percentile scaling instead of
      max-absolute scaling, so one outlier cannot squeeze the graph into a tiny
      top-left cluster.
- [x] Verified non-transparent content spans most of the canvas (418×403 of
      523×430 pixels on the test render).

## 19. Seamless update / restore view

- [x] Active main tab and Atlas subtab are encoded in the URL hash; reload
      restores `#examples`, `#atlas/world`, etc.
- [x] Sidebar shows a source/build hash (`window.__WORLLM_VERSION__`).
- [x] `/state` includes the version; browser reloads automatically when it
      changes, preserving the hash route.
- [x] Training detects source changes every 2 s, saves a checkpoint, shuts down
      the dashboard and re-execs with `--resume` on the same run/port.
- [x] `--no-auto-reload` disables the process restart.
- [x] Live-tested: source edit triggered checkpoint + re-exec + resumed server.

## 20. Global search and adjacency matrices

- [x] Top-bar search with `Ctrl/Cmd+K`; results switch tab/subtab and scroll to
      the target card.
- [x] Search aliases include adjacency matrix, internal graph extraction,
      relation probe lab, logit lens and grid movement.
- [x] Added adjacency-matrix card in World-model lab: real graph, residual kNN,
      MLP activation kNN and model parent probabilities, with hover heatmaps.
- [x] Search result navigation uses the same hash router, so the URL updates too.

## 21. Adjacency matrix options

- [x] Adjacency card now shows eight labelled matrices: real graph, symmetric
      residual kNN, directed residual kNN, MLP activation kNN, model parent
      probabilities, model top-1 graph, residual-minus-real difference, and mean
      residual kNN across layers.
- [x] Stream/layer selector and k-neighbour selector; changing them redraws the
      matrices and keeps focus.
- [x] Difference matrix explains rose = internal-only, blue = real-only.
- [x] Search “adjacency” now auto-loads the Atlas snapshot if needed.

## 22. Adjacency layout and ordering

- [x] Added hierarchy / alphabetical / PCA row-column ordering so graph
      structure is visible instead of appearing as random scattered cells.
- [x] Added real is-a closure and real graph-distance ≤2 matrices.
- [x] All ten matrices use the same order and labels; stream and k controls
      update titles and redraw in place.
- [x] Search “adjacency” auto-opens the World-model lab and auto-loads the
      Atlas snapshot if needed.

## 23. Semantic checks with negators

- [x] If a semantic probe predicts `not` (or another incomplete continuation),
      the debug/semantic path generates until a dot or `and` and evaluates the
      full clause with `evaluate_text`.
- [x] Top-1 and top-5 candidates carry the completed continuation, so a bare
      `not` is no longer judged as the whole answer.
- [x] Exposed candidate completions as hover titles in the semantic table.

## 24. Braid analysis tab

- [x] New **Braid analysis** tab with token strands and layer as time.
- [x] Computes real high-dimensional residual distances, speeds, paths,
      per-layer norms/pair distances, and PC1-order crossing events.
- [x] Displays 3-D PCA+time braid, 2-D PC1-vs-time braid, crossing table, token
      path table and layer table.
- [x] Plain-English explanation of strands, time, crossings and projection limits.
- [x] Search entry for braid/token/time/PCA.

## 25. GUI git pull

- [x] Top-bar **Git pull** button runs `git pull --ff-only` in the script repo.
- [x] Overlay shows spinner, pull output, “Already up to date”, or clear failure
      text (dirty tree, offline, no git).
- [x] After changes, waits for `/state` to report the new build, then reloads the
      same hash view automatically.
- [x] Verified up-to-date path, error-safe rendering and reload-on-change path.

## 26. Left-sidebar search and clickable mini plot

- [x] Global search moved to the far-left sidebar; top-bar duplicate removed.
- [x] Search index expanded to config, reconstruction, relation matrix, braid
      plots and playground output.
- [x] Sidebar mini loss plot is clickable and opens the Plots tab.
- [x] Verified search from sidebar navigates to Braid analysis and preserves hash.

## 27. Git pull restart reliability

- [x] `/git_pull` now explicitly requests training reload when files changed.
- [x] Training checks the reload request at every step and while paused.
- [x] Semantic completion for negators is limited to negator/connector tokens,
      so step-0 sampling no longer blocks auto-reload for minutes.
- [x] Live-tested source-change restart: checkpoint saved, process re-executed,
      same run/port resumed from the saved step.

## 28. Client disconnect noise

- [x] HTTP GET/POST writes catch `BrokenPipeError`, `ConnectionResetError` and
      `ConnectionAbortedError` instead of printing request-thread tracebacks.
- [x] Added a quiet `ThreadingHTTPServer` subclass for any remaining client
      disconnect errors.

## 29. Real git-pull restart verification

- [x] Verified with a temporary git remote: pulled a new commit through
      `/git_pull` during training.
- [x] Shell log shows: `reload requested`, checkpoint save, old instance stopped,
      new instance started with `--resume`, and `New instance is active`.
- [x] `/state` reports the new build version on the same run/port.

## 30. Semantic table readability

- [x] Semantic checks now list **wrong sentences first** with their own section.
- [x] Correct checks are in a separate collapsible block (open automatically when
      there are no wrong checks).
- [x] Summary shows top1/top5 correct counts plus explicit correct/wrong/total
      badges.
- [x] Category bars remain below the wrong-first table.

## 31. Fix auto-reload CLI argument rebuild

- [x] `--resume` is treated as a boolean flag when rebuilding restart argv,
      not as a value-taking flag that swallows the following `--run`.
- [x] Prevents the re-exec command from containing a stray `002` and failing
      with `unrecognized arguments: 002`.
- [x] Added regression test covering `--resume --run 002`.

## 32. Semantic wrongness ordering

- [x] Wrong semantic checks are sorted by number of wrong top-5 candidates
      (most wrong first), then by total probability mass on wrong candidates,
      then alphabetically by prompt.
- [x] Each wrong row shows `wrong top5: N/5 · P%`.
- [x] Added regression coverage for the ordering.

## 33. Legacy restart-command compatibility

- [x] Restart argv now distinguishes value flags from boolean flags.
- [x] `main()` tolerates a stray duplicated run id from older restart commands
      by ignoring an unknown token equal to `--run <id>`.
- [x] Added parser regression coverage for a legacy `... --run 002 002` command.

## 34. Server identity + readiness gate

- [x] Each server instance gets a random `server_guid`; it appears in the page,
      `/health` and `/state`.
- [x] `/health` exposes `ok`, `ready`, `server_verified`, `server_guid`, version,
      run id, step and pid.
- [x] Server performs a local `/health` self-test after binding and verifies its
      own GUID before marking the instance verified.
- [x] Browser reload waits for `ready` + `server_verified` and a new GUID/version;
      Git pull waits for the new instance and does not reload on timeout.


## 35. Prolog mode: valid programs, execution and prediction

- [x] Added `prolog_world.py`: simple-atom (`a`, `b`, `c`, …) acyclic program
      generator with `kante/2` facts and `pfad/2` rules, arbitrary `--count`,
      deterministic `--seed`, configurable `--depth` up to 22.
- [x] Added syntax/consistency validation: safe rules, consistent arities,
      ground simple-atom facts, no self-loops/cycles/duplicates, no obvious
      contradictory facts; `pfad/2` recursion terminates on the acyclic graph.
- [x] Added built-in definite-clause Prolog engine with exact `true.`/`false.`
      and all variable bindings; generated programs are SWI-Prolog compatible
      and the engine subset limitation is documented honestly.
- [x] Added `worldllm.py prolog` CLI for program generation, ontology
      conversion, exact query execution and optional model prediction
      (`--run`).
- [x] Added `--prolog` flag anywhere (before/after subcommand) and Prolog
      tokenizer preserving case and `:-`/`?-` symbols.
- [x] `train --prolog` generates a deterministic Prolog corpus + `.prolog.json`
      sidecar (or converts `--data` ontology / accepts `.pl`), disables
      curriculum reordering, sets `train.prolog=true`, writes the Prolog dict
      into `config.json` and `run_<id>/prolog/`.
- [x] Prolog semantic checks/examples/random tests execute real Prolog queries
      and compare them with model next-token predictions (first token top-1/top5
      and generated continuation).
- [x] Added Prolog dashboard tab with graph-theoretic ↔ Prolog switch, loading
      state, dictionary/consistency display, executed answers, model prediction
      comparison, live `/prolog` GET/POST and static embedded snapshot.
- [x] Added `tests/test_prolog.py` covering sample program, invalid/cyclic
      rejection, deterministic generation, depth 22 execution, corpus sidecar
      roundtrip, model-answer checking, tokenizer, parser flags, config dict and
      artifacts.
- [x] Verified compile, unit suite, Prolog CLI, short Prolog training runs
      (random corpus and ontology conversion), Prolog `sample`/`check`/`test`/
      `random`, live HTTP `/prolog` GET/POST and static report embedding.
