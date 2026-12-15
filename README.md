# worldllm

A small, self-bootstrapping world-model trainer for `world.txt`.

It uses a decoder-only transformer implemented with **autograd + NumPy** and runs on Alpine/musl and other systems without a glibc PyTorch build. If a GPU is available, the same script can automatically switch to an optional **PyTorch CUDA/MPS** backend; otherwise it stays on the NumPy CPU path. On the first run it creates `.venv-worldllm` with **uv**, installs the dependencies, and transparently restarts itself.

## Quick start

```bash
python3 worldllm.py --help
```

```bash
python3 worldllm.py train --run smoke --steps 20 --batch 8 --block-size 32 --layers 1 --heads 2 --dims 32 --mlp-mult 2 --warmup 2 --eval-interval 10 --sample-interval 10 --save-interval 10 --log-interval 1
```

Switch the whole pipeline to valid, logically consistent Prolog programs with
one flag (or use the standalone Prolog generator):

```bash
python3 worldllm.py prolog --count 5 --seed 1337 --depth 4 --out /tmp/prolog-programs
python3 worldllm.py prolog --count 1 --out /tmp/prolog.pl --query "pfad(a, e)"
python3 worldllm.py train --run plog --prolog --steps 100 --batch-size 8 --block-size 64 --layers 2 --heads 2 --dims 64 --no-plot
python3 worldllm.py prolog --run plog --count 2 --query "pfad(a, e)"
```

The terminal live view is intentionally compact: it shows **loss + step/epoch + progress**. Everything else is in the live browser dashboard, which is much richer and updates live without reload:

- full `model.summary()` table and architecture tree,
- structured per-layer table with heads, head dimension, QKV/projection shapes, MLP shapes and parameter counts,
- complete model and training configuration,
- loss and learning-rate plots,
- all live inference examples with ontology checks and clause breakdowns,
- the complete semantic correctness table,
- training metrics with loss trend, best value, best step, LR, grad, tokens/s, tokens seen, elapsed and semantic accuracy.

The model is random at first. The examples look like gibberish early on and improve as training continues. That is intentional: you can watch the world model form. Examples refresh every **50 steps** by default; lower `--sample-interval` for faster updates, and use a lower `--sample-temperature` (e.g. `0.3`) for more deterministic output.

The initial model summary, training configuration and browser URL stay in the shell scrollback. Below that, a compact live panel updates in place with loss and step/epoch. The browser dashboard updates live in parallel. After training, the full details are in the static report and all important final metrics are printed once in the terminal.

If you omit `--run`, the trainer automatically picks the next free run number: `001`, `002`, `003`, ...

## One-command start script

`./start_test_run` clears the terminal and starts a tuned 3-layer / 4-head / 128-dim run on `ontology_world_50.txt`, with a ~500 KB curriculum corpus, content-weighted loss, simple-to-complex curriculum, one-cycle LR (rise for 30% of the run, then cosine decay) and automatic GPU detection. It passes `--run auto` by default, so every invocation creates the next free run.

Load an existing model through the start script:

```bash
# Continue the SAME run, including optimizer state and step counter
./start_test_run --resume --run 001

# Start a NEW run from an existing model, with a fresh optimizer/step counter
./start_test_run --init-run 001 --epochs 30

# Same, but from a checkpoint path and using the best checkpoint
./start_test_run --init-from runs/run_001/model_last.pkl --init-checkpoint best --epochs 30
```

Use `--resume` to keep training the same run. Use `--init-run` / `--init-from` when you want a new run that begins with the old weights. The start script forwards all of these flags to `worldllm.py train`.

```bash
./start_test_run
```

Every parameter can be overridden, in both forms:

```bash
./start_test_run --epochs 5
```

```bash
./start_test_run --steps 100
```

```bash
./start_test_run --layers=4 --heads=4 --dims=128
```

```bash
./start_test_run --data world.txt
```

```bash
./start_test_run --lr-schedule cosine --no-plot
```

`--steps` and `--train-forever` automatically drop the default `--epochs 50` to avoid a conflict. Set `NO_CLEAR=1` to skip the initial screen clear:

```bash
NO_CLEAR=1 ./start_test_run --steps 20
```

## Automated semantic tests

A fast ontology/checker alignment suite generates a fresh true corpus and then
checks thousands of positive and negative cases (is-a closure, not-a matrix,
capabilities, possession, properties, pronoun chains, random graph-true
sequences and the unknown-premise conditional rule).

```bash
python3 -m unittest discover -s tests -v
```

The suite runs in well under two seconds locally and is wired into
`.githooks/pre-commit`. Enable it once with:

```bash
git config core.hooksPath .githooks
```

The same suite runs in GitHub Actions on every push and pull request
(`.github/workflows/tests.yml`).

## Live browser dashboard

Training starts a web dashboard and prints its local and LAN URLs:

```text
Live browser dashboard:
  http://127.0.0.1:8765/
  http://192.168.1.42:8765/
  http://203.0.113.7:8765/
Static report: runs/run_001/report.html
```

The server binds to **`0.0.0.0` by default**, so other machines on the same
network can open it via the printed LAN address. The public/WAN IP is also
detected and printed; reaching it from outside requires router port forwarding
or a firewall rule for that port. Use `--web-host 127.0.0.1` to restrict the
dashboard to the local machine.

> **Security:** the dashboard has **no authentication** and also exposes the
> control endpoints (pause, milestone save, resource caps, predictions). Only
> expose it on a trusted network or firewall the port.

Open the URL in your browser. The page updates live via `fetch` every second — **no reload needed**.

Use the global search in the **left sidebar** (`Ctrl/Cmd+K`) to jump directly to
views and cards, including “adjacency matrices”, “internal graph extraction”,
“relation probe lab”, “ontology reconstruction”, “braid 3-D plot”, “logit lens”
and “grid movement”. Results switch the tab/subtab, auto-load the Atlas snapshot
if needed, and scroll/highlight the target card. Clicking the sidebar mini loss
plot opens the full Plots tab.

The active page and Atlas subtab are written to the URL hash (for example
`#examples` or `#atlas/world`), so a browser reload returns to the same view.
The sidebar shows the current **build** hash. When the running server detects a
code change, training saves `model_last.pkl`, stops the dashboard, re-executes
itself with `--resume`, and restores the same run/port. The browser notices the
new build version on its next `/state` poll and reloads automatically, preserving
the hash route. Use `--no-auto-reload` to disable the process restart.

The top bar also has a **Git pull** button. It runs `git pull --ff-only` in the
repo containing `worldllm.py`, shows a spinner, reports “Already up to date” or
the pull/error output, and waits for the new server build before reloading the
same hash view. Every server instance has a unique `server_guid` and exposes
`/health` with `ready`/`server_verified`; the page only reloads after the new
instance reports ready with a different GUID. A dirty tree, detached HEAD or
offline remote is reported in the overlay instead of being hidden.

The interface uses a persistent left sidebar with a mini loss plot and grouped navigation, plus a sticky top bar with the run status, live metric chips and an **Update now** button. The button regenerates examples and semantic checks immediately from the current model snapshot, without waiting for the next sample interval.

- **Overview:** content-quality/health banner, a loss-stagnation diagnosis with concrete next actions (LR, regularisation, best checkpoint, data/curriculum, capacity), semantic-accuracy ring, training trend, best value/step and all metric cards,
- **Playground:** a two-column prompt/prediction layout. Type your own prompt or use a **quick prompt generated from the current ontology** (so every clickable example uses real concepts), choose temperature and max words, see live predictions from the current model snapshot — auto-refreshed every 3 seconds — plus a **top-5 visual branching tree** with conditional probabilities, and **save named results**, which persist in `runs/run_XXX/saved_predictions.jsonl`,
- **Model:** nested HTML module table (real submodule indentation, connector lines, parameter counts and share bars) plus the compact summary table and a short reading guide,
- **Plots:** hoverable, wheel-zoomable, drag-pannable loss, learning-rate, semantic-accuracy and big-picture plots. Milestones are labelled diamonds with hover labels; hover any data point for its exact step/value. Double-click or press **R** to reset the zoom,
- **Config:** complete model and training configuration,
- **Semantic:** complete per-test correctness table with the step of the last check,
- **Examples:** 30 varied live inference examples by default with ontology checks, clause breakdowns, the step at which they were generated, and the **top-5 next-word branches** with probabilities (refreshed every 50 steps by default, or immediately via **Update now**),
- **Content quality:** a separate 100-sentence suite by default (`--quality-count 100`) built from the ontology (is-a, not-a, not-every, can, can-see) drives the semantic-accuracy ring and the quality milestones,
- **Schedule / ETA:** overall ETA, next epoch ETA, next content-quality-check ETA and next eval ETA, each with a progress bar and paused/finished state,
- **Saved:** all named predictions you saved from the Playground (also included in the static report).

Navigation is grouped as **Monitor** (Overview, Playground), **Model** (Model, Plots, Config) and **Data** (Semantic, Examples, Saved). On narrow screens the sidebar collapses above the content.

During training, `runs/run_XXX/report.html` redirects to the live URL. At the end it becomes the complete static report.

Disable the web server with:

```bash
python3 worldllm.py train --run 001 --no-web
```

Use a custom port, or `0` for an automatic free port:

```bash
python3 worldllm.py train --run 001 --web-port 9000
```

Bind only to localhost (not visible to other machines):

```bash
python3 worldllm.py train --run 001 --web-host 127.0.0.1
```

## Latent Atlas

The dashboard has a **Latent Atlas** tab (sidebar group *Interpret*) that opens a
scientific instrument for the internals of the current model snapshot:

- **Objects ↔ internals** — a direct 1:1 correspondence table: each real
  ontology object, its raw residual fingerprint, the word its internal concept
  decodes to, its distance from the real object's token embedding, and its
  nearest other internal object. Self-decode, parent-decode, token alignment and
  parent-probe rates are plotted across streams, so you can see *where* the
  object identity survives. The Atlas opens on the final stream by default and
  shows the selected stream in a badge everywhere.
- **World-model lab** — internal k-nearest-neighbour graph overlaid on the
  ontology, explicit **adjacency matrices** (real graph, real is-a closure,
  graph distance ≤2, symmetric/directed residual kNN, MLP activation kNN,
  model parent probabilities/top-1, residual minus real, and mean residual
  across layers) with stream, k and row/column-order controls,
  a counterfactual relation matrix
  `p(target | “subject is a/an”)`,
  a **model-only ontology reconstruction** next to the real graph (green =
  inferred edge matches, rose = different parent), a **relation-probe lab**
  that trains linear and nonlinear probes for direct parent, root depth,
  transitive is-a membership, can-verbs, possession and properties, with
  plain-English explanations and confusion matrices,
  precision@k of internal neighbours against graph distance, graph margins
  (edge vs sibling vs unrelated), causal layer/head ablation for a target
  prediction, effective rank and TwoNN intrinsic dimension per stream,
  Procrustes alignment to the final stream and to the graph spectrum,
  representation-vs-graph-distance scatter, and a residual write decomposition
  (attention vs MLP norm per block).
- **Behavior & surgery** — a behavioural world-model audit that prompts the
  model for every ontology edge, compares predicted vs true edges, shows a
  confusion matrix and a model-belief graph; concept-direction surgery
  (projecting a concept out of the residual stream at every layer); a
  single-linkage dendrogram of the internal concept hierarchy; and a
  decodability-vs-causality scatter.
- **Arrows: ontology → internals** — a “how to read the five arrows” guide plus five explicit correspondence views:
  a bipartite map with one arrow per real object into its internal state (hover
  reveals nearest internal neighbour and preservation), soft-flow ribbons to
  internal clusters with a cluster-count control, an is-a operator quiver
  (true edge vs learned `h(child)+d` vs residual, with alignment summary), a
  layer-by-layer fan for one selected object (including child→parent arrows and
  a parent-cosine curve), and a radial token→concept attribution view with top
  contributors from attention rollout.
- **Token directions** — PCA of learned token embeddings with direction arrows, nearest-token table and optional **Voronoi map** of the projection, plus the ontology graph (explicitly layer-free), mean
  concept vectors in global PCA 2D/3D, is-a edges, and dashed residuals of the
  linear fit `h(parent) ≈ h(child) + d`. **The situs graph is clickable:** click
  any concept to focus it across the Atlas and open the **Network Localization**
  panel, which shows the residual-neuron profile, MLP-unit profile, nearest
  internal concept per layer, and a layer × concept co-activation map.
- **Residual trajectories** — one sentence through every stream, in PCA 2D/3D,
  plus the raw residual matrix and real-dimension 2D/3D slices.
- **Heads & FFN** — attention heatmaps for every head, last-query attention,
  head-role fingerprints (previous-token, self, entropy, subject attention),
  FFN activations, top units, token geometry in FFN space, a CKA layer matrix,
  a logit-lens table and attention rollout.
- **Where is “cat is an animal”?** — leave-one-out parent probes, 5-fold CV
  linearity, structural alignment, causal steering curves, the explicit
  `cat → mammal → animal → thing` chain probabilities, direct logit attribution
  (embedding / attention / MLP writes), and a tuned-lens vs logit-lens
  comparison.
- **Raw data** — download or copy the complete JSON used to draw every plot.
- **Live prediction trace** — type a prompt and watch the last-position residual
  stream for every generated token: paths across layers, logit lens, residual
  norms, final-token attention and top FFN units. The same monitor is attached
  to every Playground prediction.
- **Milestones** — automatic and manual snapshots with stored atlas, weight /
  activation distributions, TwoNN / Vietoris-Rips Betti curves, a big-picture
  timeline, A/B comparison, joint-PCA or raw-dimension milestone geometry with
  A→B arrows, a plain-language comparison report, and a prompt playground that
  runs against a chosen milestone. The report explains **why the milestone
  exists**, lists **likely drivers** (LR decay, loss movement, spacing/quality
  coupling, local-vs-parent reorganization, graph alignment), and gives every
  claim an **evidence** button for the raw charts and metrics.
- **Control** — pause/resume training, save a milestone immediately, cap CPU
  affinity and process memory, and inspect current CPU/RSS/GPU availability.
  “Update now” also writes `dashboard_state.json` and a full
  `latest_snapshot.json` (atlas + parameter/activation/TDA stats) to the run.

The **Braid analysis** tab (sidebar *Interpret*) turns tokens into strands and
layers into time. It computes real high-dimensional residual distances, speeds,
paths and layer-wise statistics, then displays the strands in PCA space with
layer as the vertical/time axis plus a 2-D PC1-vs-time braid diagram. Projected
crossings are listed separately from full-dimensional distance changes, and a
plain-English guide explains how to read the braid.

The **Grid topology** tab (sidebar *Interpret*) pushes a residual grid through selected attention + MLP blocks and shows the resulting cloud, Rips β0/β1 curves, **exact H0/H1 barcodes** and persistence landscapes. Two modes:

- **selected 2–3 dims** — a Cartesian grid over the chosen dimensions; the plot shows those same output dimensions directly.
- **all dims** — a coordinate sweep over every embedding dimension (others held at the concept mean); the result is shown in PCA.

Choose layer checkboxes, resolution, span and an optional stored milestone for a live-vs-milestone comparison. A single **movement plot** links the input to layer 1, then layer 2, … with directional arrows (layer n output = layer n+1 input); the number of shown trajectories is selectable (8/16/32/64/all). Persistence is computed with a real GF(2) boundary-matrix reduction on a deterministic farthest-point sample of up to 64 points.

Every method card states its idea and shows a KaTeX-rendered formula.
Right-click a formula to see and copy the exact raw LaTeX. If KaTeX cannot be
loaded (offline), the raw formula is shown instead. Static reports embed the
final analysis snapshot, so the Atlas remains explorable after training.

The Atlas is computed on demand and cached per training step; the JSON endpoint
is `/atlas`. It works for data files without an ontology sidecar too — the
graph/probe panels show empty states, while trajectories, attention, FFN, CKA
and logit lens remain available.

## What the model summary shows

Example of the information printed before training:

```text
architecture         decoder-only transformer
backend              autograd + numpy (CPU)
tokenizer            word-chars
vocab_size           511
block_size / context 16
layers (blocks)      2
heads                2
dims (n_embd)        32
head_dim             16
mlp_mult             3
mlp_hidden           96
total_params         38,176
embedding_params     16,864
transformer_params   21,248
final_norm_params    64
lm_head_params       tied to token_embedding
trainable_params     38,176
```

The `model.summary()` table is an indented architecture tree, for example:

```text
Model                 pre-norm, residual stream, causal self-attention
├─ token_embedding
├─ position_embedding
├─ blocks.0           residual stream, heads=2, head_dim=16
│  ├─ ln1
│  ├─ attn            heads=2, head_dim=16, qkv=(32,96), proj=(32,32)
│  ├─ ln2
│  └─ mlp             w1=(32,96), w2=(96,32), gelu
├─ blocks.1           ...
├─ ln_f
└─ lm_head
```

Each block is a pre-norm residual block:

```text
x = x + attn(ln1(x))
x = x + mlp(ln2(x))
```

## Recommended first real run

```bash
python3 worldllm.py train --run 001 --data world.txt --tokenizer word-chars --epochs 3 --batch-size 16 --block-size 64 --layers 2 --heads 2 --dims 64 --mlp-mult 4 --lr 1e-4 --warmup 100 --eval-interval 100 --sample-interval 200 --save-interval 200 --log-interval 10
```

`--epochs 3` means roughly three passes over the data. The exact `steps_per_epoch` is computed from the tokenizer, batch size, block size and gradient accumulation, and is shown in the model summary and dashboard.

For a faster run, lower `--dims`, `--layers` or `--epochs`. For a better model, raise them.

## Using the ontology world file

`generate_ontology_world.py` builds a separate, strict hierarchical ontology and writes `ontology_world.txt`. The world is derived from a graph closure: taxonomy, converse statements, sibling disjointness, parts, abilities and relations.

```bash
python3 generate_ontology_world.py
```

```bash
python3 worldllm.py train --run 010 --data ontology_world.txt --tokenizer word-chars --epochs 3 --batch-size 16 --block-size 64 --layers 2 --heads 2 --dims 64 --mlp-mult 4 --lr 1e-4 --warmup 100
```

`worldllm.py` also accepts any other compatible text file through `--data PATH`. On `--resume`, the saved data path is reused automatically.

The generator also writes:

- `ontology_world.svg` — directly viewable graph
- `ontology_world.dot` — Graphviz source
- `ontology_world.mmd` — Mermaid diagram
- `ontology_world.ontology.json` — machine-readable ontology used by the semantic checker

### Small ontology

For faster experiments there is a much smaller world with the same structure:

```bash
python3 generate_ontology_small.py
```

This writes:

- `ontology_world_small.txt` — about 124 KB, 92 nodes, 4.5k sentences
- `ontology_world_small.ontology.json` — matching graph for the semantic checker

Use it directly:

```bash
python3 worldllm.py train --run small --data ontology_world_small.txt --epochs 3 --layers 2 --heads 2 --dims 64 --mlp-mult 4 --block-size 32 --batch-size 16
```

```bash
./start_test_run --data ontology_world_small.txt --epochs 10
```

It contains the same hierarchy (organism, animal, mammal, bird, fish, reptile, plant, objects, places, time, abstract) with a curated subset of species, body parts, food, tools, abilities and relations.

### 50-word ontology

A 500 KB world built from only **about 50 distinct words**:

```bash
python3 generate_ontology_50.py
```

This writes:

- `ontology_world_50.txt` — 500 KB by default, **about 50 unique words**, many true combined sentences
- `ontology_world_50.ontology.json` — matching graph for the semantic checker

The vocabulary is deliberately tiny: `dog`, `cat`, `horse`, `cow`, `human`, `man`, `woman`, `animal`, `mammal`, `bird`, `fish`, `plant`, `body`, parts, `rock`, `water`, `air`, `fire`, `sun`, `moon`, `star`, `earth`, `meat`, and the small logical/action words.

**Generator guarantees:** every generated sentence is derived from the graph and validated clause by clause before it is written. There are **no pronouns** (`it`, `they`), no `so` chains and no invented relations. True clauses may be joined with `and`; joining is the only sentence-level operation. The generator refuses to write a sentence if any `and`-clause is not in the registered true-clause set, and it prints the number of rejected candidates. This keeps the text true, graph-derived and independently checkable.

```bash
python3 worldllm.py train --run tiny --data ontology_world_50.txt --epochs 5 --layers 2 --heads 2 --dims 64 --mlp-mult 4 --block-size 64 --batch-size 16
```

```bash
./start_test_run --data ontology_world_50.txt --epochs 10
```

Regenerate the ontology file to an approximate size directly before training:

```bash
./start_test_run --data ontology_world_50.txt --epochs 1000 --recreate_ontology_file=5mb
```

`--recreate_ontology_file` accepts `500kb`, `5mb`, `1gb` or a byte count.
If the existing file is already within ~5 % of the requested size and its
`.ontology.json` sidecar exists, the generator is skipped. Without `--data`
the flag regenerates `ontology_world_50.txt`.

You can also set the target size:

```bash
python3 generate_ontology_50.py --target-bytes 500000 --out ontology_world_50_half.txt
```

## Semantic correctness check

The trainer checks generated content against the ontology that produced the data. The 100-sentence content-quality suite covers ten categories: `is_a`, `not_a`, `not_every`, `can_verb`, `can_see`, `can_not`, `has`, `property`, transitive `chain` and `conditional`. For each test prompt it reports the category, top-1 prediction, **top-5 candidate paths**, the rule that decides correctness, and correct/wrong. The dashboard shows top-1 and top-5 accuracy per category plus the full table; the live inference examples also carry a `check` column and the top-5 next-word branches.

Longer predictions are split into clauses. Each clause is tagged `[true]`, `[false]` or `[unknown]`, and the whole sentence gets an overall verdict. A sentence counts as correct only if **all clauses are true and it ends with a dot**. `so`/`therefore` chains such as `a whale is a mammal so it is an animal` are evaluated as **premise + pronoun conclusion**: if the premise is unknown, the conclusion is still labelled as valid/conditional instead of falsely being called “no matching fact”. If a semantic probe predicts a negator such as `not`, the model is allowed to continue until a dot or `and`, and the resulting full clause is checked against the ontology.

**The model never sees the ontology graph.** It is trained only on the text file. The `.ontology.json` sidecar is used after generation, only by the checker, to judge whether a prediction is valid.

Examples of the rule logic:

- `a cat is a` -> `mammal` is correct (`ancestor of cat`)
- `a cat is a` -> `bat` is wrong
- `a cat is not a` -> `bat` is correct (`disjoint from cat`)
- `a cat is not a` -> `mammal` is wrong
- `not every mammal is a` -> `nose` is correct: the object is disjoint from
  the subject, so “not every mammal is a nose” is true. `not every X is Y` is
  false only when Y is X or an ancestor of X (e.g. `not every dog is an animal`).

### Random graph-true sequences

Generate fresh test sequences directly from the ontology graph instead of using
the fixed template list. Each target is validated by the ontology checker,
then the final word is hidden and the model is tested in two ways:

- **cloze:** is any of the top-5 next words a valid completion?
- **generation:** does a sampled continuation keep the whole sentence true?

Use the live dashboard tab **Random tests**, or the CLI:

```bash
python3 worldllm.py random --run 001 --checkpoint best --random-count 20 --seed 1337 --max-clauses 2 --max-words 4
```

`--max-clauses` controls how many true clauses are joined with `and`. Random
targets use **entity/thing relations only** (is-a, not-a, can, cannot, has), not
adjective properties such as “hot” or “big”. The table shows the true target,
expected word, top-1/top-5 validity, the sampled continuation and the per-clause
ontology verdict; the hidden prompt is available on hover.

Run the full content-quality suite on a saved model at any time:

```bash
python3 worldllm.py test --run 001 --checkpoint best
```

The command prints overall top-1/top-5 accuracy, accuracy per category and the first failing checks. The top-5 column shows every candidate with ✓/✗.

Run the ontology check on a saved model at any time:

```bash
python3 worldllm.py check --run 001 --checkpoint best
```

```bash
python3 worldllm.py check --run 001 --checkpoint last --data ontology_world.txt
```

The percentage is also shown live in the dashboard after each sample interval. For data files without a `.ontology.json` sidecar, the ontology-based tests are skipped; the `can` tests still use facts parsed from the text.

## GPU training

`--device auto` is the default for training. It checks for PyTorch + CUDA/MPS:

- if available, training runs on the GPU and weights are mirrored to the NumPy
  dictionaries after every step, so sampling, Atlas and checkpoints are unchanged;
- otherwise it falls back to the NumPy CPU backend.

On a machine with `nvidia-smi`, the easiest fix is the GPU enable script:

```bash
./enable_gpu.sh
```

It recreates `.venv-worldllm` with **Python 3.12** (PyTorch has no wheels for
3.14), installs the base dependencies, tries CUDA wheels (`cu128`, `cu126`,
`cu124`) and verifies a real CUDA matmul before continuing. Override the wheel
index with `WORLDLLM_TORCH_INDEX=... ./enable_gpu.sh`.

The bootstrap also installs PyTorch once if it is missing (large download).
Check the actual state with:

```bash
python3 worldllm.py doctor
```

It prints Python, `nvidia-smi`, torch version, CUDA availability, device count,
VRAM and the selected backend. Override the wheel index or disable the
auto-install with:

```bash
WORLDLLM_TORCH_INDEX=https://download.pytorch.org/whl/cu124 ./start_test_run
```

```bash
WORLDLLM_NO_GPU_BOOTSTRAP=1 ./start_test_run
```

A GPU machine is protected against silent CPU fallback: `start_test_run`
automatically adds `--require-gpu` when `nvidia-smi` exists, so training stops
with a clear error instead of quietly using CPU. Force CPU-only explicitly with:

```bash
./start_test_run --device cpu
```

If you want the underlying command to fail on a missing GPU:

```bash
python3 worldllm.py train --require-gpu --device auto ...
```

When GPU training starts, the terminal prints the detected GPU/VRAM, verifies
that every model parameter is on CUDA, runs a tensor smoke test, and after the
first optimizer step prints `GPU ACTIVE` with loss, grad norm and allocated
memory. The dashboard header/topbar also show the device and GPU memory.

Resuming a GPU run on a CPU-only machine works: checkpoints remain NumPy, but
the torch optimizer state is reset on resume.

## Hyperparameters

### Model

| Flag | Meaning | Default |
|---|---|---|
| `--layers` | transformer blocks | `2` |
| `--heads` | attention heads | `2` |
| `--dims`, `--embd` | model / embedding dimension | `64` |
| `--mlp-mult` | MLP hidden width multiplier | `4` |
| `--mlp-size` | explicit MLP hidden size (`0` = `4 * dims`) | `0` |
| `--block-size` | context length | `32` |
| `--dropout` | dropout rate | `0.0` |
| `--no-bias` | disable linear/layernorm bias | off |
| `--no-tie-weights` | untie input/output embeddings | off |

`--dims` must be divisible by `--heads`. Example: `--dims 128 --heads 4`.

The MLP hidden size defaults to **4 x dims** (`--mlp-mult 4`). Set it explicitly with `--mlp-size`, for example `--dims 128 --mlp-size 1024`.

### Training

| Flag | Meaning | Default |
|---|---|---|
| `--batch-size`, `--batch` | micro batch size | `16` |
| `--grad-accum` | gradient accumulation steps | `1` |
| `--epochs` | number of passes over the data | `0` |
| `--steps` | exact optimizer steps | `0` |
| `--lr` | peak learning rate | `1e-4` |
| `--min-lr` | final cosine learning rate | `1e-5` |
| `--warmup` | warmup steps | `50` |
| `--lr-schedule` | `onecycle`, `cosine`, `linear`, `constant`, `step`, `plateau` | `onecycle` |
| `--lr-step-size` | steps per decay for `step` (0 = one epoch) | `0` |
| `--lr-gamma` | decay factor for `step` | `0.5` |
| `--plateau-patience` | evals without improvement before lowering LR | `3` |
| `--plateau-factor` | LR multiplier when plateau triggers | `0.5` |
| `--weight-decay` | AdamW decoupled weight decay | `0.01` |
| `--l1-lambda` | L1 / Lasso penalty on weight matrices | `0.0` |
| `--l2-lambda` | L2 penalty on weight matrices | `0.0` |
| `--beta1`, `--beta2` | AdamW betas | `0.9`, `0.95` |
| `--grad-clip` | gradient norm clip | `1.0` |
| `--seed` | random seed | `1337` |
| `--dtype` | `float32` or `float64` | `float32` |
| `--device` | `auto`, `cpu`, `cuda` or `mps`; `auto` uses GPU via PyTorch when available | `auto` |
| `--train-forever` | keep training until early stopping | off |
| `--early-stop-patience` | stop after N epochs without val improvement | `0` (off) |
| `--no-continue-prompt` | don't ask to continue when a run finishes | off |
| `--prolog` | activate Prolog mode: generate a Prolog corpus, use the Prolog tokenizer, execute queries and predict their answers | off |
| `--prolog-depth` | maximum reasoning depth (path length) of generated Prolog programs, e.g. `22` for long-horizon probes | `8` |
| `--prolog-programs` | number of generated Prolog programs in the training corpus | `80` |
| `--prolog-queries` | executed query/answer examples per generated program | `3` |

Use either `--epochs` or `--steps`, not both. `--train-forever` is used without either one.

- `--train-forever` keeps training until early stopping; if `--early-stop-patience` is not given it defaults to `50`.
- `--epochs N` computes `steps = ceil(N * steps_per_epoch)`.
- `--steps N` uses exactly `N` optimizer steps.
- If neither is given, a new run uses `max(500, min(5000, steps_per_epoch // 2))` steps (roughly half an epoch on large corpora).

### Regularization

Three independent regularizers are available:

- `--weight-decay 0.01` — AdamW decoupled weight decay (default)
- `--l1-lambda 1e-5` — L1 / Lasso penalty added to the training loss
- `--l2-lambda 1e-5` — classic L2 penalty added to the training loss

```bash
./start_test_run --l1-lambda 1e-5
```

```bash
./start_test_run --l2-lambda 1e-4
```

```bash
python3 worldllm.py train --run reg --epochs 5 --l1-lambda 1e-5 --l2-lambda 1e-5 --weight-decay 0.01
```

L1/L2 are applied only to weight matrices (not biases or LayerNorm scalars) and only during training. Validation loss remains pure cross-entropy.

### Dynamic learning rate

The default is `onecycle`: the LR rises for the first 30% of the run, then decays with a cosine curve to `--min-lr`. `--warmup` applies to the other schedules; `onecycle` computes its own warmup from the total step count. You can choose a different schedule:

```bash
python3 worldllm.py train --run lrone --epochs 5 --lr 3e-4 --min-lr 3e-5 --lr-schedule onecycle
```

Warmup + cosine (fixed warmup steps):

```bash
python3 worldllm.py train --run lrcos --epochs 5 --lr 3e-4 --min-lr 3e-5 --lr-schedule cosine --warmup 50
```

```bash
python3 worldllm.py train --run lrlin --epochs 5 --lr 3e-4 --min-lr 3e-5 --lr-schedule linear
```

```bash
python3 worldllm.py train --run lrconst --epochs 5 --lr 3e-4 --lr-schedule constant
```

```bash
python3 worldllm.py train --run lrstep --epochs 10 --lr 3e-4 --min-lr 3e-5 --lr-schedule step --lr-step-size 200 --lr-gamma 0.5
```

```bash
python3 worldllm.py train --run lrplateau --epochs 20 --lr 3e-4 --min-lr 3e-5 --lr-schedule plateau --plateau-patience 3 --plateau-factor 0.5
```

With `plateau`, the LR is multiplied by `--plateau-factor` after `--plateau-patience` validation checks without improvement, and never goes below `--min-lr`. The current LR is shown in the dashboard and in the loss-plot title.

### Logging and live samples

| Flag | Meaning | Default |
|---|---|---|
| `--eval-interval` | steps between validation | `50` |
| `--eval-batches` | validation batches per eval | `10` |
| `--sample-interval` | steps between live examples (`0` disables) | `50` |
| `--sample-count` | number of live prompts | `30` |
| `--quality-count` | sentences in the content-quality suite | `100` |
| `--sample-max-words` | max generated words before stopping | `30` |
| `--sample-temperature` | sampling temperature | `0.5` |
| `--sample-top-k` | top-k sampling (`0` disables) | `20` |
| `--log-interval` | dashboard update interval | `5` |
| `--save-interval` | checkpoint interval | `100` |
| `--no-plot` | disable the CLI loss plot | off |

## Tokenizers

```bash
--tokenizer word-chars
```

```bash
--tokenizer word
```

```bash
--tokenizer chars
```

```bash
--tokenizer prolog
```

- `word-chars` (default): whole words plus each space, comma and dot as separate tokens.
- `word`: whole words plus comma/dot; spaces are implicit.
- `chars`: every character separately.
- `prolog`: case-preserving Prolog atoms/variables identifiers plus `:-`, `?-`, parentheses, comma, dot, newline and spaces. `--prolog` selects this tokenizer automatically.

Example for `word-chars`: `a dog is a mammal.` becomes `a`, ` `, `dog`, ` `, `is`, ` `, `a`, ` `, `mammal`, `.`

Changing the tokenizer requires a new run (it changes the vocabulary). Resume keeps the tokenizer stored in the checkpoint.

## Prolog mode

Prolog mode turns the ontology graph into executable Horn clauses with simple
atom names (`a`, `b`, `c`, …), generates arbitrarily many valid and logically
consistent programs, executes queries with a built-in definite-clause Prolog
interpreter and compares the exact Prolog answer with the language model's
next-token prediction:

```prolog
% program 0 seed 1337 depth 4
kante(a, b).
kante(b, c).
kante(b, d).
kante(d, e).

pfad(X, Y) :-
    kante(X, Y).

pfad(X, Z) :-
    kante(X, Y),
    pfad(Y, Z).
```

Every generated program is validated before use:

- syntax parses as Prolog facts/rules (`.` terminated, parenthesised terms),
- predicates have consistent arities and rules are safe (head variables bound in the body),
- `kante/2` facts are ground simple lowercase atoms, without self-loops, cycles or duplicates,
- no contradictory positive/negative fact pairs are present; `pfad/2` recursion is guaranteed to terminate on the acyclic edge graph.

The built-in engine supports definite clauses (facts, rules, conjunction,
recursion) and is an honest subset, not full SWI-Prolog. It returns exact
answers such as `true.`, `false.` and all bindings for `pfad(a, X)`; generated
`.pl` files are valid SWI-Prolog programs. Negation, cuts, arithmetic and
unbounded cyclic programs are not executed by the built-in engine.

Standalone commands:

```bash
# Generate arbitrary many valid programs with exact executed answers
python3 worldllm.py prolog --count 10 --seed 7 --depth 6 --out /tmp/prolog-programs

# Save one SWI-compatible .pl file and its .prolog.json dictionary sidecar
python3 worldllm.py prolog --count 1 --seed 3 --depth 4 --out /tmp/world.pl --query "pfad(a, e)"

# Convert an existing ontology sidecar to a Prolog program and execute its queries
python3 worldllm.py prolog --data ontology_world_50.txt --source ontology --out /tmp/ontology.pl

# Train in Prolog mode (uses the default generated Prolog corpus, Prolog tokenizer and dict)
python3 worldllm.py train --run plog --prolog --steps 100 --batch-size 8 --block-size 64 --layers 2 --heads 2 --dims 64 --no-plot

# Probe a trained model on fresh Prolog programs: exact answer vs model prediction
python3 worldllm.py prolog --run plog --count 4 --depth 5 --query "pfad(a, e)"
```

When `--prolog` is active:

- `--data` omitted: a deterministic Prolog corpus
  `runs/prolog_corpus_run_<id>.pl` plus `.prolog.json` sidecar is generated using
  `--prolog-programs`, `--prolog-depth`, `--prolog-queries` and `--seed`.
- `--data ontology_world_50.txt`: the ontology is converted to an acyclic
  `kante/2` + `pfad/2` program with an atom→concept dictionary and combined with fresh
  generated Prolog programs.
- `--data file.pl`: an existing Prolog program/corpus is used.
- the tokenizer is forced to `prolog` (case-preserving) unless it already is,
  and curriculum reordering is disabled so programs, queries and answers stay
  in their real sequential order.
- `config.json` gets `train.prolog=true`, the new Prolog fields and a top-level
  `prolog` dict with settings, summary, `source_program`, `source_answers`,
  `dictionary` and artifact paths; `run_<id>/prolog/` stores `program.pl`,
  `dictionary.json` and `answers.json`.
- semantic checks, examples and random tests use **Prolog execution as ground
  truth**. Prompts include the program and `?- query.`; the model predicts the
  answer tokens (first-token top-1/top-5 and full continuation), while Prolog
  execution produces the exact `true.` / `false.` / binding answer.
- the dashboard gets a **Prolog** tab in *Interpret*. Its switch moves between
  the graph-theoretic investigation view and Prolog. The live panel can generate
  fresh programs, execute queries, show the dictionary/consistency badges and
  compare the exact answer with model predictions; the static report embeds a
  saved Prolog bundle. The live HTTP endpoints are `GET /prolog` (also
  `/prolog_generate`) and `POST /prolog`/`/prolog_query`.

This follows the evaluation style of long-horizon Prolog deduction probing
(arXiv:2610.11592) by making reasoning depth configurable up to 22, and treats
next-token prediction as proof extension by modus ponens
(arXiv:2608.08145): the ground truth is always an executed Prolog derivation,
never model vibes.

## Inference and play

```bash
python3 worldllm.py list
```

```bash
python3 worldllm.py summary --run smoke
```

```bash
python3 worldllm.py sample --run smoke --checkpoint best --prompt "a whale is a mammal so it is an" --max-words 12 --temperature 0.7
```

```bash
python3 worldllm.py sample --run smoke --checkpoint best --prompt "a spider is an animal so it is not an" --max-words 12 --temperature 0
```

```bash
python3 worldllm.py sample --run smoke --prompt "a dog is a mammal so a dog is an" --prompt "a cow can eat grass and a horse can eat" --prompt "not every animal is a" --max-words 20
```

```bash
python3 worldllm.py play --run smoke --checkpoint best
```

Inside `play`:

```text
:quit
:temp 0.7
:topk 20
:max 20
:help
```

## Evaluate and resume

```bash
python3 worldllm.py eval --run smoke --checkpoint best --batches 50
```

```bash
python3 worldllm.py train --run smoke --resume --epochs 2
```

```bash
python3 worldllm.py train --run smoke --resume --steps 100
```

When resuming, new `--epochs` or `--steps` values are applied after loading the checkpoint. Architecture hyperparameters are taken from the checkpoint. `--resume` without `--run` auto-selects the run with the most recently modified `model_last.pkl`.

The original data path is reused automatically from `config.json` when you resume, so you usually do not need to pass `--data` again. Pass `--data PATH` only if you want to resume on a different file.

You can keep increasing the run length with `--resume`, for example from 100 steps to 300:

```bash
python3 worldllm.py train --run smoke --resume --steps 300
```

or from 2 epochs to 10:

```bash
python3 worldllm.py train --run smoke --resume --epochs 10
```

The same run folder is reused and `model_last.pkl` / `model_best.pkl` are updated.

After training finishes, the final live inference examples and the final loss plot are printed again outside the live dashboard, so they remain visible in your terminal.

## Warm-start a new run from an existing model

`--resume` continues the same run and restores its optimizer state. To start a
**new** run from an existing checkpoint while keeping the learned weights, use
`--init-run` (existing run id) or `--init-from` (checkpoint file or run
directory):

```bash
python3 worldllm.py train --init-run 001 --run fine1 --data ontology_world_50.txt --epochs 3 --lr 5e-5
```

```bash
python3 worldllm.py train --init-from runs/run_001/model_best.pkl --run fine1 --data ontology_world_50.txt --steps 500 --lr 5e-5
```

```bash
python3 worldllm.py train --init-from runs/run_001 --run fine1 --init-checkpoint best --data ontology_world_50.txt
```

What is copied and what is reset:

- the transformer weights and LayerNorm parameters are copied when their shapes match,
- token embeddings are remapped by **token string**, so a new corpus can add or remove words,
- position embeddings are copied up to the shorter context and new positions are initialized,
- the new run gets fresh optimizer state and starts at step 0,
- architecture (layers, heads, dimensions, MLP, bias/tie settings) comes from the checkpoint,
- the context length is preserved by default; pass `--block-size` explicitly to enlarge or shrink it,
- vocabulary size adapts to the new data; pass `--data PATH` to switch corpus,
- when `--data` is omitted, `--init-run`/`--init-from <run-dir>` reuse the source run's data path.

The new `config.json` records `warm_start`, `init_from`, `init_step` and the
token/context remap statistics for reproducibility. Warm starts usually like a
smaller learning rate (for example `--lr 3e-5` to `1e-4`).

You cannot combine `--resume` with `--init-run`/`--init-from`: the former
continues a run, the latter starts a new one.

This implements the same idea as PyTorch warm-starting with
`load_state_dict(..., strict=False)` and Hugging Face fine-tuning from
`from_pretrained`: reuse compatible weights, reinitialize what changed, and
start a fresh optimizer. Native worldllm checkpoints are supported. External
PyTorch/Hugging Face checkpoints are **not** directly loadable because this
backend is autograd + NumPy; convert a compatible parameter dictionary into the
worldllm checkpoint shape first if you need that.

## Continue training when the run finishes

In an interactive terminal, the trainer asks after the final summary:

```text
Continue training? Enter extra epochs (e.g. 5), or press Enter to finish:
```

Enter a number to train that many more epochs immediately. Press Enter or type `q` to stop. Disable the question with:

```bash
python3 worldllm.py train --run smoke --no-continue-prompt
```

## Early stopping and train forever

Stop when validation loss has not improved for N epochs:

```bash
python3 worldllm.py train --run early --epochs 100 --early-stop-patience 50
```

Train forever until early stopping triggers:

```bash
python3 worldllm.py train --run forever --train-forever --early-stop-patience 50
```

With `--train-forever`, the total step count is extended automatically. The LR stays constant after warmup, and training stops when the validation loss has not improved for the patience window. The stop message shows the step and epoch where it stopped and where the best validation loss was reached.

## Run folders

A run lives in `runs/run_<id>/`:

```text
runs/run_001/
  config.json
  tokenizer.json
  model_last.pkl
  model_best.pkl
  metrics.jsonl
  samples.txt
  prolog/            # Prolog mode only: program.pl, dictionary.json, answers.json
```

Automatic run numbers (default):

```bash
python3 worldllm.py train --epochs 1
```

This creates `runs/run_001`, then `runs/run_002`, and so on.

Custom run numbers:

```bash
python3 worldllm.py train --run 042 --epochs 1
```

```bash
python3 worldllm.py sample --run 042 --prompt "a dog is a"
```

An existing run folder is never overwritten. Use a new `--run` id or `--resume`.

## More training examples

Bigger model:

```bash
python3 worldllm.py train --run 002 --epochs 5 --layers 4 --heads 4 --dims 128 --mlp-mult 4 --block-size 64 --batch-size 16 --grad-accum 2 --lr 3e-4 --warmup 200
```

Fast small model:

```bash
python3 worldllm.py train --run 003 --epochs 1 --layers 1 --heads 2 --dims 32 --mlp-mult 2 --block-size 32 --batch-size 8
```

Character-level tokenizer:

```bash
python3 worldllm.py train --run 004 --tokenizer chars --epochs 2 --layers 1 --heads 2 --dims 32 --block-size 64 --batch-size 8
```

Wider MLP and more context:

```bash
python3 worldllm.py train --run 005 --epochs 2 --layers 2 --heads 4 --dims 128 --mlp-mult 6 --block-size 128 --batch-size 8 --grad-accum 2
```

## Clear errors

The trainer validates arguments before doing expensive work. Typical fixes:

| Error | Fix |
|---|---|
| `Run folder already exists` | choose another `--run` id or pass `--resume` |
| `Warm-starting a new run` with incompatible layers/heads/dims | match the checkpoint architecture, or start a fresh run |
| `Checkpoint not found` | pass a valid `model_last.pkl` / `model_best.pkl`, a run directory, or `--init-run <id>` |
| `Use either --resume or --init-from/--init-run` | `--resume` continues a run; `--init-*` starts a new one |
| `--warmup ... exceeds the total number of steps` | lower `--warmup`, or increase `--epochs` / `--steps` |
| `n_embd (...) must be divisible by n_head (...)` | use e.g. `--dims 128 --heads 4` |
| `CUDA was requested ...` | use `--device cpu`, or install a CUDA-enabled PyTorch build |
| `Training data not found` | create `world.txt` or pass `--data PATH` |
| `Out of memory` | lower `--batch-size`, `--block-size`, `--dims` or `--layers`; use `--grad-accum` |
| plot unavailable | use `--no-plot`, or reinstall with `plotext==5.3.2` (bootstrap does this) |

## Bootstrap details

The first invocation with the system Python does this automatically:

```bash
uv venv .venv-worldllm --python /usr/bin/python3 --clear
```

```bash
uv pip install --python .venv-worldllm/bin/python autograd rich plotext==5.3.2 numpy
```

Then it re-executes itself with `.venv-worldllm/bin/python`. Later runs reuse the environment.

Useful environment variables:

```bash
WORLDLLM_NO_BOOTSTRAP=1
```

```bash
WORLDLLM_PYTHON=/usr/bin/python3
```

- `WORLDLLM_NO_BOOTSTRAP=1` disables auto-install.
- `WORLDLLM_PYTHON` chooses the Python executable for the uv venv. Default: the Python that started the script.

## Notes

- Backend: **autograd + NumPy** by default. If PyTorch and a CUDA/MPS device are available, `--device auto` switches training to the in-file PyTorch GPU backend and mirrors weights back to NumPy for the dashboard, Atlas and checkpoints.
- Early live examples are expected to be random. Watch the loss and examples improve together.
- `world.txt` is about 1 MB. The automatic default is roughly half an epoch; use `--epochs` for full passes or `--steps` for an exact budget.
- `--sample-interval 0` disables live examples if they slow training too much.
- `--no-plot` keeps the dashboard compact for narrow terminals.
```
