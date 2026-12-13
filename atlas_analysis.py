"""Analysis helpers for worldllm milestones.

This module is deliberately dependency-light: NumPy only.  It computes

- distribution statistics (quantiles, histograms, absolute-value bands),
- parameter and activation summaries,
- a small Vietoris-Rips Betti curve for H0/H1 (pure Python + NumPy),
- concept-manifold topology per layer.

It is imported by ``worldllm.py`` for automatic milestones and by the
Milestones dashboard tab.  It can also be used as a standalone Python tool.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ABS_BANDS = (0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).ravel()
    return array[np.isfinite(array)]


def distribution_stats(values, bins: int = 24) -> Optional[Dict[str, Any]]:
    array = _finite(values)
    if array.size == 0:
        return None
    quantiles = np.percentile(array, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    abs_array = np.abs(array)
    hist, edges = np.histogram(array, bins=bins)
    abs_bands = {
        str(band): float((abs_array <= band).mean()) for band in ABS_BANDS
    }
    return {
        "count": int(array.size),
        "min": float(array.min()),
        "max": float(array.max()),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "quantiles": [float(value) for value in quantiles],
        "abs_bands": abs_bands,
        "hist": {
            "counts": [int(value) for value in hist],
            "edges": [float(value) for value in edges],
        },
    }


def parameter_stats(params: Dict[str, np.ndarray]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name, value in params.items():
        stats = distribution_stats(value)
        if stats is None:
            continue
        stats["shape"] = [int(size) for size in np.asarray(value).shape]
        out[name] = stats
    return out


def _layer_stack(atlas: Dict[str, Any], key: str, layer: int) -> Optional[np.ndarray]:
    prompts = atlas.get("prompts") or []
    rows = []
    for prompt in prompts:
        data = prompt.get(key)
        if data is None or layer >= len(data):
            continue
        value = np.asarray(data[layer], dtype=np.float64)
        if value.size:
            rows.append(value.ravel())
    if not rows:
        return None
    return np.concatenate(rows)


def activation_stats(atlas: Dict[str, Any]) -> Dict[str, Any]:
    meta = atlas.get("meta", {})
    layer_count = int(meta.get("n_layer", 0)) + 1
    layers: List[Dict[str, Any]] = []
    for layer in range(layer_count):
        entry: Dict[str, Any] = {"layer": layer}
        for key, label in (
            ("states", "residual"),
            ("attn_out", "attention_write"),
            ("mlp_out", "mlp_write"),
            ("mlp", "mlp_activation"),
        ):
            values = _layer_stack(atlas, key, layer)
            if values is not None:
                entry[label] = distribution_stats(values)
        layers.append(entry)
    return {"layers": layers}


def _gf2_rank(vectors: Sequence[int]) -> int:
    basis: Dict[int, int] = {}
    rank = 0
    for vector in vectors:
        while vector:
            pivot = vector.bit_length() - 1
            if pivot in basis:
                vector ^= basis[pivot]
            else:
                basis[pivot] = vector
                rank += 1
                break
    return rank


def betti_curve(
    points,
    steps: int = 12,
    max_dim: int = 1,
) -> Optional[Dict[str, Any]]:
    """Vietoris-Rips Betti curves for H0 and (optionally) H1.

    The implementation is intentionally small: it evaluates the Rips complex at
    distance thresholds, counts connected components for beta_0, and computes
    beta_1 = E - V + C - rank(d_2) over GF(2).  It is exact for the sampled
    thresholds and fast for the 20-40 concept points used by the atlas.
    """
    data = np.asarray(points, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 4:
        return None
    n = data.shape[0]
    diff = data[:, None, :] - data[None, :, :]
    distances = np.sqrt((diff * diff).sum(axis=-1))
    finite = distances[~np.eye(n, dtype=bool)]
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or finite.max() <= 1e-12:
        return None
    quantiles = np.linspace(0.03, 0.97, max(3, steps))
    thresholds = np.unique(np.quantile(finite, quantiles))
    thresholds = np.concatenate([[0.0], thresholds])
    betti0: List[int] = []
    betti1: List[int] = []
    h0_lifetimes: List[float] = []
    for eps in thresholds:
        parent = list(range(n))
        size = [1] * n

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        edges: List[tuple] = []
        for i in range(n):
            for j in range(i + 1, n):
                if distances[i, j] <= eps + 1e-12:
                    edges.append((i, j))
                    ra, rb = find(i), find(j)
                    if ra != rb:
                        if size[ra] < size[rb]:
                            ra, rb = rb, ra
                        parent[rb] = ra
                        size[ra] += size[rb]
                        h0_lifetimes.append(float(distances[i, j]))
        components = len({find(i) for i in range(n)})
        beta1 = 0
        if max_dim >= 1 and edges:
            edge_index = {edge: index for index, edge in enumerate(edges)}
            triangles: List[int] = []
            for i in range(n):
                for j in range(i + 1, n):
                    ij = edge_index.get((i, j))
                    if ij is None:
                        continue
                    for k in range(j + 1, n):
                        ik = edge_index.get((i, k))
                        jk = edge_index.get((j, k))
                        if ik is None or jk is None:
                            continue
                        triangles.append((1 << ij) | (1 << ik) | (1 << jk))
            rank2 = _gf2_rank(triangles) if triangles else 0
            beta1 = len(edges) - n + components - rank2
        betti0.append(int(components))
        betti1.append(int(max(0, beta1)))
    h0_lifetimes.sort(reverse=True)
    return {
        "thresholds": [float(value) for value in thresholds],
        "betti0": betti0,
        "betti1": betti1,
        "max_betti1": int(max(betti1) if betti1 else 0),
        "max_betti0": int(max(betti0) if betti0 else 0),
        "h0_top_lifetimes": [float(value) for value in h0_lifetimes[:8]],
        "h1_total": int(sum(betti1)),
    }


def _farthest_point_sample(points: np.ndarray, max_points: int) -> np.ndarray:
    n = points.shape[0]
    if n <= max_points:
        return points
    center = points.mean(axis=0)
    selected = [int(np.argmin(((points - center) ** 2).sum(axis=1)))]
    distances = ((points - points[selected[0]]) ** 2).sum(axis=1)
    while len(selected) < max_points:
        idx = int(np.argmax(distances))
        if idx in selected:
            break
        selected.append(idx)
        distances = np.minimum(distances, ((points - points[idx]) ** 2).sum(axis=1))
    return points[selected]


def rips_persistence(
    points,
    max_points: int = 64,
    steps: int = 60,
) -> Optional[Dict[str, Any]]:
    """Exact Vietoris-Rips persistence for H0/H1 on a small point cloud.

    H1 deaths are computed with all 2-simplices (triangles), so this is a real
    boundary-matrix reduction, not a Betti-curve approximation.  Large clouds are
    deterministically farthest-point subsampled to keep the boundary matrix small.
    """
    data = np.asarray(points, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 4:
        return None
    data = _farthest_point_sample(data, max(8, int(max_points)))
    n = data.shape[0]
    diff = data[:, None, :] - data[None, :, :]
    distances = np.sqrt((diff * diff).sum(axis=-1))
    finite = distances[~np.eye(n, dtype=bool)]
    finite = finite[np.isfinite(finite)]
    if finite.size == 0 or finite.max() <= 1e-12:
        return None

    # Build vertices, edges, triangles with filtration values.
    simplices: List[Dict[str, Any]] = []
    for i in range(n):
        simplices.append({"dim": 0, "value": 0.0, "verts": (i,)})
    for i in range(n):
        for j in range(i + 1, n):
            simplices.append({"dim": 1, "value": float(distances[i, j]), "verts": (i, j)})
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                value = float(max(distances[i, j], distances[i, k], distances[j, k]))
                simplices.append({"dim": 2, "value": value, "verts": (i, j, k)})
    simplices.sort(key=lambda item: (item["value"], item["dim"], item["verts"]))
    for index, simplex in enumerate(simplices):
        simplex["index"] = index
    vertex_index = {simplex["verts"][0]: simplex["index"] for simplex in simplices if simplex["dim"] == 0}
    edge_index = {
        simplex["verts"]: simplex["index"] for simplex in simplices if simplex["dim"] == 1
    }
    columns: List[int] = []
    for simplex in simplices:
        verts = simplex["verts"]
        if simplex["dim"] == 0:
            columns.append(0)
        elif simplex["dim"] == 1:
            columns.append((1 << vertex_index[verts[0]]) | (1 << vertex_index[verts[1]]))
        else:
            a, b, c = verts
            boundary = 0
            for edge in ((a, b), (a, c), (b, c)):
                boundary |= 1 << edge_index[edge]
            columns.append(boundary)

    # Standard GF(2) column reduction.
    low_to_column: Dict[int, int] = {}
    pairs: List[Tuple[int, int]] = []
    for column_index, column in enumerate(columns):
        while column:
            pivot = column.bit_length() - 1
            if pivot in low_to_column:
                column ^= columns[low_to_column[pivot]]
            else:
                low_to_column[pivot] = column_index
                break
        if column:
            pivot = column.bit_length() - 1
            pairs.append((pivot, column_index))

    max_threshold = float(finite.max())
    intervals: Dict[int, List[Dict[str, Any]]] = {0: [], 1: []}
    born_dead = {death for _birth, death in pairs}
    for birth, death in pairs:
        birth_dim = int(simplices[birth]["dim"])
        if birth_dim not in (0, 1):
            continue
        birth_value = float(simplices[birth]["value"])
        death_value = float(simplices[death]["value"])
        if death_value <= birth_value + 1e-12:
            continue
        intervals[birth_dim].append({"birth": birth_value, "death": death_value})
    for simplex in simplices:
        if simplex["dim"] not in (0, 1):
            continue
        if simplex["index"] in born_dead:
            continue
        if simplex["index"] in {birth for birth, _death in pairs}:
            continue
        intervals[simplex["dim"]].append({
            "birth": float(simplex["value"]),
            "death": None,
        })

    thresholds = np.unique(np.quantile(finite, np.linspace(0.02, 0.98, max(8, steps))))
    thresholds = np.concatenate([[0.0], thresholds])
    betti0 = [
        sum(1 for item in intervals[0] if item["birth"] <= t and (item["death"] is None or t < item["death"]))
        for t in thresholds
    ]
    betti1 = [
        sum(1 for item in intervals[1] if item["birth"] <= t and (item["death"] is None or t < item["death"]))
        for t in thresholds
    ]
    finite_h1 = [item for item in intervals[1] if item["death"] is not None]
    landscape_x = np.linspace(0.0, max_threshold, 80).tolist()
    landscape = [
        max((min(t - item["birth"], item["death"] - t) for item in finite_h1), default=0.0)
        for t in landscape_x
    ]
    intervals[0].sort(key=lambda item: (item["birth"], item["death"] if item["death"] is not None else 1e300))
    intervals[1].sort(key=lambda item: (item["birth"], item["death"] if item["death"] is not None else 1e300))
    return {
        "n": int(n),
        "subsampled": bool(data.shape[0] < np.asarray(points).shape[0]),
        "thresholds": [float(value) for value in thresholds],
        "betti0": [int(value) for value in betti0],
        "betti1": [int(value) for value in betti1],
        "max_betti0": int(max(betti0) if betti0 else 0),
        "max_betti1": int(max(betti1) if betti1 else 0),
        "h0_intervals": intervals[0],
        "h1_intervals": intervals[1],
        "h1_landscape_x": landscape_x,
        "h1_landscape": landscape,
        "h1_finite_intervals": finite_h1,
        "h0_infinite": sum(1 for item in intervals[0] if item["death"] is None),
        "h1_infinite": sum(1 for item in intervals[1] if item["death"] is None),
    }


def tda_stats(atlas: Dict[str, Any]) -> Dict[str, Any]:
    vectors = atlas.get("concept_vectors") or []
    layers: List[Dict[str, Any]] = []
    for layer, layer_vectors in enumerate(vectors):
        result = betti_curve(layer_vectors)
        if result is not None:
            result["layer"] = layer
            layers.append(result)
    return {"layers": layers}


def summarize(atlas: Dict[str, Any], params: Dict[str, np.ndarray]) -> Dict[str, Any]:
    return {
        "parameters": parameter_stats(params),
        "activations": activation_stats(atlas),
        "topology": tda_stats(atlas),
        "homomorphism": {
            "metrics": atlas.get("metrics", []),
            "world_model": {
                "effective_rank": (atlas.get("world_model") or {}).get("effective_rank"),
                "precision_related": (atlas.get("world_model") or {}).get("precision_related"),
                "margins": (atlas.get("world_model") or {}).get("margins"),
            },
            "deep": atlas.get("deep"),
        },
    }


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _duration(seconds: Optional[float]) -> str:
    value = _as_float(seconds)
    if value is None:
        return ""
    value = max(0, int(round(value)))
    if value < 60:
        return f"{value}s"
    minutes, secs = divmod(value, 60)
    if minutes < 60:
        return f"{minutes}m {secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d {hours:02d}h"


def _seconds_between(created_a: Any, created_b: Any) -> Optional[float]:
    from datetime import datetime

    try:
        a = datetime.strptime(str(created_a), "%Y-%m-%d %H:%M:%S")
        b = datetime.strptime(str(created_b), "%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return None
    return (b - a).total_seconds()


def _flat_meta(item: Dict[str, Any]) -> Dict[str, Any]:
    meta = item.get("meta") or {}
    return {**meta, **(meta.get("metrics") or {})}


def _best_parent(metrics: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    best = None
    for metric in metrics:
        score = _as_float(metric.get("parent_accuracy"))
        if score is None:
            continue
        if best is None or score > _as_float(best.get("parent_accuracy")):
            best = metric
    return best


def _fmt_value(value: Any, kind: str) -> str:
    number = _as_float(value)
    if number is None:
        return "—"
    if kind == "percent":
        return f"{number * 100:.0f}%"
    if kind == "lr":
        return f"{number:.2e}"
    if kind == "int":
        return f"{int(round(number))}"
    if kind == "rank":
        return f"{number:.2f}"
    return f"{number:.3f}"


def _delta_entry(
    label: str,
    before: Any,
    after: Any,
    kind: str,
    *,
    lower_is_better: Optional[bool] = None,
    evidence: Sequence[str] = (),
) -> Optional[Dict[str, Any]]:
    before_value = _as_float(before)
    after_value = _as_float(after)
    if before_value is None or after_value is None:
        return None
    delta = after_value - before_value
    if kind == "percent":
        delta_text = f"{delta * 100:+.0f} pp"
        significant = abs(delta) >= 0.005
    elif kind == "lr":
        delta_text = f"{delta:+.2e}"
        significant = abs(delta) > max(abs(before_value), 1e-12) * 0.05
    elif kind == "int":
        delta_text = f"{delta:+.0f}"
        significant = abs(delta) >= 1
    elif kind == "rank":
        delta_text = f"{delta:+.2f}"
        significant = abs(delta) >= 0.05
    else:
        delta_text = f"{delta:+.3f}"
        significant = abs(delta) >= 0.005
    tone = "neutral"
    if lower_is_better is not None and significant:
        better = (delta < 0) if lower_is_better else (delta > 0)
        tone = "good" if better else "bad"
    return {
        "label": label,
        "before": _fmt_value(before_value, kind),
        "after": _fmt_value(after_value, kind),
        "delta": delta_text,
        "tone": tone,
        "kind": kind,
        "evidence": list(evidence),
    }


def _claim(
    claim_id: str,
    title: str,
    text: str,
    evidence: Sequence[str],
    entry: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "id": claim_id,
        "title": title,
        "text": " ".join(text.split()),
        "evidence": list(evidence),
        "tone": (entry or {}).get("tone", "neutral"),
    }
    if entry:
        payload.update({
            "before": entry.get("before"),
            "after": entry.get("after"),
            "delta": entry.get("delta"),
        })
    return payload


def _one_hot(labels: Sequence[str], classes: Sequence[str]) -> np.ndarray:
    index = {label: i for i, label in enumerate(classes)}
    out = np.zeros((len(labels), len(classes)), dtype=np.float64)
    for row, label in enumerate(labels):
        out[row, index[label]] = 1.0
    return out


def _confusion(labels: Sequence[str], predictions: Sequence[str], classes: Sequence[str]) -> List[List[int]]:
    index = {label: i for i, label in enumerate(classes)}
    matrix = [[0 for _ in classes] for _ in classes]
    for truth, pred in zip(labels, predictions):
        matrix[index[truth]][index[pred]] += 1
    return matrix


def _probe_split(n: int, labels: Optional[Sequence[str]] = None):
    if labels:
        groups: Dict[str, List[int]] = {}
        for index, label in enumerate(labels):
            groups.setdefault(str(label), []).append(index)
        test: List[int] = []
        for indexes in groups.values():
            take = max(1, int(round(len(indexes) * 0.2))) if len(indexes) >= 2 else 1
            test.extend(indexes[-take:])
        test = sorted(set(test))
        train = [index for index in range(n) if index not in set(test)]
        if len(test) < 2 or not train:
            test = list(range(n))
            train = list(range(n))
        return train, test
    test = [i for i in range(n) if i % 5 == 0]
    train = [i for i in range(n) if i % 5 != 0]
    if len(test) < 2:
        test = list(range(n))
        train = list(range(n))
    return train, test


def train_probe(
    vectors: Sequence[Sequence[float]],
    labels: Sequence[str],
    kind: str = "linear",
    seed: int = 1234,
) -> Dict[str, Any]:
    """Train a linear ridge probe or a small nonlinear MLP on concept vectors."""
    xs = np.asarray(vectors, dtype=np.float64)
    labels = [str(label) for label in labels]
    if xs.ndim != 2 or not len(xs) or len(labels) != len(xs):
        return {"error": "no probe data"}
    classes = sorted(set(labels))
    if len(classes) < 2:
        return {"error": "need at least two parent classes"}
    train_idx, test_idx = _probe_split(len(xs), labels)
    x_train, x_test = xs[train_idx], xs[test_idx]
    y_train_labels = [labels[i] for i in train_idx]
    y_test_labels = [labels[i] for i in test_idx]
    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    y_train = _one_hot(y_train_labels, classes)
    rng = np.random.default_rng(seed)
    if kind == "mlp":
        hidden = max(8, min(48, xs.shape[1] * 2))
        w1 = rng.normal(0.0, math.sqrt(2.0 / max(1, xs.shape[1])), (xs.shape[1], hidden))
        b1 = np.zeros(hidden)
        w2 = rng.normal(0.0, math.sqrt(2.0 / max(1, hidden)), (hidden, len(classes)))
        b2 = np.zeros(len(classes))
        lr = 0.08
        for epoch in range(420):
            z1 = x_train @ w1 + b1
            a1 = np.tanh(z1)
            logits = a1 @ w2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            grad_logits = probs - y_train
            grad_logits /= max(1, len(x_train))
            gw2 = a1.T @ grad_logits
            gb2 = grad_logits.sum(axis=0)
            da1 = grad_logits @ w2.T
            dz1 = da1 * (1.0 - a1 * a1)
            gw1 = x_train.T @ dz1
            gb1 = dz1.sum(axis=0)
            lr_now = lr * (1.0 - epoch / 460.0)
            w1 -= lr_now * gw1
            b1 -= lr_now * gb1
            w2 -= lr_now * gw2
            b2 -= lr_now * gb2
        def predict(matrix):
            z1 = matrix @ w1 + b1
            a1 = np.tanh(z1)
            logits = a1 @ w2 + b2
            return [classes[int(index)] for index in np.argmax(logits, axis=1)]
    else:
        design = np.concatenate([x_train, np.ones((len(x_train), 1))], axis=1)
        ridge = 0.08
        gram = design.T @ design + ridge * np.eye(design.shape[1])
        weights = np.linalg.solve(gram, design.T @ y_train)
        def predict(matrix):
            test_design = np.concatenate([matrix, np.ones((len(matrix), 1))], axis=1)
            logits = test_design @ weights
            return [classes[int(index)] for index in np.argmax(logits, axis=1)]
    predictions = predict(x_test)
    accuracy = sum(1 for truth, pred in zip(y_test_labels, predictions) if truth == pred) / max(1, len(y_test_labels))
    majority = max(y_test_labels.count(label) for label in classes) / max(1, len(y_test_labels))
    return {
        "kind": kind,
        "classes": classes,
        "accuracy": float(accuracy),
        "baseline": float(majority),
        "n_train": len(train_idx),
        "n_test": len(test_idx),
        "confusion": _confusion(y_test_labels, predictions, classes),
        "predictions": [
            {"truth": truth, "prediction": pred}
            for truth, pred in zip(y_test_labels, predictions)
        ],
        "note": (
            "Ridge one-hot linear probe on standardized concept vectors."
            if kind != "mlp"
            else "One-hidden-layer tanh MLP probe trained from scratch on the same split."
        ),
    }


def compare_milestone_report(
    a: Dict[str, Any],
    b: Dict[str, Any],
) -> Dict[str, Any]:
    """Build a readable, evidence-linked comparison of two milestones."""
    a_meta = a.get("meta") or {}
    b_meta = b.get("meta") or {}
    a_flat = _flat_meta(a)
    b_flat = _flat_meta(b)
    a_atlas = a.get("atlas") or {}
    b_atlas = b.get("atlas") or {}
    a_world = a_atlas.get("world_model") or {}
    b_world = b_atlas.get("world_model") or {}
    a_deep = a_atlas.get("deep") or {}
    b_deep = b_atlas.get("deep") or {}

    claims: List[Dict[str, Any]] = []
    deltas: List[Dict[str, Any]] = []
    triggers: List[Dict[str, Any]] = []

    def add_delta(entry: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if entry:
            deltas.append(entry)
        return entry

    a_parent = _best_parent(a_atlas.get("metrics") or [])
    b_parent = _best_parent(b_atlas.get("metrics") or [])
    if a_parent and b_parent:
        entry = add_delta(_delta_entry(
            "Parent probe",
            a_parent.get("parent_accuracy"),
            b_parent.get("parent_accuracy"),
            "percent",
            lower_is_better=False,
            evidence=("metrics", "objects", "world"),
        ))
        if entry:
            a_score = _as_float(a_parent.get("parent_accuracy")) or 0
            b_score = _as_float(b_parent.get("parent_accuracy")) or 0
            change = "gain" if b_score >= a_score else "drop"
            claims.append(_claim(
                "probe",
                "Parent probe",
                f"Parent-probe accuracy was {entry['before']} at its best layer in A "
                f"and {entry['after']} in B. That is a {abs(b_score - a_score) * 100:.0f}-point "
                f"{change}; the best layer moved from {a_parent.get('layer')} to {b_parent.get('layer')}.",
                ("metrics", "objects", "world"),
                entry,
            ))

    a_prec = (a_world.get("precision_related") or [[]])[-1]
    b_prec = (b_world.get("precision_related") or [[]])[-1]
    a_prec_value = a_prec[2] if len(a_prec) > 2 else None
    b_prec_value = b_prec[2] if len(b_prec) > 2 else None
    if a_prec_value is not None and b_prec_value is not None:
        entry = add_delta(_delta_entry(
            "3-NN precision",
            a_prec_value,
            b_prec_value,
            "percent",
            lower_is_better=False,
            evidence=("world", "arrows", "objects"),
        ))
        if entry:
            a_v = _as_float(a_prec_value) or 0
            b_v = _as_float(b_prec_value) or 0
            change = "gain" if b_v >= a_v else "drop"
            claims.append(_claim(
                "graph",
                "Ontology neighbourhoods",
                f"Ontology-aware 3-nearest-neighbour precision moved from {entry['before']} "
                f"to {entry['after']}, a {abs(b_v - a_v) * 100:.0f}-point {change}. "
                "This measures whether nearby concepts in the model share the same ontology neighbourhood.",
                ("world", "arrows", "objects"),
                entry,
            ))

    a_proc = (a_deep.get("graph_procrustes") or [None])[-1]
    b_proc = (b_deep.get("graph_procrustes") or [None])[-1]
    if a_proc is not None and b_proc is not None:
        entry = add_delta(_delta_entry(
            "Graph Procrustes",
            a_proc,
            b_proc,
            "number",
            lower_is_better=False,
            evidence=("world", "topology", "arrows"),
        ))
        if entry:
            a_v = _as_float(a_proc) or 0
            b_v = _as_float(b_proc) or 0
            direction = "weakened" if b_v < a_v else "strengthened"
            claims.append(_claim(
                "topology_alignment",
                "Graph geometry",
                f"Graph-spectrum Procrustes alignment at the final layer {direction} "
                f"from {entry['before']} to {entry['after']}. Values closer to one mean "
                "the ontology is easier to recover as graph geometry.",
                ("world", "topology", "arrows"),
                entry,
            ))

    a_sem = a_flat.get("semantic_accuracy")
    b_sem = b_flat.get("semantic_accuracy")
    if a_sem is not None and b_sem is not None:
        entry = add_delta(_delta_entry(
            "Semantic accuracy",
            a_sem,
            b_sem,
            "percent",
            lower_is_better=False,
            evidence=("semantic", "examples", "milestones"),
        ))
        if entry:
            a_v = _as_float(a_sem) or 0
            b_v = _as_float(b_sem) or 0
            change = "gain" if b_v >= a_v else "drop"
            claims.append(_claim(
                "semantic",
                "Semantic accuracy",
                f"Semantic accuracy moved from {entry['before']} to {entry['after']}, "
                f"a {abs(b_v - a_v) * 100:.0f}-point {change}.",
                ("semantic", "examples", "milestones"),
                entry,
            ))

    a_space = a_flat.get("space_rate")
    b_space = b_flat.get("space_rate")
    if a_space is not None and b_space is not None:
        entry = add_delta(_delta_entry(
            "Word separation",
            a_space,
            b_space,
            "percent",
            lower_is_better=False,
            evidence=("examples", "milestones", "stats"),
        ))
        if entry:
            a_v = _as_float(a_space) or 0
            b_v = _as_float(b_space) or 0
            change = "gain" if b_v >= a_v else "drop"
            claims.append(_claim(
                "spacing",
                "Word separation",
                f"Word separation moved from {entry['before']} to {entry['after']}, "
                f"a {abs(b_v - a_v) * 100:.0f}-point {change}. The score is the share of "
                "generated samples that keep at least one space between words.",
                ("examples", "milestones", "stats"),
                entry,
            ))

    a_val = a_flat.get("val_loss")
    b_val = b_flat.get("val_loss")
    if a_val is not None and b_val is not None:
        entry = add_delta(_delta_entry(
            "Validation loss",
            a_val,
            b_val,
            "number",
            lower_is_better=True,
            evidence=("metrics", "milestones", "stats"),
        ))
        if entry:
            a_v = _as_float(a_val) or 0
            b_v = _as_float(b_val) or 0
            direction = "fell" if b_v < a_v else "rose"
            claims.append(_claim(
                "val_loss",
                "Validation loss",
                f"Validation loss {direction} from {entry['before']} to {entry['after']}, "
                f"a change of {abs(b_v - a_v):.3f}. Lower validation loss means the model "
                "predicts held-out text better.",
                ("metrics", "milestones", "stats"),
                entry,
            ))

    a_train = a_flat.get("train_loss")
    b_train = b_flat.get("train_loss")
    if a_train is not None and b_train is not None:
        entry = add_delta(_delta_entry(
            "Training loss",
            a_train,
            b_train,
            "number",
            lower_is_better=True,
            evidence=("metrics", "milestones", "stats"),
        ))
        if entry:
            a_v = _as_float(a_train) or 0
            b_v = _as_float(b_train) or 0
            direction = "fell" if b_v < a_v else "rose"
            claims.append(_claim(
                "train_loss",
                "Training loss",
                f"Training loss {direction} from {entry['before']} to {entry['after']}, "
                f"a change of {abs(b_v - a_v):.3f}.",
                ("metrics", "milestones", "stats"),
                entry,
            ))

    a_lr = a_flat.get("lr")
    b_lr = b_flat.get("lr")
    if a_lr is not None and b_lr is not None:
        entry = add_delta(_delta_entry(
            "Learning rate",
            a_lr,
            b_lr,
            "lr",
            evidence=("metrics", "milestones", "stats"),
        ))
        if entry:
            a_v = _as_float(a_lr) or 0
            b_v = _as_float(b_lr) or 0
            if a_v > 0:
                ratio = (b_v - a_v) / a_v * 100
                direction = "lower" if b_v < a_v else "higher"
                claims.append(_claim(
                    "lr",
                    "Learning rate",
                    f"The learning rate moved from {entry['before']} to {entry['after']}, "
                    f"about {abs(ratio):.0f}% {direction}.",
                    ("metrics", "milestones", "stats"),
                    entry,
                ))

    a_tda = ((a.get("stats") or {}).get("topology") or {}).get("layers") or []
    b_tda = ((b.get("stats") or {}).get("topology") or {}).get("layers") or []
    if a_tda and b_tda:
        a_b1 = max((int(layer.get("max_betti1", 0)) for layer in a_tda), default=0)
        b_b1 = max((int(layer.get("max_betti1", 0)) for layer in b_tda), default=0)
        entry = add_delta(_delta_entry(
            "Max beta1",
            a_b1,
            b_b1,
            "int",
            evidence=("topology", "world", "stats"),
        ))
        if entry:
            direction = "fell" if b_b1 < a_b1 else "rose"
            if b_b1 < a_b1:
                meaning = ("Fewer loops mean the concept manifold closes into fewer internal "
                           "clusters under the Rips filtration.")
            elif b_b1 > a_b1:
                meaning = ("More loops can mean new separated clusters, but can also be a "
                           "sign of noisier geometry.")
            else:
                meaning = "The loop count stayed the same."
            claims.append(_claim(
                "betti",
                "Concept-manifold loops",
                f"The largest first Betti number {direction} from {a_b1} to {b_b1}. {meaning}",
                ("topology", "world", "stats"),
                entry,
            ))

    a_rank = a_flat.get("effective_rank")
    if a_rank is None:
        a_rank = (a_world.get("effective_rank") or [None])[-1]
    b_rank = b_flat.get("effective_rank")
    if b_rank is None:
        b_rank = (b_world.get("effective_rank") or [None])[-1]
    if a_rank is not None and b_rank is not None:
        entry = add_delta(_delta_entry(
            "Effective rank",
            a_rank,
            b_rank,
            "rank",
            evidence=("world", "stats", "metrics"),
        ))
        if entry:
            a_v = _as_float(a_rank) or 0
            b_v = _as_float(b_rank) or 0
            direction = "rose" if b_v > a_v else "fell"
            claims.append(_claim(
                "rank",
                "Effective rank",
                f"Effective rank {direction} from {entry['before']} to {entry['after']}. "
                "A larger value means the representation uses more independent directions.",
                ("world", "stats", "metrics"),
                entry,
            ))

    a_correct = a_flat.get("correct_count")
    b_correct = b_flat.get("correct_count")
    a_total = a_flat.get("sample_count")
    b_total = b_flat.get("sample_count")
    if a_correct is not None and b_correct is not None:
        entry = add_delta(_delta_entry(
            "Correct samples",
            a_correct,
            b_correct,
            "int",
            lower_is_better=False,
            evidence=("examples", "milestones", "stats"),
        ))
        if entry:
            a_text = f"{int(a_correct)}/" + (f"{int(a_total)}" if a_total else "?")
            b_text = f"{int(b_correct)}/" + (f"{int(b_total)}" if b_total else "?")
            claims.append(_claim(
                "samples",
                "Correct live samples",
                f"Correct live samples moved from {a_text} to {b_text}.",
                ("examples", "milestones", "stats"),
                entry,
            ))

    if not claims:
        claims.append({
            "id": "empty",
            "title": "Not enough data",
            "text": "Not enough comparable analysis data is stored for these two milestones yet.",
            "evidence": ["milestones"],
            "tone": "neutral",
        })

    # Why the later milestone exists.
    b_kind = str(b_meta.get("kind") or "").lower()
    b_label = b_meta.get("label") or b_meta.get("key") or b_meta.get("name")
    if b_kind == "auto":
        triggers.append({
            "kind": "trigger",
            "title": "Automatic milestone",
            "text": f"This snapshot was saved automatically because its condition was met: {b_label}.",
            "evidence": ["milestones", "stats"],
            "confidence": "high",
        })
    elif b_kind == "manual":
        triggers.append({
            "kind": "trigger",
            "title": "Manual snapshot",
            "text": f"This snapshot was saved manually as “{b_label}”, so it marks a chosen point rather than a threshold crossing.",
            "evidence": ["milestones"],
            "confidence": "high",
        })
    else:
        triggers.append({
            "kind": "trigger",
            "title": "Stored snapshot",
            "text": f"The later snapshot is labelled “{b_label}”.",
            "evidence": ["milestones"],
            "confidence": "medium",
        })

    b_keys = b_flat.get("keys")
    b_labels = b_flat.get("labels")
    if isinstance(b_keys, list) and len(b_keys) > 1:
        label_text = ", ".join(str(item) for item in (b_labels or b_keys))
        triggers.append({
            "kind": "trigger",
            "title": "Several conditions met",
            "text": f"More than one milestone condition fired at this step: {label_text}.",
            "evidence": ["milestones", "stats"],
            "confidence": "high",
        })

    a_step = _as_float(a_meta.get("step"))
    b_step = _as_float(b_meta.get("step"))
    a_created = a_meta.get("created")
    b_created = b_meta.get("created")
    gap_seconds = _seconds_between(a_created, b_created)
    if a_step is not None and b_step is not None and b_step > a_step:
        gap_text = f"Training advanced {int(b_step - a_step)} steps between the snapshots"
        if gap_seconds is not None and gap_seconds > 0:
            gap_text += f" in about {_duration(gap_seconds)}"
        triggers.append({
            "kind": "context",
            "title": "Time between snapshots",
            "text": gap_text + ". A longer gap means accumulated optimisation is a more likely cause than a single event.",
            "evidence": ["milestones", "metrics"],
            "confidence": "medium",
        })

    if a_lr is not None and b_lr is not None:
        a_lr_value = _as_float(a_lr) or 0
        b_lr_value = _as_float(b_lr) or 0
        if a_lr_value > 0:
            change = (b_lr_value - a_lr_value) / a_lr_value
            if change <= -0.15:
                triggers.append({
                    "kind": "driver",
                    "title": "Learning-rate decay",
                    "text": f"The learning rate fell from {_fmt_value(a_lr_value, 'lr')} to {_fmt_value(b_lr_value, 'lr')} "
                            f"({abs(change) * 100:.0f}% lower). Smaller updates can make later changes calmer and more local, "
                            "especially during the decay phase of a one-cycle schedule.",
                    "evidence": ["metrics", "milestones", "stats"],
                    "confidence": "medium",
                })
            elif change >= 0.15:
                triggers.append({
                    "kind": "driver",
                    "title": "Learning-rate increase",
                    "text": f"The learning rate rose from {_fmt_value(a_lr_value, 'lr')} to {_fmt_value(b_lr_value, 'lr')} "
                            f"({abs(change) * 100:.0f}% higher). Larger updates can increase exploration and may explain "
                            "a sudden reorganisation.",
                    "evidence": ["metrics", "milestones", "stats"],
                    "confidence": "medium",
                })

    if a_val is not None and b_val is not None:
        a_val_value = _as_float(a_val) or 0
        b_val_value = _as_float(b_val) or 0
        if b_val_value < a_val_value - 0.02:
            triggers.append({
                "kind": "driver",
                "title": "Validation loss improved",
                "text": f"Validation loss fell by {abs(b_val_value - a_val_value):.3f}. Additional optimisation is a plausible driver "
                        "of the later snapshot, rather than a change in the ontology itself.",
                "evidence": ["metrics", "milestones", "stats"],
                "confidence": "medium",
            })
        elif b_val_value > a_val_value + 0.02:
            triggers.append({
                "kind": "warning",
                "title": "Validation loss got worse",
                "text": f"Validation loss rose by {abs(b_val_value - a_val_value):.3f}. The later snapshot may capture a noisier phase "
                        "or the start of overfitting.",
                "evidence": ["metrics", "milestones", "stats"],
                "confidence": "medium",
            })

    if a_parent and b_parent and a_prec_value is not None and b_prec_value is not None:
        a_parent_value = _as_float(a_parent.get("parent_accuracy")) or 0
        b_parent_value = _as_float(b_parent.get("parent_accuracy")) or 0
        a_prec_value_f = _as_float(a_prec_value) or 0
        b_prec_value_f = _as_float(b_prec_value) or 0
        if b_parent_value < a_parent_value and b_prec_value_f > a_prec_value_f:
            triggers.append({
                "kind": "pattern",
                "title": "Local structure improved while the parent axis weakened",
                "text": "Parent-probe accuracy fell while 3-NN precision rose. That pattern suggests the representation reorganised "
                        "toward local ontology neighbourhoods even though a single linear parent direction became weaker.",
                "evidence": ["world", "objects", "arrows"],
                "confidence": "medium",
            })
        elif b_parent_value > a_parent_value and b_prec_value_f < a_prec_value_f:
            triggers.append({
                "kind": "pattern",
                "title": "Parent axis improved while local neighbours got worse",
                "text": "Parent-probe accuracy rose while 3-NN precision fell. The model may have strengthened a global parent direction "
                        "at the cost of fine-grained ontology neighbourhoods.",
                "evidence": ["world", "objects", "arrows"],
                "confidence": "medium",
            })

    if a_sem is not None and b_sem is not None and a_space is not None and b_space is not None:
        a_sem_value = _as_float(a_sem) or 0
        b_sem_value = _as_float(b_sem) or 0
        a_space_value = _as_float(a_space) or 0
        b_space_value = _as_float(b_space) or 0
        if b_sem_value > a_sem_value and b_space_value > a_space_value:
            triggers.append({
                "kind": "pattern",
                "title": "Quality and spacing moved together",
                "text": "Semantic accuracy and word separation improved together. The quality gain may therefore come partly from "
                        "cleaner token boundaries, not only from new ontology knowledge.",
                "evidence": ["semantic", "examples", "milestones"],
                "confidence": "medium",
            })

    if a_tda and b_tda and a_prec_value is not None and b_prec_value is not None:
        a_b1_value = max((int(layer.get("max_betti1", 0)) for layer in a_tda), default=0)
        b_b1_value = max((int(layer.get("max_betti1", 0)) for layer in b_tda), default=0)
        a_prec_value_f = _as_float(a_prec_value) or 0
        b_prec_value_f = _as_float(b_prec_value) or 0
        if b_b1_value < a_b1_value and b_prec_value_f > a_prec_value_f:
            triggers.append({
                "kind": "pattern",
                "title": "Manifold simplified as neighbours tightened",
                "text": "The loop count fell while local precision rose. Fewer loops can reflect tighter, better separated clusters.",
                "evidence": ["topology", "world", "arrows"],
                "confidence": "medium",
            })

    if a_proc is not None and b_proc is not None:
        a_proc_value = _as_float(a_proc) or 0
        b_proc_value = _as_float(b_proc) or 0
        if b_proc_value < a_proc_value - 0.005:
            triggers.append({
                "kind": "warning",
                "title": "Graph alignment weakened",
                "text": "Graph-spectrum alignment fell. The ontology may be less recoverable as a single graph geometry in the later snapshot.",
                "evidence": ["world", "topology", "arrows"],
                "confidence": "medium",
            })
        elif b_proc_value > a_proc_value + 0.005:
            triggers.append({
                "kind": "driver",
                "title": "Graph alignment improved",
                "text": "Graph-spectrum alignment rose, so the later concept geometry is easier to match to the ontology graph.",
                "evidence": ["world", "topology", "arrows"],
                "confidence": "medium",
            })

    triggers.append({
        "kind": "caveat",
        "title": "What these snapshots do not record",
        "text": "The milestones do not store the exact data order, curriculum stage or hyperparameter edits between them. "
                "If you changed any of those, treat the metric pattern as a hint rather than proof.",
        "evidence": ["milestones", "stats"],
        "confidence": "info",
    })

    overview = {
        "a": {
            "step": _as_float(a_meta.get("step")),
            "label": a_meta.get("label") or a_meta.get("name"),
            "kind": a_meta.get("kind"),
            "created": a_meta.get("created"),
        },
        "b": {
            "step": _as_float(b_meta.get("step")),
            "label": b_meta.get("label") or b_meta.get("name"),
            "kind": b_meta.get("kind"),
            "created": b_meta.get("created"),
        },
        "step_delta": (int(b_step - a_step) if a_step is not None and b_step is not None else None),
        "time_delta": gap_seconds,
        "time_text": _duration(gap_seconds) if gap_seconds is not None and gap_seconds > 0 else "",
    }
    return {
        "overview": overview,
        "deltas": deltas,
        "claims": claims,
        "triggers": triggers,
    }


def compare_narratives(a: Dict[str, Any], b: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Backward-compatible sentence list for older callers."""
    return compare_milestone_report(a, b)["claims"]
