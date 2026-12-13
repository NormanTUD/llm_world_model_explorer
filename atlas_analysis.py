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


def compare_narratives(
    a: Dict[str, Any],
    b: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Return sentence-level English claims with clickable evidence groups."""
    claims: List[Dict[str, Any]] = []

    def metric(atlas: Dict[str, Any], key: str, default=None):
        return (atlas.get("meta") or {}).get(key, default)

    a_meta = a.get("meta", {})
    b_meta = b.get("meta", {})
    a_metrics = a.get("metrics", [])
    b_metrics = b.get("metrics", [])

    def best_parent(metrics):
        best = None
        for item in metrics:
            if item.get("parent_accuracy") is None:
                continue
            if best is None or item["parent_accuracy"] > best["parent_accuracy"]:
                best = item
        return best

    a_best = best_parent(a_metrics)
    b_best = best_parent(b_metrics)
    if a_best and b_best:
        delta = (b_best["parent_accuracy"] or 0) - (a_best["parent_accuracy"] or 0)
        claims.append({
            "id": "probe",
            "text": f"Parent-probe accuracy moved from {a_best['parent_accuracy'] * 100:.0f}% at {a_best['layer']} to {b_best['parent_accuracy'] * 100:.0f}% at {b_best['layer']} ({delta * 100:+.0f} points).",
            "evidence": ["metrics", "objects", "world"],
        })

    a_world = a.get("world_model") or {}
    b_world = b.get("world_model") or {}
    a_prec = (a_world.get("precision_related") or [[]])[-1]
    b_prec = (b_world.get("precision_related") or [[]])[-1]
    if len(a_prec) > 2 and len(b_prec) > 2 and a_prec[2] is not None and b_prec[2] is not None:
        claims.append({
            "id": "graph",
            "text": f"Internal 3-nearest-neighbour precision against the ontology changed from {a_prec[2] * 100:.0f}% to {b_prec[2] * 100:.0f}%.",
            "evidence": ["world", "arrows", "objects"],
        })

    a_deep = a.get("deep") or {}
    b_deep = b.get("deep") or {}
    if a_deep.get("graph_procrustes") and b_deep.get("graph_procrustes"):
        a_val = a_deep["graph_procrustes"][-1] or 0
        b_val = b_deep["graph_procrustes"][-1] or 0
        claims.append({
            "id": "topology_alignment",
            "text": f"Graph-spectrum Procrustes alignment at the final stream changed from {a_val:.3f} to {b_val:.3f}; a value closer to one means the ontology is recoverable as graph geometry.",
            "evidence": ["world", "topology", "arrows"],
        })

    a_metrics = a.get("_milestone_meta") or {}
    b_metrics = b.get("_milestone_meta") or {}
    if a_metrics.get("semantic_accuracy") is not None and b_metrics.get("semantic_accuracy") is not None:
        claims.append({
            "id": "semantic",
            "text": f"Semantic accuracy went from {a_metrics['semantic_accuracy'] * 100:.0f}% to {b_metrics['semantic_accuracy'] * 100:.0f}%.",
            "evidence": ["semantic", "examples", "milestones"],
        })
    if a_metrics.get("space_rate") is not None and b_metrics.get("space_rate") is not None:
        claims.append({
            "id": "spacing",
            "text": f"Word-separation score went from {a_metrics['space_rate'] * 100:.0f}% to {b_metrics['space_rate'] * 100:.0f}%.",
            "evidence": ["examples", "milestones", "stats"],
        })

    a_tda = ((a.get("_stats") or {}).get("topology") or {}).get("layers") or []
    b_tda = ((b.get("_stats") or {}).get("topology") or {}).get("layers") or []
    if a_tda and b_tda:
        a_b1 = max((layer.get("max_betti1", 0) for layer in a_tda), default=0)
        b_b1 = max((layer.get("max_betti1", 0) for layer in b_tda), default=0)
        claims.append({
            "id": "betti",
            "text": f"The maximum first Betti number of the concept manifold changed from {a_b1} to {b_b1}; loops are internal clusters that close up under the Rips filtration.",
            "evidence": ["topology", "world", "stats"],
        })
    if not claims:
        claims.append({
            "id": "empty",
            "text": "Not enough comparable analysis data is stored for these two milestones yet.",
            "evidence": ["milestones"],
        })
    return claims
