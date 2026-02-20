"""Causal discovery algorithms — PC, GES, FCI wrappers with lightweight fallback."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import networkx as nx
import numpy as np

from whatchanged.config import DiscoveryAlgorithm
from whatchanged.discovery.constraints import BackgroundKnowledge
from whatchanged.discovery.independence import fisher_z_test

logger = logging.getLogger(__name__)

# Try importing causal-learn (optional heavy dependency)
try:
    from causallearn.search.ConstraintBased.PC import pc as causallearn_pc
    from causallearn.search.ScoreBased.GES import ges as causallearn_ges

    HAS_CAUSAL_LEARN = True
except ImportError:
    HAS_CAUSAL_LEARN = False
    logger.debug("causal-learn not installed — using lightweight fallback")


@dataclass
class CausalGraph:
    """A discovered causal structure."""

    nodes: list[str]
    edges: list[tuple[str, str, float]]  # (cause, effect, strength)
    discovery_method: str
    confidence: dict[tuple[str, str], float] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_networkx(self) -> nx.DiGraph:
        """Convert to a NetworkX directed graph."""
        G = nx.DiGraph()
        G.add_nodes_from(self.nodes)
        for cause, effect, strength in self.edges:
            G.add_edge(cause, effect, weight=strength)
        return G

    @property
    def num_edges(self) -> int:
        return len(self.edges)


def discover_graph(
    data: np.ndarray,
    column_names: list[str],
    *,
    algorithm: DiscoveryAlgorithm = DiscoveryAlgorithm.PC,
    alpha: float = 0.05,
    background_knowledge: BackgroundKnowledge | None = None,
) -> CausalGraph:
    """
    Discover causal structure from observational data.

    Uses causal-learn if available, otherwise falls back to a lightweight
    scipy-based implementation.

    Args:
        data: (n_samples, n_variables) array
        column_names: Variable names corresponding to columns
        algorithm: Discovery algorithm (PC, GES, FCI)
        alpha: Significance level for independence tests
        background_knowledge: Domain constraints

    Returns:
        CausalGraph with discovered edges
    """
    n_samples, n_vars = data.shape
    logger.info(
        "Running %s algorithm on %d samples × %d variables (α=%.3f)",
        algorithm.value.upper(),
        n_samples,
        n_vars,
        alpha,
    )

    bk = background_knowledge or BackgroundKnowledge()

    if HAS_CAUSAL_LEARN and algorithm in (DiscoveryAlgorithm.PC, DiscoveryAlgorithm.GES):
        return _discover_causallearn(data, column_names, algorithm, alpha, bk)

    # Lightweight fallback: partial correlation-based discovery
    return _discover_lightweight(data, column_names, alpha, bk)


def _discover_causallearn(
    data: np.ndarray,
    column_names: list[str],
    algorithm: DiscoveryAlgorithm,
    alpha: float,
    bk: BackgroundKnowledge,
) -> CausalGraph:
    """Use causal-learn library for discovery."""
    if algorithm == DiscoveryAlgorithm.PC:
        result = causallearn_pc(data, alpha=alpha, indep_test="fisherz")
        adj_matrix = result.G.graph  # type: ignore
        method = "pc (causal-learn)"
    elif algorithm == DiscoveryAlgorithm.GES:
        result = causallearn_ges(data, score_func="local_score_BIC")
        adj_matrix = result["G"].graph  # type: ignore
        method = "ges (causal-learn)"
    else:
        return _discover_lightweight(data, column_names, alpha, bk)

    edges = []
    confidence: dict[tuple[str, str], float] = {}

    for i in range(len(column_names)):
        for j in range(len(column_names)):
            if i == j:
                continue
            # causal-learn: adj_matrix[i,j] = -1 and adj_matrix[j,i] = 1 means i → j
            if adj_matrix[i, j] == -1 and adj_matrix[j, i] == 1:
                cause = column_names[i]
                effect = column_names[j]
                if bk.is_forbidden(cause, effect):
                    continue
                # Estimate edge strength via correlation
                strength = abs(float(np.corrcoef(data[:, i], data[:, j])[0, 1]))
                edges.append((cause, effect, round(strength, 3)))
                confidence[(cause, effect)] = round(strength, 3)

    # Add required edges that are missing
    for cause, effect in bk.required_edges:
        if cause in column_names and effect in column_names:
            if not any(e[0] == cause and e[1] == effect for e in edges):
                ci = column_names.index(cause)
                ei = column_names.index(effect)
                s = abs(float(np.corrcoef(data[:, ci], data[:, ei])[0, 1]))
                edges.append((cause, effect, round(s, 3)))

    graph = CausalGraph(
        nodes=column_names,
        edges=edges,
        discovery_method=method,
        confidence=confidence,
    )
    logger.info("Discovered %d edges using %s", len(edges), method)
    return graph


def _discover_lightweight(
    data: np.ndarray,
    column_names: list[str],
    alpha: float,
    bk: BackgroundKnowledge,
) -> CausalGraph:
    """
    Lightweight PC-like algorithm using Fisher's Z test.

    This is a simplified version that:
    1. Tests all pairs for unconditional independence
    2. Tests conditional independence on each single variable
    3. Orients edges using simple heuristics (v-structures)
    """
    n_vars = len(column_names)
    # Start with fully connected undirected graph
    skeleton: set[tuple[int, int]] = set()
    for i, j in combinations(range(n_vars), 2):
        skeleton.add((i, j))

    sep_sets: dict[tuple[int, int], list[int]] = {}

    # Phase 1: Remove edges where unconditional independence holds
    to_remove = set()
    for i, j in skeleton:
        p_val, is_indep = fisher_z_test(data, i, j, [], alpha)
        if is_indep:
            to_remove.add((i, j))
            sep_sets[(i, j)] = []
            sep_sets[(j, i)] = []
    skeleton -= to_remove

    # Phase 2: Conditional independence (condition on each other variable)
    to_remove = set()
    for i, j in list(skeleton):
        for k in range(n_vars):
            if k == i or k == j:
                continue
            p_val, is_indep = fisher_z_test(data, i, j, [k], alpha)
            if is_indep:
                to_remove.add((i, j))
                sep_sets[(i, j)] = [k]
                sep_sets[(j, i)] = [k]
                break
    skeleton -= to_remove

    # Phase 3: Orient edges using v-structures
    # If i - k - j and k not in sep(i,j), orient as i → k ← j
    directed: set[tuple[int, int]] = set()
    undirected: set[tuple[int, int]] = set(skeleton)

    for i, j in combinations(range(n_vars), 2):
        if (i, j) in skeleton or (j, i) in skeleton:
            continue
        # i and j are NOT adjacent — check for v-structure through k
        for k in range(n_vars):
            if k == i or k == j:
                continue
            i_k = (min(i, k), max(i, k)) in skeleton
            j_k = (min(j, k), max(j, k)) in skeleton
            if i_k and j_k:
                sep = sep_sets.get((i, j), sep_sets.get((j, i), []))
                if k not in sep:
                    # V-structure: i → k ← j
                    directed.add((i, k))
                    directed.add((j, k))
                    undirected.discard((min(i, k), max(i, k)))
                    undirected.discard((min(j, k), max(j, k)))

    # Convert remaining undirected edges — orient by correlation strength heuristic
    for i, j in undirected:
        corr_i = np.mean(np.abs(np.corrcoef(data[:, i], data.T)[0, 1:]))
        corr_j = np.mean(np.abs(np.corrcoef(data[:, j], data.T)[0, 1:]))
        if corr_i >= corr_j:
            directed.add((i, j))
        else:
            directed.add((j, i))

    # Build edges with strength
    edges = []
    confidence: dict[tuple[str, str], float] = {}
    for i, j in directed:
        cause = column_names[i]
        effect = column_names[j]
        if bk.is_forbidden(cause, effect):
            continue
        strength = abs(float(np.corrcoef(data[:, i], data[:, j])[0, 1]))
        edges.append((cause, effect, round(strength, 3)))
        confidence[(cause, effect)] = round(strength, 3)

    # Add required edges
    for cause, effect in bk.required_edges:
        if cause in column_names and effect in column_names:
            if not any(e[0] == cause and e[1] == effect for e in edges):
                ci = column_names.index(cause)
                ei = column_names.index(effect)
                s = abs(float(np.corrcoef(data[:, ci], data[:, ei])[0, 1]))
                edges.append((cause, effect, round(s, 3)))

    graph = CausalGraph(
        nodes=column_names,
        edges=edges,
        discovery_method="pc-lightweight",
        confidence=confidence,
    )
    logger.info("Discovered %d edges using lightweight PC (fallback)", len(edges))
    return graph
