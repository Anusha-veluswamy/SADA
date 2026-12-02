"""Community localization for SADA Stage 6."""

from __future__ import annotations

from collections import defaultdict
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import networkx as nx
import numpy as np

from .graph import NetworkGraph, TimeWindow

try:
    import community as community_louvain
except ImportError:  # pragma: no cover - only used when python-louvain is installed
    community_louvain = None
else:  # pragma: no cover - depends on optional local environment packages
    if not hasattr(community_louvain, "best_partition"):
        community_louvain = None


@dataclass(frozen=True)
class LocalizationResult:
    """Result of localizing an anomalous window to a suspicious community."""

    window: int
    changed_nodes: list[str] = field(default_factory=list)
    partition: dict[str, int] = field(default_factory=dict)
    community_sizes: dict[int, int] = field(default_factory=dict)
    flagged_community_id: int | None = None
    flagged_community: list[str] = field(default_factory=list)
    flagged_concentration: float = 0.0
    modularity: float = 0.0
    node_scores: dict[str, float] = field(default_factory=dict)
    edge_scores: dict[tuple[str, str], float] = field(default_factory=dict)


STRUCTURAL_MIN_EDGE_WEIGHT = 20.0
STRUCTURAL_RARE_EDGE_PRESENCE = 0.02
STRUCTURAL_SCORE_THRESHOLD = 45.0
STRUCTURAL_NOVEL_EDGE_WEIGHT = 5.0
STRUCTURAL_EXCESS_WEIGHT_SCALE = 5000.0


@dataclass(frozen=True)
class TrafficBaselineModel:
    """Baseline communication model used to find excess/new attack structure."""

    nodes: tuple[str, ...]
    mean_adjacency: np.ndarray = field(repr=False)
    adjacency_std: np.ndarray = field(repr=False)
    presence_rate: np.ndarray = field(repr=False)
    mean_neighbor_count: np.ndarray = field(repr=False)
    std_neighbor_count: np.ndarray = field(repr=False)

    @classmethod
    def fit(
        cls,
        windows: Sequence[TimeWindow],
        nodes: Sequence[str],
        baseline_windows: int,
    ) -> "TrafficBaselineModel":
        if baseline_windows < 2:
            raise ValueError("baseline_windows must be at least 2")
        if baseline_windows > len(windows):
            raise ValueError("baseline_windows cannot exceed the number of windows")
        nodes = tuple(nodes)
        baseline_adjacencies = np.stack(
            [
                NetworkGraph(nodes, window.communications).adjacency
                for window in windows[:baseline_windows]
            ]
        )
        neighbor_counts = (baseline_adjacencies > 0).sum(axis=2)
        return cls(
            nodes=nodes,
            mean_adjacency=baseline_adjacencies.mean(axis=0),
            adjacency_std=baseline_adjacencies.std(axis=0),
            presence_rate=(baseline_adjacencies > 0).mean(axis=0),
            mean_neighbor_count=neighbor_counts.mean(axis=0),
            std_neighbor_count=np.maximum(
                neighbor_counts.std(axis=0),
                np.finfo(float).eps,
            ),
        )

    def adjacency(self, snapshot: TimeWindow) -> np.ndarray:
        return NetworkGraph(self.nodes, snapshot.communications).adjacency

    def node_scores(self, snapshot: TimeWindow) -> dict[str, float]:
        adjacency = self.adjacency(snapshot)
        novel_edges = (
            (adjacency >= STRUCTURAL_MIN_EDGE_WEIGHT)
            & (self.presence_rate <= STRUCTURAL_RARE_EDGE_PRESENCE)
        )
        np.fill_diagonal(novel_edges, False)
        novel_counts = novel_edges.sum(axis=1)
        neighbor_counts = (adjacency > 0).sum(axis=1)
        fanout_z = (neighbor_counts - self.mean_neighbor_count) / self.std_neighbor_count
        excess_weight = np.maximum(adjacency - self.mean_adjacency, 0.0).sum(axis=1)
        scores = (
            novel_counts * STRUCTURAL_NOVEL_EDGE_WEIGHT
            + np.maximum(fanout_z, 0.0)
            + excess_weight / STRUCTURAL_EXCESS_WEIGHT_SCALE
        )
        return {
            node: float(score)
            for node, score in zip(self.nodes, scores)
            if score > 0
        }

    def anomalous_edge_scores(
        self,
        snapshot: TimeWindow,
        seed_nodes: Iterable[str],
    ) -> dict[tuple[str, str], float]:
        adjacency = self.adjacency(snapshot)
        residual = adjacency - self.mean_adjacency
        std_floor = np.maximum(self.adjacency_std, 1.0)
        rare_edges = (
            (adjacency >= STRUCTURAL_MIN_EDGE_WEIGHT)
            & (self.presence_rate <= STRUCTURAL_RARE_EDGE_PRESENCE)
        )
        large_excess_edges = (
            (residual >= STRUCTURAL_MIN_EDGE_WEIGHT)
            & (residual >= 3.0 * std_floor)
        )
        edge_mask = rare_edges | large_excess_edges
        np.fill_diagonal(edge_mask, False)

        seed_set = set(seed_nodes)
        seed_indexes = {
            index
            for index, node in enumerate(self.nodes)
            if node in seed_set
        }
        scores: dict[tuple[str, str], float] = {}
        rows, columns = np.nonzero(np.triu(edge_mask, k=1))
        for row, column in zip(rows, columns):
            if seed_indexes and row not in seed_indexes and column not in seed_indexes:
                continue
            score = max(float(residual[row, column]), float(adjacency[row, column]))
            if score <= 0:
                continue
            edge = tuple(sorted((self.nodes[row], self.nodes[column])))
            scores[edge] = score
        return scores


def find_changed_nodes(
    nodes_current: Sequence[str],
    v2_current: Sequence[float],
    nodes_baseline: Sequence[str],
    v2_baseline: Sequence[float],
) -> list[str]:
    """Return node IDs whose Fiedler-vector sign flipped vs baseline."""
    if len(nodes_current) != len(v2_current):
        raise ValueError("nodes_current and v2_current must have the same length")
    if len(nodes_baseline) != len(v2_baseline):
        raise ValueError("nodes_baseline and v2_baseline must have the same length")

    v2_current = np.asarray(v2_current, dtype=float)
    v2_baseline = np.asarray(v2_baseline, dtype=float)
    baseline_sign = {
        node: float(np.sign(v2_baseline[index]))
        for index, node in enumerate(nodes_baseline)
    }
    current_sign = {
        node: float(np.sign(v2_current[index]))
        for index, node in enumerate(nodes_current)
    }

    changed = [
        node
        for node in current_sign
        if node in baseline_sign
        and baseline_sign[node] != 0
        and current_sign[node] != 0
        and baseline_sign[node] != current_sign[node]
    ]
    inverted_changed = [
        node
        for node in current_sign
        if node in baseline_sign
        and baseline_sign[node] != 0
        and current_sign[node] != 0
        and baseline_sign[node] != -current_sign[node]
    ]
    return changed if len(changed) <= len(inverted_changed) else inverted_changed


def run_louvain(
    snapshot: TimeWindow,
    nodes: Iterable[str] | None = None,
    random_state: int = 42,
) -> tuple[dict[str, int], float]:
    """Run Louvain community detection on one window's active weighted graph."""
    graph = _active_traffic_graph(snapshot, nodes)
    return _run_louvain_graph(graph, random_state)


def _run_louvain_graph(
    graph: nx.Graph,
    random_state: int = 42,
) -> tuple[dict[str, int], float]:
    """Run Louvain community detection on a prepared positive-weight graph."""
    if graph.number_of_nodes() == 0:
        return {}, 0.0
    if graph.number_of_edges() == 0:
        partition = {node: index for index, node in enumerate(graph.nodes())}
        return partition, 0.0

    if community_louvain is not None:
        partition = community_louvain.best_partition(
            graph,
            weight="weight",
            random_state=random_state,
        )
        modularity = community_louvain.modularity(partition, graph, weight="weight")
        return dict(partition), float(modularity)

    communities = nx.algorithms.community.louvain_communities(
        graph,
        weight="weight",
        seed=random_state,
    )
    partition = {
        node: community_id
        for community_id, community in enumerate(communities)
        for node in community
    }
    modularity = nx.algorithms.community.modularity(graph, communities, weight="weight")
    return partition, float(modularity)


def localize_window(
    snapshot: TimeWindow,
    v2_baseline: Sequence[float],
    nodes_baseline: Sequence[str],
    min_community_size: int = 3,
    random_state: int = 42,
    traffic_baseline: TrafficBaselineModel | None = None,
) -> LocalizationResult:
    """Localize the suspicious community within one flagged window."""
    if min_community_size < 1:
        raise ValueError("min_community_size must be at least 1")

    if traffic_baseline is not None:
        residual_result = _localize_residual_window(
            snapshot,
            traffic_baseline,
            min_community_size=min_community_size,
            random_state=random_state,
        )
        if residual_result is not None:
            return residual_result

    laplacian_current, nodes_current = compute_laplacian(snapshot)
    if len(nodes_current) == 0:
        return LocalizationResult(window=snapshot.index + 1)

    eigenvalues, eigenvectors = np.linalg.eigh(laplacian_current)
    fiedler_index = 1 if len(eigenvalues) > 1 else 0
    v2_current = eigenvectors[:, fiedler_index]
    changed_nodes = find_changed_nodes(
        nodes_current,
        v2_current,
        nodes_baseline,
        v2_baseline,
    )

    partition, modularity = run_louvain(
        snapshot,
        nodes_current,
        random_state=random_state,
    )
    (
        _community_members,
        community_sizes,
        flagged_community_id,
        flagged_community,
        flagged_concentration,
    ) = _select_flagged_community(partition, changed_nodes, min_community_size)

    return LocalizationResult(
        window=snapshot.index + 1,
        changed_nodes=changed_nodes,
        partition=partition,
        community_sizes=community_sizes,
        flagged_community_id=flagged_community_id,
        flagged_community=flagged_community,
        flagged_concentration=flagged_concentration,
        modularity=modularity,
    )


def localize_windows(
    windows: Iterable[TimeWindow],
    baseline_laplacian: np.ndarray,
    nodes: Sequence[str],
    window_numbers: Iterable[int],
    min_community_size: int = 3,
    random_state: int = 42,
    baseline_windows: int = 150,
) -> tuple[LocalizationResult, ...]:
    """Localize selected one-based window numbers using the baseline Laplacian."""
    windows = tuple(windows)
    baseline_laplacian = np.asarray(baseline_laplacian, dtype=float)
    if baseline_laplacian.ndim != 2 or baseline_laplacian.shape[0] != baseline_laplacian.shape[1]:
        raise ValueError("baseline_laplacian must be a square matrix")
    if baseline_laplacian.shape[0] != len(nodes):
        raise ValueError("baseline_laplacian shape must match nodes")

    _, baseline_eigenvectors = np.linalg.eigh(baseline_laplacian)
    fiedler_index = 1 if baseline_laplacian.shape[0] > 1 else 0
    v2_baseline = baseline_eigenvectors[:, fiedler_index]
    selected = set(window_numbers)
    traffic_baseline = TrafficBaselineModel.fit(windows, nodes, baseline_windows)

    return tuple(
        localize_window(
            window,
            v2_baseline,
            nodes,
            min_community_size=min_community_size,
            random_state=random_state,
            traffic_baseline=traffic_baseline,
        )
        for window in windows
        if window.index + 1 in selected
    )


def find_structural_anomaly_windows(
    windows: Iterable[TimeWindow],
    nodes: Sequence[str],
    baseline_windows: int = 150,
    score_threshold: float = STRUCTURAL_SCORE_THRESHOLD,
) -> dict[int, float]:
    """Return windows with a strong residual communication structure."""
    if score_threshold <= 0:
        raise ValueError("score_threshold must be positive")
    windows = tuple(windows)
    baseline = TrafficBaselineModel.fit(windows, nodes, baseline_windows)
    scores = {}
    for window in windows[baseline_windows:]:
        node_scores = baseline.node_scores(window)
        max_score = max(node_scores.values(), default=0.0)
        if max_score >= score_threshold:
            scores[window.index + 1] = max_score
    return scores


def _localize_residual_window(
    snapshot: TimeWindow,
    traffic_baseline: TrafficBaselineModel,
    min_community_size: int,
    random_state: int,
) -> LocalizationResult | None:
    node_scores = traffic_baseline.node_scores(snapshot)
    max_score = max(node_scores.values(), default=0.0)
    if max_score < STRUCTURAL_SCORE_THRESHOLD:
        return None

    seed_threshold = max(STRUCTURAL_SCORE_THRESHOLD, max_score * 0.6)
    seed_nodes = [
        node
        for node, score in node_scores.items()
        if score >= seed_threshold
    ]
    edge_scores = traffic_baseline.anomalous_edge_scores(snapshot, seed_nodes)
    if not edge_scores:
        return None

    participant_nodes = _participant_nodes_from_seed_edges(edge_scores, seed_nodes)
    edge_scores = {
        edge: score
        for edge, score in edge_scores.items()
        if edge[0] in participant_nodes and edge[1] in participant_nodes
    }
    graph = _graph_from_edge_scores(edge_scores)
    if graph.number_of_nodes() < min_community_size:
        return None

    partition = {node: 0 for node in sorted(graph.nodes)}
    community_sizes = {0: graph.number_of_nodes()}
    flagged_community_id = 0
    flagged_community = sorted(graph.nodes)
    flagged_concentration = 1.0
    modularity = 0.0

    return LocalizationResult(
        window=snapshot.index + 1,
        changed_nodes=sorted(graph.nodes),
        partition=partition,
        community_sizes=community_sizes,
        flagged_community_id=flagged_community_id,
        flagged_community=flagged_community,
        flagged_concentration=flagged_concentration,
        modularity=modularity,
        node_scores={node: round(node_scores.get(node, 0.0), 6) for node in sorted(graph.nodes)},
        edge_scores=edge_scores,
    )


def _participant_nodes_from_seed_edges(
    edge_scores: Mapping[tuple[str, str], float],
    seed_nodes: Iterable[str],
) -> set[str]:
    seed_set = set(seed_nodes)
    participants = set(seed_set)
    neighbor_counts: Counter[str] = Counter()

    for source, destination in edge_scores:
        source_is_seed = source in seed_set
        destination_is_seed = destination in seed_set
        if source_is_seed and destination_is_seed:
            participants.update((source, destination))
        elif source_is_seed:
            neighbor_counts[destination] += 1
        elif destination_is_seed:
            neighbor_counts[source] += 1

    if len(seed_set) <= 1:
        participants.update(neighbor_counts)
    else:
        participants.update(
            node
            for node, count in neighbor_counts.items()
            if count >= 2
        )
    return participants


def _graph_from_edge_scores(edge_scores: Mapping[tuple[str, str], float]) -> nx.Graph:
    graph = nx.Graph()
    for (source, destination), score in edge_scores.items():
        if score <= 0:
            continue
        graph.add_edge(source, destination, weight=float(score))
    return graph


def compute_laplacian(
    snapshot: TimeWindow,
    nodes: Iterable[str] | None = None,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return a window Laplacian and the node order used to build it."""
    nodes = tuple(nodes) if nodes is not None else _snapshot_nodes(snapshot)
    graph = NetworkGraph(nodes, snapshot.communications)
    return graph.laplacian(), nodes


def _select_flagged_community(
    partition: dict[str, int],
    changed_nodes: Iterable[str],
    min_community_size: int,
) -> tuple[dict[int, list[str]], dict[int, int], int | None, list[str], float]:
    community_members: dict[int, list[str]] = defaultdict(list)
    for node, community_id in partition.items():
        community_members[community_id].append(node)
    for members in community_members.values():
        members.sort()

    community_sizes = {
        community_id: len(members)
        for community_id, members in community_members.items()
    }
    changed_set = set(changed_nodes)
    best_community_id = None
    best_concentration = 0.0
    best_overlap = 0

    for community_id, members in community_members.items():
        if len(members) < min_community_size:
            continue
        overlap = sum(1 for member in members if member in changed_set)
        concentration = overlap / len(members)
        if overlap > best_overlap or (
            overlap == best_overlap and concentration > best_concentration
        ):
            best_overlap = overlap
            best_concentration = concentration
            best_community_id = community_id

    flagged_community = (
        community_members[best_community_id]
        if best_community_id is not None
        else []
    )
    return (
        dict(community_members),
        community_sizes,
        best_community_id,
        flagged_community,
        best_concentration,
    )


def _active_traffic_graph(snapshot: TimeWindow, nodes: Iterable[str] | None) -> nx.Graph:
    nodes = tuple(nodes) if nodes is not None else _snapshot_nodes(snapshot)
    weighted = NetworkGraph(nodes, snapshot.communications)
    graph = nx.Graph()
    graph.add_nodes_from(weighted.nodes)

    rows, columns = np.nonzero(np.triu(weighted.adjacency, k=1))
    for row, column in zip(rows, columns):
        weight = float(weighted.adjacency[row, column])
        if weight > 0:
            graph.add_edge(weighted.nodes[row], weighted.nodes[column], weight=weight)
    return graph


def _snapshot_nodes(snapshot: TimeWindow) -> tuple[str, ...]:
    return tuple(
        sorted(
            {
                endpoint
                for communication in snapshot.communications
                for endpoint in (communication.source, communication.destination)
            }
        )
    )
