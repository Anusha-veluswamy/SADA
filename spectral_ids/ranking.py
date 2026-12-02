"""Node ranking for SADA Stage 6b."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import networkx as nx

from .graph import TimeWindow
from .localization import LocalizationResult


@dataclass(frozen=True)
class RankingResult:
    """Result of ranking nodes within one flagged community."""

    window: int
    community_size: int = 0
    core_numbers: dict[str, int] = field(default_factory=dict)
    max_core_level: int = 0
    top_kcore_nodes: list[str] = field(default_factory=list)
    betweenness: dict[str, float] = field(default_factory=dict)
    top_betweenness_node: str | None = None
    top_betweenness_score: float = 0.0
    pagerank: dict[str, float] = field(default_factory=dict)
    top_pagerank_node: str | None = None
    top_pagerank_score: float = 0.0
    multi_ranked_nodes: list[str] = field(default_factory=list)


def build_community_subgraph(
    snapshot: TimeWindow,
    community_nodes: Iterable[str],
    edge_scores: dict[tuple[str, str], float] | None = None,
) -> nx.Graph:
    """Build the weighted subgraph induced by one flagged community."""
    community_nodes = tuple(community_nodes)
    node_set = set(community_nodes)
    subgraph = nx.Graph()
    subgraph.add_nodes_from(community_nodes)

    if edge_scores is not None:
        for (source, destination), score in edge_scores.items():
            if source not in node_set or destination not in node_set:
                continue
            if source == destination or score <= 0:
                continue
            subgraph.add_edge(source, destination, weight=float(score))
        return subgraph

    for communication in snapshot.communications:
        if communication.weight <= 0:
            continue
        if communication.source not in node_set or communication.destination not in node_set:
            continue
        if communication.source == communication.destination:
            continue
        if subgraph.has_edge(communication.source, communication.destination):
            subgraph[communication.source][communication.destination]["weight"] += communication.weight
        else:
            subgraph.add_edge(
                communication.source,
                communication.destination,
                weight=float(communication.weight),
            )

    return subgraph


def compute_kcore(subgraph: nx.Graph) -> tuple[dict[str, int], int, list[str]]:
    """Compute K-core decomposition of the community subgraph."""
    clean = subgraph.copy()
    clean.remove_edges_from(nx.selfloop_edges(clean))
    core_numbers = nx.core_number(clean) if clean.number_of_nodes() else {}
    max_core_level = max(core_numbers.values()) if core_numbers else 0
    top_kcore_nodes = sorted(
        node
        for node, core_level in core_numbers.items()
        if core_level == max_core_level
    )
    return core_numbers, max_core_level, top_kcore_nodes


def compute_betweenness(subgraph: nx.Graph) -> dict[str, float]:
    """Compute weighted betweenness centrality."""
    distances = subgraph.copy()
    for _, _, data in distances.edges(data=True):
        weight = data.get("weight", 1.0)
        data["distance"] = 1.0 / weight if weight > 0 else float("inf")
    return nx.betweenness_centrality(
        distances,
        weight="distance",
        normalized=True,
    )


def compute_pagerank(subgraph: nx.Graph) -> dict[str, float]:
    """Compute weighted PageRank within the community subgraph."""
    if subgraph.number_of_edges() == 0:
        node_count = max(subgraph.number_of_nodes(), 1)
        return {node: 1.0 / node_count for node in subgraph.nodes()}
    return nx.pagerank(subgraph, weight="weight")


def rank_community(
    snapshot: TimeWindow,
    community_nodes: Iterable[str],
    edge_scores: dict[tuple[str, str], float] | None = None,
) -> RankingResult:
    """Rank all three measures for one flagged community."""
    community_nodes = tuple(community_nodes)
    subgraph = build_community_subgraph(snapshot, community_nodes, edge_scores=edge_scores)
    core_numbers, max_core_level, top_kcore_nodes = compute_kcore(subgraph)
    betweenness = compute_betweenness(subgraph)
    pagerank = compute_pagerank(subgraph)

    top_betweenness_node = _top_scoring_node(betweenness)
    top_pagerank_node = _top_scoring_node(pagerank)
    top_betweenness_score = (
        betweenness[top_betweenness_node]
        if top_betweenness_node is not None
        else 0.0
    )
    top_pagerank_score = (
        pagerank[top_pagerank_node]
        if top_pagerank_node is not None
        else 0.0
    )

    # Core numbers tie heavily (often every node is in the same shell), so the k-core top-5
    # is ordered by core number and then by PageRank, never by node name.
    kcore_order = sorted(core_numbers, key=lambda n: (-core_numbers[n], -pagerank.get(n, 0.0), n))
    top5_kcore = set(kcore_order[:5])
    top5_betweenness = set(_top_nodes(betweenness, 5))
    top5_pagerank = set(_top_nodes(pagerank, 5))
    multi_ranked = sorted(
        (top5_kcore & top5_betweenness)
        | (top5_kcore & top5_pagerank)
        | (top5_betweenness & top5_pagerank)
    )

    return RankingResult(
        window=snapshot.index + 1,
        community_size=len(community_nodes),
        core_numbers=core_numbers,
        max_core_level=max_core_level,
        top_kcore_nodes=top_kcore_nodes,
        betweenness=betweenness,
        top_betweenness_node=top_betweenness_node,
        top_betweenness_score=top_betweenness_score,
        pagerank=pagerank,
        top_pagerank_node=top_pagerank_node,
        top_pagerank_score=top_pagerank_score,
        multi_ranked_nodes=multi_ranked,
    )


def rank_localizations(
    windows: Iterable[TimeWindow],
    localizations: Iterable[LocalizationResult],
) -> tuple[RankingResult, ...]:
    """Rank the flagged community from each localization result."""
    windows_by_number = {
        window.index + 1: window
        for window in windows
    }
    return tuple(
        rank_community(
            windows_by_number[localization.window],
            localization.flagged_community,
            edge_scores=localization.edge_scores or None,
        )
        for localization in localizations
        if localization.window in windows_by_number
    )


def _top_scoring_node(scores: dict[str, float]) -> str | None:
    if not scores:
        return None
    return _top_nodes(scores, 1)[0]


def _top_nodes(scores: dict[str, float], limit: int) -> list[str]:
    return sorted(
        scores,
        key=lambda node: (-scores[node], node),
    )[:limit]
