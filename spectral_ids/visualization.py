"""Publication-ready static and animated views of time-evolving network graphs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import matplotlib

# Saving images and animations must work on headless analysis servers.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import networkx as nx
import numpy as np

from .graph import NetworkGraph, TimeWindow

NODE_STYLES = {
    "client": ("Client workstation", "#4E79A7"),
    "internal": ("Internal server", "#59A14F"),
    "web": ("Web/edge server", "#F28E2B"),
    "router": ("Router/switch", "#76B7B2"),
    "iot": ("IoT/peripheral", "#B07AA1"),
}
EDGE_STYLES = {
    "endpoint": ("Endpoint/service", "#B8C2CC"),
    "infrastructure": ("Infrastructure link", "#64748B"),
    "backbone": ("Router backbone", "#1E293B"),
    "attack": ("Attack traffic", "#E31A1C"),
}


@dataclass(frozen=True)
class VisualizationPaths:
    """Paths produced by :func:`create_visualizations`."""

    adjacency_heatmap: Path
    baseline_graph: Path
    graph_animation: Path


def node_type(node: str) -> str:
    """Return a display category from a simulation-style node name."""
    prefix = node.split("-", 1)[0].split("_", 1)[0]
    return prefix if prefix in NODE_STYLES else "client"


def create_visualizations(
    nodes: Iterable[str],
    windows: Sequence[TimeWindow],
    output_dir: str | Path,
    *,
    baseline_window: int = 1,
    animation_fps: int = 8,
) -> VisualizationPaths:
    """Create the adjacency heatmap, clean baseline graph, and all-window GIF.

    ``baseline_window`` is one-based so it matches the window numbers shown in
    reports and figures. The animation always includes every supplied window.
    """
    nodes = tuple(nodes)
    windows = tuple(windows)
    if not windows:
        raise ValueError("at least one time window is required for visualization")
    if not 1 <= baseline_window <= len(windows):
        raise ValueError("baseline_window must identify a supplied time window")
    if animation_fps <= 0:
        raise ValueError("animation_fps must be positive")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline = windows[baseline_window - 1]
    baseline_graph = NetworkGraph(nodes, baseline.communications)
    positions = _stable_layout(nodes, baseline_graph.adjacency)

    paths = VisualizationPaths(
        output_dir / "baseline_adjacency_heatmap1.png",
        output_dir / "baseline_network.png",
        output_dir / "network_evolution.gif",
    )
    save_adjacency_heatmap(baseline_graph, baseline_window, paths.adjacency_heatmap)
    save_baseline_graph(baseline_graph, positions, paths.baseline_graph)
    #save_graph_animation(nodes, windows, positions, paths.graph_animation, animation_fps)

    return paths


def save_adjacency_heatmap(graph: NetworkGraph, window_number: int, path: str | Path) -> Path:
    """Save a publication-quality log-scaled adjacency heatmap."""
    path = Path(path)
    figure, axis = plt.subplots(figsize=(8.2, 7.2), constrained_layout=True)
    image = axis.imshow(np.log1p(graph.adjacency), cmap="magma", interpolation="nearest", aspect="equal")
    axis.set_title(f"Baseline adjacency matrix — window {window_number}", weight="semibold")
    axis.set_xlabel("Node index")
    axis.set_ylabel("Node index")
    colorbar = figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    colorbar.set_label("log(1 + packet volume)")
    figure.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def save_baseline_graph(
    graph: NetworkGraph,
    positions: Mapping[str, np.ndarray],
    path: str | Path,
) -> Path:
    """Save a clean, label-free baseline network suitable for a paper."""
    path = Path(path)
    network = _networkx_graph(graph.nodes, graph.adjacency)
    figure, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    edge_weights = np.array([data["weight"] for _, _, data in network.edges(data=True)])
    widths = _scaled_widths(edge_weights, low=0.15, high=1.15)
    nx.draw_networkx_edges(network, positions, ax=axis, edge_color="#8B98A5", width=widths, alpha=0.50)
    for category, (_, color) in NODE_STYLES.items():
        category_nodes = [node for node in graph.nodes if node_type(node) == category]
        nx.draw_networkx_nodes(
            network,
            positions,
            nodelist=category_nodes,
            ax=axis,
            node_size=50,
            node_color=color,
            linewidths=0.25,
            edgecolors="white",
            alpha=0.95,
        )
    axis.set_axis_off()
    axis.margins(0.04)
    figure.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def save_graph_animation(
    nodes: Iterable[str],
    windows: Sequence[TimeWindow],
    positions: Mapping[str, np.ndarray],
    path: str | Path,
    fps: int = 8,
) -> Path:
    """Save a labeled, colorful animation containing every time-window graph."""
    nodes = tuple(nodes)
    path = Path(path)
    figure, axis = plt.subplots(figsize=(13, 9), constrained_layout=True)

    def draw_frame(frame_index: int) -> None:
        axis.clear()
        window = windows[frame_index]
        network = _window_graph(nodes, window)
        attack_nodes = {
            endpoint
            for source, destination, data in network.edges(data=True)
            if data["attack_weight"] > 0
            for endpoint in (source, destination)
        }

        for edge_type in ("endpoint", "infrastructure", "backbone", "attack"):
            edges = [edge for edge in network.edges if _edge_type(network, *edge) == edge_type]
            if not edges:
                continue
            weights = np.array([network.edges[edge]["weight"] for edge in edges])
            nx.draw_networkx_edges(
                network,
                positions,
                ax=axis,
                edgelist=edges,
                edge_color=EDGE_STYLES[edge_type][1],
                width=_scaled_widths(weights, 0.35, 2.8 if edge_type == "attack" else 1.5),
                alpha=0.9 if edge_type == "attack" else 0.42,
            )

        for category, (_, color) in NODE_STYLES.items():
            category_nodes = [node for node in nodes if node_type(node) == category]
            nx.draw_networkx_nodes(
                network,
                positions,
                nodelist=category_nodes,
                ax=axis,
                node_color=color,
                node_size=[115 if node in attack_nodes else 48 for node in category_nodes],
                edgecolors=["#E31A1C" if node in attack_nodes else "white" for node in category_nodes],
                linewidths=[2.2 if node in attack_nodes else 0.45 for node in category_nodes],
            )
        nx.draw_networkx_labels(network, positions, ax=axis, font_size=3.3, font_color="#17202A")

        attack_name = ", ".join(window.attacks) if window.attacks else "None"
        axis.set_title(
            f"Time-evolving network — window {window.index + 1} of {len(windows)}",
            fontsize=15,
            weight="bold",
            loc="left",
        )
        axis.text(
            0.01,
            0.99,
            f"Phase: {window.phase}\nAttack: {attack_name}\n"
            f"Communications: {len(window.communications):,}\n"
            f"Edges: {network.number_of_edges():,}   Attack nodes: {len(attack_nodes)}",
            transform=axis.transAxes,
            va="top",
            fontsize=9,
            bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.94},
        )
        axis.legend(handles=_legend_handles(), loc="upper right", fontsize=8, framealpha=0.95, title="Legend")
        axis.set_axis_off()
        axis.margins(0.08)

    animation = FuncAnimation(figure, draw_frame, frames=len(windows), interval=1000 / fps, repeat=True)
    animation.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(figure)
    return path


def _stable_layout(nodes: tuple[str, ...], adjacency: np.ndarray) -> dict[str, np.ndarray]:
    network = _networkx_graph(nodes, adjacency)
    # A fixed seed and one shared layout keep nodes from jumping between frames.
    return nx.spring_layout(network, seed=42, weight=None)


def _networkx_graph(nodes: Iterable[str], adjacency: np.ndarray) -> nx.Graph:
    nodes = tuple(nodes)
    network = nx.Graph()
    network.add_nodes_from(nodes)
    rows, columns = np.nonzero(np.triu(adjacency, k=1))
    for row, column in zip(rows, columns):
        network.add_edge(nodes[row], nodes[column], weight=float(adjacency[row, column]))
    return network


def _window_graph(nodes: tuple[str, ...], window: TimeWindow) -> nx.Graph:
    network = nx.Graph()
    network.add_nodes_from(nodes)
    for communication in window.communications:
        if communication.source == communication.destination:
            continue
        if network.has_edge(communication.source, communication.destination):
            edge = network[communication.source][communication.destination]
            edge["weight"] += communication.weight
        else:
            edge = {"weight": communication.weight, "attack_weight": 0.0}
            network.add_edge(communication.source, communication.destination, **edge)
            edge = network[communication.source][communication.destination]
        if communication.traffic_type != "Normal":
            edge["attack_weight"] += communication.weight
    return network


def _edge_type(network: nx.Graph, source: str, destination: str) -> str:
    if network[source][destination]["attack_weight"] > 0:
        return "attack"
    types = {node_type(source), node_type(destination)}
    if types == {"router"}:
        return "backbone"
    if "router" in types:
        return "infrastructure"
    return "endpoint"


def _scaled_widths(weights: np.ndarray, low: float, high: float) -> np.ndarray:
    if len(weights) == 0:
        return weights
    values = np.log1p(weights.astype(float))
    spread = np.ptp(values)
    return np.full(len(values), (low + high) / 2) if spread == 0 else low + (values - values.min()) * (high - low) / spread


def _legend_handles() -> list[Line2D | Patch]:
    handles: list[Line2D | Patch] = [
        Line2D([], [], marker="o", linestyle="", markerfacecolor=color, markeredgecolor="white", markersize=7, label=label)
        for label, color in NODE_STYLES.values()
    ]
    handles.extend(
        Line2D([], [], color=color, linewidth=2, label=label)
        for label, color in EDGE_STYLES.values()
    )
    handles.append(Patch(facecolor="white", edgecolor="#E31A1C", linewidth=2, label="Node involved in attack"))
    return handles
