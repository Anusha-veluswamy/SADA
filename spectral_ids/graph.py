"""Graph and time-window data structures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class Communication:
    """One observed communication between two devices."""

    timestamp: float
    source: str
    destination: str
    weight: float = 1.0
    traffic_type: str = "Normal"


@dataclass(frozen=True)
class TimeWindow:
    """A half-open time interval and the communications observed in it."""

    index: int
    start: float
    end: float
    communications: tuple[Communication, ...]
    phase: str = "Unlabeled"
    label: int = 0
    attacks: tuple[str, ...] = ()


class NetworkGraph:
    """Undirected weighted graph represented by an adjacency matrix."""

    def __init__(self, nodes: Iterable[str], communications: Iterable[Communication]):
        self.nodes = tuple(nodes)
        self.node_index = {node: index for index, node in enumerate(self.nodes)}
        if len(self.node_index) != len(self.nodes):
            raise ValueError("node names must be unique")

        self.adjacency = np.zeros((len(self.nodes), len(self.nodes)), dtype=float)
        for communication in communications:
            if communication.source == communication.destination:
                continue
            try:
                source = self.node_index[communication.source]
                destination = self.node_index[communication.destination]
            except KeyError as error:
                raise ValueError(f"unknown node in communication: {error.args[0]}") from error
            if communication.weight < 0:
                raise ValueError("communication weights cannot be negative")
            self.adjacency[source, destination] += communication.weight
            self.adjacency[destination, source] += communication.weight

    @property
    def degrees(self) -> np.ndarray:
        """Return weighted node degrees."""
        return self.adjacency.sum(axis=1)

    @property
    def edge_count(self) -> int:
        """Return the number of distinct undirected edges."""
        return int(np.count_nonzero(np.triu(self.adjacency, k=1)))

    def degree_matrix(self) -> np.ndarray:
        """Return diagonal degree matrix D, where D[i, i] is total node traffic."""
        return np.diag(self.degrees)

    def laplacian(self) -> np.ndarray:
        """Return combinatorial Laplacian L = D - A; every row sums to zero."""
        return self.degree_matrix() - self.adjacency


def build_time_windows(
    communications: Iterable[Communication], window_seconds: float
) -> list[TimeWindow]:
    """Group communications into consecutive fixed-size windows."""
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")

    ordered = sorted(communications, key=lambda communication: communication.timestamp)
    if not ordered:
        return []

    first_start = (ordered[0].timestamp // window_seconds) * window_seconds
    last_index = int((ordered[-1].timestamp - first_start) // window_seconds)
    buckets: list[list[Communication]] = [[] for _ in range(last_index + 1)]
    for communication in ordered:
        index = int((communication.timestamp - first_start) // window_seconds)
        buckets[index].append(communication)

    return [
        TimeWindow(
            index=index,
            start=first_start + index * window_seconds,
            end=first_start + (index + 1) * window_seconds,
            communications=tuple(bucket),
        )
        for index, bucket in enumerate(buckets)
    ]
