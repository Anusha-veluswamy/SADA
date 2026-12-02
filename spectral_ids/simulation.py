"""Reproducible 200-device, 500-window network traffic simulation."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .graph import Communication, TimeWindow


@dataclass(frozen=True)
class DeviceGroup:
    prefix: str
    label: str
    size: int


DEVICE_GROUPS = (
    DeviceGroup("client", "Client Workstations", 80),
    DeviceGroup("internal", "Internal Servers", 40),
    DeviceGroup("web", "Web/Edge Servers", 30),
    DeviceGroup("router", "Routers/Switches", 20),
    DeviceGroup("iot", "IoT/Peripheral Devices", 30),
)

PHASES = (
    (1, 150, "Baseline", 0),
    (151, 250, "Pre-Attack", 0),
    (251, 350, "Attack", 1),
    (351, 500, "Recovery", 0),
)
ATTACK_NAMES = ("DDoS", "Botnet C2", "MITM", "Port Scan")
ATTACK_SCHEDULE = (
    (251, 275, "DDoS"),
    (276, 300, "Botnet C2"),
    (301, 325, "MITM"),
    (326, 350, "Port Scan"),
)

# Packet-volume ranges for normal communications. The pair key is sorted so
# traffic remains undirected while still reflecting device roles.
NORMAL_WEIGHT_RANGES = {
    ("client", "internal"): (80, 250),
    ("client", "router"): (20, 60),
    ("client", "web"): (100, 400),
    ("client", "client"): (50, 100),
    ("client", "iot"): (10, 30),
    ("internal", "iot"): (40, 120),
    ("internal", "router"): (300, 600),
    ("internal", "web"): (300, 700),
    ("iot", "router"): (20, 60),
    ("router", "router"): (300, 600),
    ("router", "web"): (300, 500),
}


def make_nodes() -> tuple[str, ...]:
    """Create the five groups and exactly 200 named devices."""
    return tuple(
        f"{group.prefix}-{number:03d}"
        for group in DEVICE_GROUPS
        for number in range(1, group.size + 1)
    )


def phase_for_window(window_number: int) -> tuple[str, int]:
    """Return the phase name and ground-truth label for a one-based window."""
    for first, last, phase, label in PHASES:
        if first <= window_number <= last:
            return phase, label
    raise ValueError("window number must be between 1 and 500")


def attack_for_window(window_number: int) -> str | None:
    """Return the single scheduled attack for a one-based attack window."""
    for first, last, attack in ATTACK_SCHEDULE:
        if first <= window_number <= last:
            return attack
    return None


def simulate_windows(
    window_count: int = 500,
    window_seconds: float = 60.0,
    seed: int = 7,
) -> tuple[TimeWindow, ...]:
    """Simulate the four requested experimental phases and attack injections."""
    if window_count != 500:
        raise ValueError("the phased experiment requires exactly 500 windows")
    rng = random.Random(seed)
    groups = {
        group.prefix: [f"{group.prefix}-{number:03d}" for number in range(1, group.size + 1)]
        for group in DEVICE_GROUPS
    }
    attack_injectors = {
        "DDoS": _inject_ddos,
        "Botnet C2": _inject_botnet_c2,
        "MITM": _inject_mitm,
        "Port Scan": _inject_port_scan,
    }
    windows = []
    for index in range(window_count):
        window_number = index + 1
        phase, label = phase_for_window(window_number)
        start = index * window_seconds
        communications = _normal_traffic(rng, start, window_seconds, groups)
        attack = attack_for_window(window_number)
        attacks: tuple[str, ...] = ()
        if attack is not None:
            attack_injectors[attack](rng, start, window_seconds, groups, communications)
            attacks = (attack,)
        windows.append(
            TimeWindow(
                index=index,
                start=start,
                end=start + window_seconds,
                communications=tuple(communications),
                phase=phase,
                label=label,
                attacks=attacks,
            )
        )
    return tuple(windows)


def _normal_traffic(rng, start, duration, groups) -> list[Communication]:
    communications: list[Communication] = []
    for router_index in range(len(groups["router"]) - 1):
        communications.append(
            _normal_communication(
                rng,
                start,
                duration,
                groups["router"][router_index],
                groups["router"][router_index + 1],
            )
        )
    for node in groups["client"] + groups["internal"] + groups["web"] + groups["iot"]:
        communications.append(_normal_communication(rng, start, duration, node, rng.choice(groups["router"])))
    patterns = (
        (groups["client"], groups["internal"], 180),
        (groups["client"], groups["client"], 80),
        (groups["client"], groups["web"], 100),
        (groups["iot"], groups["client"], 50),
        (groups["iot"], groups["internal"], 90),
        (groups["web"], groups["internal"], 50),
        (groups["router"], groups["internal"] + groups["web"], 45),
        (groups["iot"], groups["router"], 90),
    )
    for sources, destinations, count in patterns:
        for _ in range(count + rng.randint(-5, 5)):
            communications.append(
                _normal_communication(rng, start, duration, rng.choice(sources), rng.choice(destinations))
            )
    return communications


def normal_weight_range(source: str, destination: str) -> tuple[int, int]:
    """Return the normal packet-volume range for a pair of device types."""
    pair = tuple(sorted((source.split("-", 1)[0], destination.split("-", 1)[0])))
    try:
        return NORMAL_WEIGHT_RANGES[pair]
    except KeyError as error:
        raise ValueError(f"no normal traffic profile for device pair {pair}") from error


def _normal_communication(rng, start, duration, source, destination) -> Communication:
    low, high = normal_weight_range(source, destination)
    return _communication(rng, start, duration, [source], [destination], rng.randint(low, high))


def _inject_ddos(rng, start, duration, groups, communications):
    """Thirty clients each flood one edge server with at least 500 packets."""
    target = groups["web"][0]
    for source in groups["client"][:30]:
        communications.append(_communication(rng, start, duration, [source], [target], rng.randint(500, 750), "DDoS"))


def _inject_botnet_c2(rng, start, duration, groups, communications):
    """Ten IoT bots communicate heavily with one internal C2 server and each other."""
    bots, c2 = groups["iot"][:10], groups["internal"][0]
    for bot in bots:
        communications.append(_communication(rng, start, duration, [bot], [c2], rng.randint(150, 200), "Botnet C2"))
    for source_index, source in enumerate(bots):
        for destination in bots[source_index + 1 :]:
            communications.append(_communication(rng, start, duration, [source], [destination], rng.randint(50, 70), "Botnet C2"))


def _inject_mitm(rng, start, duration, groups, communications):
    """Replace direct client-to-internal-server traffic with paths through a rogue router."""
    rogue = groups["router"][-1]
    clients, internal = set(groups["client"]), set(groups["internal"])
    intercepted = [item for item in communications if _is_client_internal_edge(item, clients, internal)]
    communications[:] = [item for item in communications if not _is_client_internal_edge(item, clients, internal)]
    for item in intercepted:
        first_hop_source, final_destination = item.source, item.destination
        communications.append(
            Communication(item.timestamp, first_hop_source, rogue, item.weight/2, "MITM")
        )
        communications.append(
            Communication(item.timestamp, rogue, final_destination, item.weight/2, "MITM")
        )


def _is_client_internal_edge(communication, clients, internal) -> bool:
    return (
        communication.source in clients
        and communication.destination in internal
    ) or (
        communication.source in internal
        and communication.destination in clients
    )


def _inject_port_scan(rng, start, duration, groups, communications):
    """One attacker sends five-packet probes to 60 distinct random devices."""
    attacker = groups["client"][-1]
    targets = [node for node in make_nodes() if node != attacker]
    for target in rng.sample(targets, 60):
        communications.append(_communication(rng, start, duration, [attacker], [target], 23, "Port Scan"))


def _communication(rng, start, duration, sources, destinations, weight=1.0, traffic_type="Normal") -> Communication:
    return Communication(
        start + rng.random() * duration,
        rng.choice(sources),
        rng.choice(destinations),
        weight,
        traffic_type,
    )
