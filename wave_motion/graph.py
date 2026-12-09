"""Spatial guides and a signed degree-preserving topology control."""

import numpy as np


def rewire(graph, seed):
    """Swap targets of same-sign directed edges, rejecting loops and duplicate pairs."""
    rng = np.random.default_rng(seed)
    source, target, sign = (graph[key].copy() for key in ("source", "target", "sign"))
    edges = set(zip(source.tolist(), target.tolist()))
    swaps = 0
    for value in np.unique(sign):
        group = np.flatnonzero(sign == value)
        if len(group) < 2:
            continue
        for first, second in rng.choice(group, size=(5 * len(group), 2)):
            a, b = int(source[first]), int(source[second])
            x, y = int(target[first]), int(target[second])
            if a == b or x == y or a == y or b == x or (a, y) in edges or (b, x) in edges:
                continue
            edges.remove((a, x))
            edges.remove((b, y))
            edges.add((a, y))
            edges.add((b, x))
            target[first], target[second] = y, x
            swaps += 1
    return dict(graph, target=target, swaps=swaps)


def spatial_channels(graph, seed=91, *, delay=True):
    """Subdivide anatomical edges into one to three positioned interior cells."""
    n = len(graph["nodes"])
    source, target, signs = (graph[k] for k in ("source", "target", "sign"))
    rng = np.random.default_rng(seed)
    # These coordinates define the simulated medium; the snapshot has no axon trajectories.
    if "coordinates" in graph:
        hubs = np.asarray(graph["coordinates"], dtype=np.float32)
    else:
        hubs = rng.uniform(-1, 1, size=(n, 3)).astype(np.float32)
    if not delay:
        return dict(graph, coordinates=hubs, junctions=n, edge_cells=np.zeros(len(source), dtype=int))
    difference = hubs[target] - hubs[source]
    distance = np.linalg.norm(difference, axis=1)
    cuts = np.quantile(distance, [1 / 3, 2 / 3])
    length = 1 + np.searchsorted(cuts, distance, side="right")
    start = n + np.r_[0, np.cumsum(length[:-1])]
    cells = n + int(length.sum())
    group = np.repeat(np.arange(len(source)), length)
    internal = np.arange(n, cells)
    position = internal - start[group]
    fraction = (position + 1) / (length[group] + 1)
    xyz = np.vstack((hubs, hubs[source[group]] + fraction[:, None] * difference[group]))
    following = np.where(position + 1 < length[group], internal + 1, target[group])
    terminal = position + 1 == length[group]
    spatial = dict(graph, nodes=np.arange(cells),
                   source=np.r_[source, internal], target=np.r_[start, following],
                   sign=np.r_[np.ones(len(source), dtype=signs.dtype),
                              np.where(terminal, signs[group], 1)],
                   coordinates=xyz.astype(np.float32), junctions=n, edge_cells=length)
    if "contact_count" in graph:
        contacts = graph["contact_count"]
        spatial["contact_count"] = np.r_[np.ones(len(source)),
                                          np.where(terminal, contacts[group], 1)]
    return spatial
