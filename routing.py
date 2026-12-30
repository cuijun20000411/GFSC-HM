"""Deterministic GFSC routing at inference. Pure NumPy; no targets or protocol as inputs."""
from pathlib import Path
import json
import numpy as np

DESIGN = json.loads(Path(__file__).with_name('design.json').read_text(encoding='utf8'))
HEIGHT, WIDTH = DESIGN['layout']
GRID = np.indices((HEIGHT, WIDTH)).reshape(2, -1).T
K = DESIGN['neighbor_order']
HALF = float(DESIGN['half_distance_cells'])


def coverage(visible_rc, query_rc):
    """Euclidean grid distance to the k-th visible station, and spatial weight."""
    vis = np.asarray(visible_rc, dtype=np.float64)
    q = np.asarray(query_rc, dtype=np.float64)
    if (vis.ndim != 2 or vis.shape[1] != 2 or len(vis) < K or
            len(np.unique(vis, axis=0)) != len(vis) or q.ndim != 2 or q.shape[1] != 2):
        raise ValueError('Expected unique visible locations and Nx2 query coordinates')
    if not np.isfinite(vis).all() or not np.isfinite(q).all():
        raise ValueError('Non-finite coordinates')
    d2 = np.square(q[:, None] - vis[None]).sum(axis=2)
    d2k = np.partition(d2, K - 1, axis=1)[:, K - 1]
    return np.sqrt(d2k), HALF**2 / (HALF**2 + d2k)


def grid_weights(visible_rc):
    """No held-out locations needed. Uniform control uses all unobserved valid cells."""
    visible_rc = np.asarray(visible_rc)
    if (visible_rc.dtype.kind not in 'ui' or visible_rc.ndim != 2 or
            visible_rc.shape[1] != 2 or (visible_rc < 0).any() or
            (visible_rc >= [HEIGHT, WIDTH]).any() or len(visible_rc) >= len(GRID)):
        raise ValueError('Invalid visible cell coordinates')
    d, w = coverage(visible_rc, GRID)
    q = np.ones((HEIGHT, WIDTH), bool)
    q[tuple(visible_rc.T)] = False
    d, w = (x.reshape(q.shape) for x in (d, w))
    return d, w, float(w[q].mean()), q


def route(pos, station, fold, *, smoke=False):
    """Use fold IDs only to remove the full hidden set; the gate never sees the fold ID."""
    pos = np.asarray(pos)
    station, fold = np.asarray(station), np.asarray(fold)
    if (pos.shape != (55, 2) or len(np.unique(pos, axis=0)) != 55 or
            not set(station) <= set(range(55)) or station.shape != fold.shape):
        raise ValueError('Station allocation mismatch')
    by_station = np.empty((len(pos), 3), dtype=float)
    assigned = np.zeros(len(pos), bool)
    for j in np.unique(fold):
        hidden = np.unique(station[fold == j])
        if np.any(assigned[hidden]):
            raise ValueError('Each station must belong to one outer fold only')
        visible = np.ones(len(pos), dtype=bool)
        visible[hidden] = False
        d, w, avg, query = grid_weights(pos[visible])
        rc = tuple(pos[hidden].T)
        if not query[rc].all():
            raise ValueError('A held-out location was used as visible')
        by_station[hidden] = np.column_stack((d[rc], w[rc], np.full(len(hidden), avg)))
        assigned[hidden] = True
    if not assigned.all() and not smoke:
        raise ValueError('Incomplete outer station partition')
    return tuple(by_station[station].T)


def mix(spatial, regional, weight):
    """Accept arrays of any broadcast-compatible shape in the same physical units."""
    a, b, w = (np.asarray(x, dtype=np.float64) for x in (spatial, regional, weight))
    if (not all(np.isfinite(x).all() for x in (a,b,w)) or
            np.any((w < 0) | (w > 1)) or a.shape != b.shape):
        raise ValueError("Invalid branch data or weight")
    return w*a + (1.0-w)*b


def predict(pol, w, avg, *, Background, Field, Regional, Regional_bg, Field_bg):
    """Use the whole co-trained Field/Regional paths for O3/PM. No decoder for NO2."""
    heads = dict(Background=Background, Field=Field, Regional=Regional, Regional_bg=Regional_bg)
    a = heads[DESIGN['spatial'][pol]]
    b = heads[DESIGN['regional'][pol]]
    fixed = heads[DESIGN['fixed'][pol]]
    bg = Background if pol == 'no2' else Field_bg
    # Separate diagnostic: update background only, keeping the original
    # contribution of the fixed local branch (zero for NO2).
    w0 = 0.0 if pol == 'pm25' else 1.0
    bg_delta = (w - w0) * (bg - Regional_bg)
    return dict(Fixed=fixed, Coverage=mix(a,b,w), Equal=mix(a,b,0.5),
                Constant=mix(a,b,avg), BackgroundOnlyDelta=fixed+bg_delta)
