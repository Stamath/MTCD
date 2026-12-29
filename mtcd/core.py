"""Five steps of Multi-layer Tight Community Detection (Algorithm 1)."""

from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from scipy.sparse.linalg import ArpackNoConvergence, svds
from sklearn.cluster import KMeans


@dataclass(frozen=True)
class MTCDResult:
    """Labels use 0 for scattered and 1,...,K for the final communities."""

    labels: np.ndarray
    stability: np.ndarray
    frequencies: np.ndarray
    cutoff: float
    reference_run: int  # zero-based index among the R subsamples

    @property
    def scattered(self):
        """Boolean mask in the original node order."""
        return self.labels == 0


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _prepare(layers):
    """Validate each layer and cache its undirected edges in row-major order."""
    graphs, edges = [], []
    for l, layer in enumerate(layers):
        dense = not sparse.issparse(layer)
        if dense:
            layer = np.asarray(layer)
        if layer.ndim != 2 or layer.shape[0] != layer.shape[1]:
            raise ValueError(f"Layer {l} must be a square adjacency matrix.")
        if graphs and layer.shape != graphs[0].shape:
            raise ValueError("All layers must have the same shape.")
        if layer.dtype.kind not in "biuf":
            raise ValueError(f"Layer {l} must be real and binary.")
        a = sparse.csr_matrix(layer, dtype=float, copy=True)
        a.sum_duplicates()
        a.eliminate_zeros()
        a.sort_indices()
        if np.any(a.data != 1):
            raise ValueError(f"Layer {l} must be binary (0 or 1).")
        if np.any(a.diagonal()) or (a != a.T).nnz:
            raise ValueError(f"Layer {l} must be symmetric with a zero diagonal.")
        graphs.append(a)
        i, j = sparse.triu(a, k=1, format="csr").nonzero()
        # Dense inputs follow the simulation's random stream over all pairs.
        # Sparse inputs draw only for observed edges, in the same row order.
        pos = None
        if dense:
            i = i.astype(np.int64)
            pos = i * (2 * a.shape[0] - i - 1) // 2 + (j - i - 1)
        edges.append((i, j, pos))
    if not graphs:
        raise ValueError("Provide at least one network layer.")
    return graphs, edges


def _subsample(edges, n, eta, rng):
    """Step 1. Draw once per undirected edge, mirror and rescale."""
    seeds = rng.integers(0, np.iinfo(np.uint32).max, size=len(edges))
    for (i, j, pos), seed in zip(edges, seeds, strict=True):
        layer_rng = np.random.default_rng(seed)
        if pos is None:
            keep = layer_rng.random(i.size) < eta
        else:
            keep = layer_rng.random(n * (n - 1) // 2)[pos] < eta
        u, v = i[keep], j[keep]
        x = np.concatenate((u, v))
        y = np.concatenate((v, u))
        yield sparse.csr_matrix((np.full(x.size, 1.0 / eta), (x, y)), shape=(n, n))


def _sos(layers):
    """Step 2. For symmetric layers, stacking gives X.T @ X = sum_l A_l^2."""
    stacked = sparse.vstack(list(layers), format="csr")
    h = (stacked.T @ stacked).tocsr()
    h.setdiag(0)
    h.eliminate_zeros()
    return h


def _cluster(h, k, rng, n_init):
    """Cluster the rows of the leading left singular vectors without normalization."""
    n = h.shape[0]
    if n == k:
        return np.arange(n)
    if not h.nnz:
        raise ValueError("The SOS matrix is zero. Check network density, eta and layers.")
    try:
        u, values, _ = svds(h, k=k, which="LM", v0=rng.normal(size=n))
    except ArpackNoConvergence as exc:
        raise RuntimeError("The spectral solver did not converge.") from exc
    if values.min() <= np.finfo(float).eps * n * values.max():
        raise ValueError("The SOS matrix has fewer than K informative directions.")
    labels = KMeans(n_clusters=k, n_init=n_init, random_state=42).fit_predict(u)
    if np.unique(labels).size != k:
        raise ValueError("K-means returned fewer than K distinct communities.")
    return labels


def _match(labels, target, k):
    """Map each label to its maximum-overlap counterpart in the target."""
    table = np.bincount(k * labels + target, minlength=k * k).reshape(k, k)
    rows, cols = linear_sum_assignment(-table)
    permutation = np.empty(k, dtype=int)
    permutation[rows] = cols
    return permutation, int(table[rows, cols].sum())


def _consensus(parts, k, candidates):
    """Step 3. Choose the best reference, then align and count all runs."""
    # Self-overlap is constant. Integer sums preserve exact ties.
    scores = np.zeros(candidates, dtype=np.int64)
    for i in range(candidates):
        for j in range(i):
            _, overlap = _match(parts[i], parts[j], k)
            scores[i] += overlap
            scores[j] += overlap
    ref = int(np.argmax(scores))
    nodes = np.arange(parts.shape[1])
    votes = np.zeros((nodes.size, k), dtype=np.int64)
    for labels in parts:
        perm, _ = _match(labels, parts[ref], k)
        votes[nodes, perm[labels]] += 1
    return votes, ref


def _screen(votes, tau):
    """Step 4. Screen strictly below the cutoff. Keep nodes at equality."""
    r = int(votes[0].sum())
    counts = votes.max(axis=1)
    if tau is None:
        ordered = np.sort(counts)
        j = int(np.argmax(np.diff(ordered)))  # first maximum, including tied gaps
        cutoff = (int(ordered[j]) + int(ordered[j + 1])) / (2 * r)
    else:
        # Interpret decimal thresholds exactly before rounding the cutoff once.
        cutoff = float(1 - Fraction(str(tau)))
    stability = counts / r
    return stability, cutoff, stability < cutoff


def _recover(graphs, scattered, k, rng, n_init):
    """Step 5. Restrict the original layers before squaring them again."""
    keep = np.flatnonzero(~scattered)
    if keep.size < k:
        raise ValueError("Fewer than K nodes remain after screening. Check K and tau.")
    h = _sos(a[keep][:, keep] for a in graphs)
    labels = np.zeros(scattered.size, dtype=int)
    labels[keep] = 1 + _cluster(h, k, rng, n_init)
    return labels


def mtcd(layers, K, *, R=500, eta=0.7, tau=0.10, seed=0, reference_runs=None, n_init=1):
    """Detect scattered nodes and recover K tight communities.

    Parameters
    ----------
    layers : iterable of dense arrays or SciPy sparse matrices
        Undirected binary N-by-N layers without loops, in the same node order.
    K : int
        Number of tight communities, 2 <= K < N.
    R : int
        Number of independent edge subsamples, at least two.
    eta : float
        Probability of retaining an observed edge, strictly between zero and one.
    tau : float or None
        Use cutoff 1 - tau, or the largest adjacent gap if None.
    seed : int
        Nonnegative seed for subsampling and spectral initialization.
    reference_runs : int or None
        Use all R runs for reference selection by default. For the simulation
        shortcut, use the first five. All R runs always contribute votes.
    n_init : int
        Number of K-means starts per fit. K-means uses a fixed seed of 42.

    Returns
    -------
    MTCDResult
        Frequencies use aligned subsample labels. The final fit can permute them.
    """
    K = _integer("K", K, 2)
    R = _integer("R", R, 2)
    n_init = _integer("n_init", n_init, 1)
    seed = _integer("seed", seed, 0)
    candidates = R if reference_runs is None else _integer("reference_runs", reference_runs, 1)
    if candidates > R:
        raise ValueError("reference_runs cannot exceed R.")
    if not isinstance(eta, Real) or not 0 < eta < 1:
        raise ValueError("eta must be strictly between 0 and 1.")
    if tau is not None and (not isinstance(tau, Real) or not 0 < tau < 1):
        raise ValueError("tau must be None or strictly between 0 and 1.")
    graphs, edges = _prepare(layers)
    n = graphs[0].shape[0]
    if K >= n:
        raise ValueError("K must be smaller than the number of nodes.")

    seeds = np.random.default_rng(seed).integers(0, np.iinfo(np.uint32).max, size=R)
    parts = np.empty((R, n), dtype=np.int32)
    for r, draw in enumerate(seeds):
        rng = np.random.default_rng(draw)
        h = _sos(_subsample(edges, n, eta, rng))
        parts[r] = _cluster(h, K, rng, n_init)

    votes, ref = _consensus(parts, K, candidates)
    stability, cutoff, scattered = _screen(votes, tau)
    final_seed = np.random.SeedSequence([seed, 100]).generate_state(1)[0]
    labels = _recover(graphs, scattered, K, np.random.default_rng(final_seed), n_init)
    return MTCDResult(labels, stability, votes / R, cutoff, ref)
