# MTCD

**Multi-layer Tight Community Detection** identifies scattered nodes and estimates tight communities in undirected networks observed on a common node set. This repository accompanies *Tight Community Detection in Multilayer Networks with Scattered Nodes*.

The package implements the five steps of Algorithm 1. It includes one self-contained simulation from Section 5. No external data or network access is needed to run it after installation.

## Quick start

From the repository root, use Python 3.12 in a virtual environment. The commands below install the package with the dependency versions used to check the example.

```bash
python -m pip install -c requirements.txt .
python examples/simulation.py
```

For other compatible dependency versions, install with `python -m pip install .` on Python 3.11 or later.

## The simulation

[examples/simulation.py](examples/simulation.py) generates one network from the network-size experiment in Figure 3. It uses the first replication at $N=600$ and $L=30$. There are 540 tight nodes in four communities and 60 scattered nodes. The two layer types have opposite signs in two spectral directions. Within a layer, all edges incident to scattered nodes share the same connection probability.

| Parameter | Value |
| --- | --- |
| Network size, layers, tight communities | $N=600$, $L=30$, $K=4$ |
| Edge probabilities | $\rho=0.05$, $\gamma=0.30$, $\delta=0.20$ |
| Edge retention, runs, screening parameter | $\eta=0.70$, $R=500$, $\tau=0.10$ |
| Reference candidates, K-means starts per fit | 5, 1 |
| Network and subsampling seeds | 2570812142, 272181904 |

Only the layers and tuning parameters enter the fit. The example uses the true labels afterwards to compute the four metrics in Section 5.1.

```text
MTCD | N=600, L=30, K=4, R=500
Scattered nodes: 57 estimated, 60 true
  F1 = 0.974359
MisT = 0.000000
FP/n = 0.000000
FN/m = 0.050000
```

These are results for one network. The points in Figure 3 average 50 replications. In this run, MTCD identified 57 of 60 scattered nodes and retained all 540 tight nodes. Their labels matched the true communities up to a permutation. Numerical libraries and software versions can affect the fitted labels.

- **F1** treats scattered nodes as positives.
- **MisT** counts both falsely removed tight nodes and retained tight nodes assigned to the wrong community after optimal label matching, divided by the number of true tight nodes.
- **FP/n** is the fraction of true tight nodes removed.
- **FN/m** is the fraction of true scattered nodes retained.

## Using the package

Import `mtcd` with `from mtcd import mtcd`. The call used in the simulation is

```python
fit = mtcd(layers, K=4, R=500, eta=0.7, tau=0.10,
           reference_runs=5, n_init=1, seed=272181904)
```

Supply an iterable of symmetric, binary, zero-diagonal adjacency matrices with the same shape and node order. NumPy arrays and SciPy sparse matrices are supported. There must be at least two tight communities and fewer communities than nodes. Set `K` before fitting.

| Result | Meaning |
| --- | --- |
| `fit.labels` | Length-$N$ integer array in input order. Zero denotes a scattered node and 1 through $K$ denote the final tight communities. |
| `fit.scattered` | Boolean mask of the nodes screened out. |
| `fit.stability` | Largest empirical assignment frequency for each node. |
| `fit.frequencies` | $N \times K$ assignment frequencies after alignment, before screening. |
| `fit.cutoff` | Cutoff applied to the stability scores. |
| `fit.reference_run` | Zero-based index of the selected reference partition. |

The columns of `fit.frequencies` follow the reference partition. Step 5 fits the communities again, so final label numbers may differ from those column indices.

## Implementation notes

1. **Edge subsampling.** Draw each undirected edge once per layer and run. Mirror retained edges and rescale by $1/\eta$. Dense inputs follow the simulation's random-number order over upper-triangular pairs. Sparse inputs draw only for observed edges. Both use the same sampling distribution but can give different realizations at a fixed seed.
2. **Network fusion and clustering.** Sum squared adjacency matrices, remove the diagonal, and run K-means on the rows of the leading $K$ left singular vectors. The implementation uses numerical K-means with a fixed seed of 42.
3. **Label alignment.** By default, `reference_runs=None` selects the partition with the largest total pairwise agreement over all $R$ runs. The Section 5 shortcut, `reference_runs=5`, compares the first five runs. Both options align all $R$ partitions and use every run to calculate assignment frequencies.
4. **Screening.** A node is scattered if its score is strictly below $1-\tau$. At the default cutoff of 0.90, a node with 450 matching assignments out of 500 stays. Setting `tau=None` uses the midpoint of the first largest adjacent gap in the ordered scores (Appendix C.1). This is a heuristic. The screening theorem concerns a suitable fixed threshold.
5. **Tight-community recovery.** Restrict the original layers to the retained nodes before recomputing the sum of squares and fitting the final communities.

The code raises a descriptive error if screening leaves fewer than $K$ nodes or if a clustering step lacks sufficient spectral information. The implementation stores the $R$ label vectors for alignment. Sparse layers reduce input storage, although the sum of squared matrices can become dense.

## Tests

```bash
python -m unittest discover -s tests -v
```
