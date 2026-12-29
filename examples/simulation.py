"""One network from the Section 5 simulation, Figure 3, N=600, L=30."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from mtcd import mtcd


def simulate():
    """Generate the first replication of the network-size experiment."""
    n, m, L, K = 540, 60, 30, 4
    rho, gamma, delta = 0.05, 0.30, 0.20
    rng = np.random.default_rng(2570812142)
    w = np.array([[1, 1, 1, 1], [1, 1, -1, -1],
                  [1, -1, 1, -1], [1, -1, -1, 1]]) / 2
    blocks = [w @ np.diag([1.2, 0.8, sign * 0.6, sign * 0.4]) @ w.T
              for sign in (1, -1)]
    z = rng.choice(K, size=n, p=np.ones(K) / K)
    rates = rho * rng.uniform(gamma - delta, gamma + delta, size=L)
    layers = []
    for ell, q in enumerate(rates):
        block = blocks[int(ell >= L // 2)]
        p = rho * block[z][:, z]
        tt = np.triu(rng.random((n, n)) < p, k=1)
        ts = rng.random((n, m)) < q
        ss = np.triu(rng.random((m, m)) < q, k=1)
        layers.append(np.block([[tt | tt.T, ts], [ts.T, ss | ss.T]]))
    truth = np.r_[z + 1, np.zeros(m, dtype=int)]
    return layers, truth


def evaluate(truth, labels):
    """Section 5.1. Count false removals as tight-node misclassifications."""
    scattered = truth == 0
    flagged = labels == 0
    tp = int(np.sum(scattered & flagged))
    fp = int(np.sum(~scattered & flagged))
    fn = int(np.sum(scattered & ~flagged))
    retained = ~scattered & ~flagged
    k = int(truth.max())
    table = np.zeros((k, k), dtype=int)
    np.add.at(table, (truth[retained] - 1, labels[retained] - 1), 1)
    rows, cols = linear_sum_assignment(-table)
    wrong = int(retained.sum() - table[rows, cols].sum())
    n, m = int((~scattered).sum()), int(scattered.sum())
    return {
        "F1": 2 * tp / (2 * tp + fp + fn),
        "MisT": (fp + wrong) / n,
        "FP/n": fp / n,
        "FN/m": fn / m,
    }


def main():
    layers, truth = simulate()
    print("MTCD | N=600, L=30, K=4, R=500", flush=True)
    # Only the layers and tuning parameters are passed to MTCD.
    with threadpool_limits(limits=1):
        fit = mtcd(layers, K=4, eta=0.7, R=500, tau=0.10,
                   reference_runs=5, n_init=1, seed=272181904)
    print(f"Scattered nodes: {fit.scattered.sum()} estimated, {(truth == 0).sum()} true")
    for metric, value in evaluate(truth, fit.labels).items():
        print(f"{metric:>4} = {value:.6f}")


if __name__ == "__main__":
    main()
