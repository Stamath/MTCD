"""Small deterministic tests for the five MTCD steps."""

import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy import sparse
from threadpoolctl import threadpool_limits

from mtcd import mtcd
from mtcd.core import _consensus, _prepare, _recover, _screen, _sos, _subsample


class TestMTCD(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(41)
        self.clique = np.ones((6, 6)) - np.eye(6)

    def test_sample_is_symmetric_and_rescaled(self):
        _, edges = _prepare([self.clique, self.clique])
        a, b = (x.toarray() for x in _subsample(edges, 6, 0.5, self.rng))
        for layer in (a, b):
            assert_array_equal(layer, layer.T)
            assert_array_equal(np.diag(layer), 0)
            assert_array_equal(np.unique(layer), [0, 2])
        self.assertFalse(np.array_equal(a, b))

    def test_sos_removes_diagonal_and_has_no_cross_layer_terms(self):
        path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
        a = sparse.csr_matrix(path)
        h = _sos([a, 2 * a]).toarray()
        assert_array_equal(h, [[0, 0, 5], [0, 0, 0], [5, 0, 0]])

    def test_medoid_and_alignment_use_all_votes(self):
        good = np.array([0, 0, 0, 1, 1, 1])
        other = np.array([0, 0, 1, 1, 1, 1])
        parts = np.array([other, good, 1 - good])
        votes, ref = _consensus(parts, 2, 3)
        self.assertEqual(ref, 1)
        assert_array_equal(votes.max(axis=1), [3, 3, 2, 3, 3, 3])
        votes, ref = _consensus(parts, 2, 1)
        self.assertEqual(ref, 0)
        assert_array_equal(votes.sum(axis=1), 3)

    def test_fixed_boundary_is_retained(self):
        scores, c, removed = _screen(np.array([[449, 51], [450, 50], [0, 500]]), 0.1)
        assert_allclose(scores, [0.898, 0.9, 1])
        self.assertEqual(c, 0.9)
        assert_array_equal(removed, [True, False, False])

    def test_largest_gap_first_tie_and_constant_scores(self):
        _, cutoff, removed = _screen(np.array([[9, 1], [5, 5], [7, 3]]), None)
        self.assertEqual(cutoff, 0.6)
        assert_array_equal(removed, [False, True, False])
        _, cutoff, removed = _screen(np.array([[10, 0], [0, 10]]), None)
        self.assertEqual(cutoff, 1.0)
        self.assertFalse(removed.any())

    def test_induce_before_squaring(self):
        # Removing the center of this star must remove every two-hop path.
        star = np.zeros((4, 4))
        star[0, 1:] = star[1:, 0] = 1
        with patch("mtcd.core._cluster", return_value=np.array([0, 1, 0])) as cluster:
            labels = _recover([sparse.csr_matrix(star)], np.array([1, 0, 0, 0], bool),
                              2, self.rng, 1)
        self.assertEqual(cluster.call_args.args[0].nnz, 0)
        assert_array_equal(labels, [0, 1, 2, 1])

    def test_dense_and_sparse_end_to_end(self):
        graph = np.kron(np.eye(2), self.clique)
        original = graph.copy()
        with threadpool_limits(limits=1):
            for layer in (graph, sparse.csr_matrix(graph)):
                fit = mtcd([layer] * 3, 2, R=6, eta=0.9, seed=15)
                self.assertFalse(fit.scattered.any())
                self.assertEqual(len(set(fit.labels)), 2)
                self.assertTrue(np.all(fit.labels[:6] == fit.labels[0]))
                self.assertTrue(np.all(fit.labels[6:] == fit.labels[6]))
                assert_allclose(fit.frequencies.sum(axis=1), 1)
                assert_allclose(fit.frequencies.max(axis=1), fit.stability)
                again = mtcd([layer] * 3, 2, R=6, eta=0.9, seed=15)
                assert_array_equal(fit.labels, again.labels)
                assert_array_equal(fit.frequencies, again.frequencies)
        assert_array_equal(graph, original)

    def test_reject_invalid_inputs(self):
        for layers in ([], [np.ones((2, 4))], [np.eye(5)], [np.triu(self.clique)],
                       [0.5 * self.clique], [self.clique, np.zeros((4, 4))]):
            with self.subTest(layers=len(layers)), self.assertRaises(ValueError):
                mtcd(layers, 2, R=5)
        for opts in (dict(eta=0), dict(tau=1), dict(R=1), dict(n_init=0),
                     dict(reference_runs=501), dict(seed=-1)):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                mtcd([self.clique], 2, **opts)
        with self.assertRaisesRegex(ValueError, "SOS matrix is zero"):
            mtcd([np.zeros((5, 5))], 2, R=2)
        with self.assertRaisesRegex(ValueError, "Fewer than K"):
            _recover([], np.array([True, True, False]), 2, self.rng, 1)


if __name__ == "__main__":
    unittest.main()
