import random
import unittest
from fractions import Fraction
from itertools import product

from hillrecover.core import (
    all_matrices, beat_probability_float, competitor_beat_probability,
    consistent_keys, det_mod,
    exact_census, exhaustive_best, formulation_sizes, gl_size, inv_mod,
    key_from_blocks, mat_mul, mat_vec, min_block_weight, rank_count,
    rank_mod, relaxation_exclusion, score, subset_decode,
    union_bound_identifiable,
)


def rand_key(rng, n, p):
    while True:
        K = tuple(tuple(rng.randrange(p) for _ in range(n)) for _ in range(n))
        if det_mod(K, p):
            return K


def rand_instance(rng, n, p, m, t):
    K = rand_key(rng, n, p)
    X = [tuple(rng.randrange(p) for _ in range(n)) for _ in range(m)]
    bad = set(rng.sample(range(m), t))
    Y = []
    for j, x in enumerate(X):
        y = mat_vec(K, x, p)
        if j in bad:
            while True:
                e = tuple(rng.randrange(p) for _ in range(n))
                if any(e):
                    break
            y = tuple((y[i] + e[i]) % p for i in range(n))
        Y.append(y)
    return K, X, Y


class TestField(unittest.TestCase):
    def test_inverse(self):
        rng = random.Random(0)
        for p, n in [(5, 2), (7, 3), (29, 4)]:
            K = rand_key(rng, n, p)
            I = tuple(tuple(1 if i == j else 0 for j in range(n))
                      for i in range(n))
            self.assertEqual(mat_mul(K, inv_mod(K, p), p), I)
            self.assertEqual(mat_mul(inv_mod(K, p), K, p), I)

    def test_singular_inverse_none(self):
        self.assertIsNone(inv_mod(((1, 2), (2, 4)), 5))
        self.assertEqual(det_mod(((1, 2), (2, 4)), 5), 0)

    def test_gl_and_rank_counts(self):
        for n, p in [(2, 3), (2, 5), (3, 3)]:
            mats = list(all_matrices(n, p))
            self.assertEqual(sum(1 for K in mats if det_mod(K, p)),
                             gl_size(n, p))
            self.assertEqual(sum(rank_count(n, p, r) for r in range(n + 1)),
                             p ** (n * n))

    def test_rank(self):
        self.assertEqual(rank_mod([(1, 0), (0, 1), (1, 1)], 5), 2)
        self.assertEqual(rank_mod([(1, 1), (2, 2)], 5), 1)
        self.assertEqual(rank_mod([(0, 0)], 5), 0)


class TestRecovery(unittest.TestCase):
    def test_noiseless_full_rank_unique(self):
        rng = random.Random(1)
        K, X, Y = rand_instance(rng, 2, 5, 6, 0)
        self.assertEqual(rank_mod(X, 5), 2)
        best, winners = exhaustive_best(X, Y, 5)
        self.assertEqual((best, winners), (0, [K]))
        # relaxation cũng duy nhất khi X đủ hạng hàng
        best_r, winners_r = exhaustive_best(X, Y, 5, invertible_only=False)
        self.assertEqual((best_r, winners_r), (0, [K]))

    def test_key_from_blocks(self):
        rng = random.Random(2)
        K = rand_key(rng, 3, 7)
        X = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
        Y = [mat_vec(K, x, 7) for x in X]
        self.assertEqual(key_from_blocks(X, Y, 7), K)
        self.assertIsNone(key_from_blocks([(1, 1, 0), (2, 2, 0), (0, 0, 1)],
                                          Y, 7))

    def test_subset_decode_matches_exhaustive(self):
        rng = random.Random(3)
        for trial in range(30):
            K, X, Y = rand_instance(rng, 2, 5, 8, trial % 5)
            best, winners = exhaustive_best(X, Y, 5)
            res = subset_decode(X, Y, 5)
            # tập con sạch khả nghịch tồn tại khi còn >=2 block sạch độc lập;
            # điểm subset không bao giờ tệ hơn điểm khóa thật
            self.assertLessEqual(res["score"], score(K, X, Y, 5))
            if best == score(K, X, Y, 5) and len(winners) == 1 \
                    and winners[0] == K:
                self.assertEqual(res["key"], K)

    def test_hash_consensus_matches_naive(self):
        rng = random.Random(4)
        K, X, Y = rand_instance(rng, 2, 29, 60, 30)
        naive = subset_decode(X, Y, 29)
        hashed = subset_decode(X, Y, 29, hash_consensus=True)
        self.assertEqual(hashed["key"], K)
        self.assertEqual(naive["key"], K)
        self.assertLess(hashed["scored"], naive["scored"])
        self.assertGreater(hashed["dup_top"], hashed["dup_second"])

    def test_relaxation_exclusion_consistent(self):
        rng = random.Random(5)
        for _ in range(20):
            K, X, Y = rand_instance(rng, 2, 5, 7, 3)
            rb, nw, sing, ib, exc = relaxation_exclusion(X, Y, 5)
            best_i, _ = exhaustive_best(X, Y, 5)
            best_r, winners_r = exhaustive_best(X, Y, 5,
                                                invertible_only=False)
            self.assertEqual((rb, nw, ib), (best_r, len(winners_r), best_i))
            self.assertLessEqual(rb, ib)
            self.assertLessEqual(sing, nw)


class TestTheory(unittest.TestCase):
    def test_unique_decoding_radius(self):
        # t < d_min/2 => khóa thật là minimizer duy nhất, mọi mẫu lỗi
        rng = random.Random(6)
        K, X, _ = rand_instance(rng, 2, 3, 6, 0)
        d = min_block_weight(X, 3)
        cen = exact_census(X, K, 3)
        for t, (u, h, b, tot) in cen.items():
            if 2 * t < d:
                self.assertEqual(u, tot, f"t={t} d={d}")

    def test_census_totals(self):
        rng = random.Random(7)
        K, X, _ = rand_instance(rng, 2, 3, 4, 0)
        cen = exact_census(X, K, 3)
        self.assertEqual(sum(v[3] for v in cen.values()), 9 ** 4)
        self.assertEqual(cen[0], (1, 0, 0, 1))

    def test_competitor_probability_vs_enumeration(self):
        # Đối chiếu công thức Fraction với liệt kê mọi mẫu lỗi cho một D cố định
        rng = random.Random(8)
        p, n, m, t = 3, 2, 5, 2
        K, X, _ = rand_instance(rng, n, p, m, 0)
        D = ((1, 2), (0, 1))
        Kp = tuple(tuple((K[i][j] + D[i][j]) % p for j in range(n))
                   for i in range(n))
        b = sum(1 for x in X if any(mat_vec(D, x, p)))
        vecs = [e for e in product(range(p), repeat=n) if any(e)]
        from itertools import combinations
        beat = tot = 0
        for bad in combinations(range(m), t):
            for es in product(vecs, repeat=t):
                Y = [mat_vec(K, x, p) for x in X]
                for j, e in zip(bad, es):
                    Y[j] = tuple((Y[j][i] + e[i]) % p for i in range(n))
                tot += 1
                if score(Kp, X, Y, p) <= t:
                    beat += 1
        self.assertEqual(Fraction(beat, tot),
                         competitor_beat_probability(b, m, t, n, p))

    def test_competitor_probability_radius(self):
        # b > 2t => xác suất hoà/thắng đúng 0
        self.assertEqual(competitor_beat_probability(7, 10, 3, 2, 29), 0)
        self.assertGreater(competitor_beat_probability(6, 10, 3, 2, 29), 0)

    def test_beat_probability_float_matches_fraction(self):
        for b, m, t in [(8, 10, 5), (20, 30, 25), (50, 60, 55), (5, 10, 9)]:
            self.assertAlmostEqual(
                float(competitor_beat_probability(b, m, t, 2, 29)),
                beat_probability_float(b, m, t, 2, 29), places=12)

    def test_consistent_keys_formula(self):
        rng = random.Random(9)
        K = rand_key(rng, 3, 3)
        for X in [[(1, 0, 0), (0, 1, 0), (0, 0, 1)],      # hạng 3
                  [(1, 0, 0), (0, 1, 0), (1, 1, 0)],      # hạng 2
                  [(1, 2, 0), (0, 1, 0)],                 # hạng 2, m<n
                  [(1, 1, 1), (2, 2, 2)]]:                # hạng 1
            cnt, formula, r = consistent_keys(X, K, 3)
            self.assertEqual(cnt, formula)
        cnt, formula, r = consistent_keys([(1, 0, 0), (0, 1, 0), (0, 0, 1)],
                                          K, 3)
        self.assertEqual(cnt, 1)

    def test_union_bound_decreases_with_m(self):
        ub10 = union_bound_identifiable(10, 9, 2, 29)
        ub100 = union_bound_identifiable(100, 90, 2, 29)
        ub1000 = union_bound_identifiable(1000, 900, 2, 29)
        self.assertGreater(ub10, ub100)
        self.assertGreater(ub100, ub1000)
        self.assertLess(ub1000, 0.01)

    def test_formulation_sizes(self):
        s2 = formulation_sizes(2, 100)
        s8 = formulation_sizes(8, 100)
        self.assertEqual(s2["perm_terms"], 2)
        self.assertEqual(s8["perm_terms"], 40320)
        self.assertEqual(s8["cert_vars"], 128)
        self.assertLess(s8["cert_products"], s8["perm_factors"])


if __name__ == "__main__":
    unittest.main()
