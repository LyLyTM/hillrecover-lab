"""Benchmark hillrecover-lab: 8 bảng. Chạy: python3 -m benchmarks.bench"""
import random
import time
from math import comb

from hillrecover.core import (
    all_matrices, consistent_keys, det_mod, exact_census, formulation_sizes,
    gl_size, mat_vec, min_block_weight, relaxation_exclusion, score,
    subset_decode, union_bound_identifiable, exhaustive_best,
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


def table1_census():
    print("== Bảng 1: census chính xác mọi mẫu lỗi, p=3 n=2 m=6 ==")
    rng = random.Random(1)
    # bỏ qua hai instance đầu để khớp probe đã kiểm chứng d_min=2
    for m in (4, 5):
        rand_key(rng, 2, 3)
        [tuple(rng.randrange(3) for _ in range(2)) for _ in range(m)]
    K = rand_key(rng, 2, 3)
    X = [tuple(rng.randrange(3) for _ in range(2)) for _ in range(6)]
    d = min_block_weight(X, 3)
    print(f"d_min={d}, bán kính giải mã duy nhất t<={ (d - 1) // 2 }")
    cen = exact_census(X, K, 3)
    for t in sorted(cen):
        u, h, b, tot = cen[t]
        print(f" t={t} ({t}/6 hỏng): duy nhất {u/tot:.4f}  hoà {h/tot:.4f}"
              f"  bị thắng {b/tot:.4f}  (n={tot})")


def table2_dmin_adversarial():
    print("\n== Bảng 2: d_min theo cấu trúc bản rõ + lỗi đối kháng ==")
    rng = random.Random(13)
    cases = [
        ("ngẫu nhiên p=5 m=12", 5,
         [tuple(rng.randrange(5) for _ in range(2)) for _ in range(12)]),
        ("hai hướng lặp p=5 m=12", 5, [(1, 0)] * 6 + [(0, 1)] * 6),
        ("một hướng p=5 m=12", 5, [(1, 2)] * 12),
        ("mọi vector !=0 p=3 m=8", 3,
         [(a, b) for a in range(3) for b in range(3) if (a, b) != (0, 0)]),
        ("cơ sở lặp p=29 m=20", 29, [(1, 0)] * 10 + [(0, 1)] * 10),
    ]
    for label, p, X in cases:
        print(f" {label}: d_min={min_block_weight(X, p)}"
              f"  bán kính duy nhất t<={(min_block_weight(X, p) - 1) // 2}")
    # lỗi đối kháng: D đạt d_min, e_j = -D x_j trên t block trong số b block
    # D x_j != 0 -> điểm đối thủ = b - t, hoà khi t = b/2, thắng khi t > b/2
    p, X = 5, cases[0][2]
    K = rand_key(random.Random(3), 2, p)
    d = min_block_weight(X, p)
    D = next(D for D in all_matrices(2, p)
             if any(any(r) for r in D)
             and sum(1 for x in X if any(mat_vec(D, x, p))) == d
             and det_mod(tuple(tuple((K[i][j] + D[i][j]) % p
                                     for j in range(2)) for i in range(2)), p))
    Kp = tuple(tuple((K[i][j] + D[i][j]) % p for j in range(2))
               for i in range(2))
    nz = [j for j, x in enumerate(X) if any(mat_vec(D, x, p))]
    print(f" đối kháng (b=d_min={d}, det(K+D)={det_mod(Kp, p)}):")
    for t in range(0, d + 1):
        Y = [mat_vec(K, x, p) for x in X]
        for j in nz[:t]:
            dx = mat_vec(D, X[j], p)
            Y[j] = tuple((Y[j][i] + dx[i]) % p for i in range(2))
        print(f"  t={t}: điểm K={score(K, X, Y, p)}"
              f"  điểm K+D={score(Kp, X, Y, p)}")


def table3_relaxation():
    print("\n== Bảng 3: relaxation (mọi ma trận) vs khả nghịch, p=5 n=2 ==")
    rng = random.Random(12)
    for m, t in [(6, 2), (6, 3), (8, 4), (10, 5), (10, 8)]:
        trials = 40
        sing = relax_miss = inv_miss = 0
        winners = excluded = 0
        for _ in range(trials):
            K, X, Y = rand_instance(rng, 2, 5, m, t)
            _, nw, sing_c, _, exc = relaxation_exclusion(X, Y, 5)
            sing += sing_c > 0
            winners += nw
            excluded += exc
            _, wr = exhaustive_best(X, Y, 5, invertible_only=False)
            _, wi = exhaustive_best(X, Y, 5)
            relax_miss += K not in wr
            inv_miss += K not in wi
        print(f" m={m} t={t}: minimizer relaxation có suy biến {sing}/{trials}"
              f"  #minimizer TB {winners/trials:.2f}"
              f"  loại TB {excluded/trials:.2f}"
              f"  relaxation mất K {relax_miss}  khả nghịch mất K {inv_miss}")


def table4_rank():
    print("\n== Bảng 4: không nhiễu, số khóa khớp theo hạng bản rõ, p=3 n=3 ==")
    K = rand_key(random.Random(9), 3, 3)
    cases = [
        ("hạng 3 (cơ sở)", [(1, 0, 0), (0, 1, 0), (0, 0, 1)]),
        ("hạng 2, m=3", [(1, 0, 0), (0, 1, 0), (1, 1, 0)]),
        ("hạng 2, m=2", [(1, 2, 0), (0, 1, 0)]),
        ("hạng 1, m=2", [(1, 1, 1), (2, 2, 2)]),
        ("hạng 0, m=1", [(0, 0, 0)]),
    ]
    for label, X in cases:
        cnt, formula, r = consistent_keys(X, K, 3)
        print(f" {label}: đếm={cnt}  công thức={formula}  rank={r}")


def table5_subset():
    print("\n== Bảng 5: giải mã tập con block, p=29 (bảng chữ cái của abstract) ==")
    rng = random.Random(11)
    for n, m, t in [(2, 40, 20), (3, 40, 20), (4, 40, 20), (4, 30, 24)]:
        K, X, Y = rand_instance(rng, n, 29, m, t)
        t0 = time.time()
        rh = subset_decode(X, Y, 29, hash_consensus=True)
        dth = time.time() - t0
        line = (f" n={n} m={m} t={t}: hash ok={rh['key'] == K}"
                f" điểm={rh['score']} tập con={rh['subsets']}"
                f" chấm={rh['scored']} trùng đỉnh={rh['dup_top']}"
                f"/{rh['dup_second']} {dth:.2f}s |GL|={gl_size(n, 29):.3g}")
        if n <= 3:
            t0 = time.time()
            r = subset_decode(X, Y, 29)
            line += (f" | naive ok={r['key'] == K} chấm={r['scored']}"
                     f" {time.time() - t0:.2f}s")
        print(line)


def table6_hash_scaling():
    print("\n== Bảng 6: đồng thuận băm khi hỏng gần như toàn bộ, p=29 n=2 ==")
    rng = random.Random(21)
    for m, t in [(200, 190), (500, 475), (500, 490), (1000, 990),
                 (2000, 1980)]:
        K, X, Y = rand_instance(rng, 2, 29, m, t)
        t0 = time.time()
        rh = subset_decode(X, Y, 29, hash_consensus=True)
        print(f" m={m} hỏng={t} ({t/m:.0%}, sạch={m-t}): ok={rh['key'] == K}"
              f" điểm={rh['score']} tập con={rh['subsets']}"
              f" ứng viên phân biệt={rh['distinct_candidates']}"
              f" trùng đỉnh={rh['dup_top']}/{rh['dup_second']}"
              f" {time.time() - t0:.2f}s")


def table7_union_bound():
    print("\n== Bảng 7: union bound xác suất có đối thủ hoà/thắng, n=2 p=29 ==")
    print(" theo tỉ lệ hỏng:")
    for frac in (0.5, 0.9, 0.95, 0.99):
        row = []
        for m in (20, 50, 100, 200, 500, 1000, 2000):
            t = int(frac * m)
            row.append(f"m={m}:{union_bound_identifiable(m, t, 2, 29):.3g}")
        print(f"  hỏng {frac:.0%}: " + "  ".join(row))
    print(" theo số block sạch cố định c (m tăng = thêm block hỏng):")
    for c in (5, 8, 10, 12, 15, 20):
        row = []
        for m in (10 * c, 100 * c):
            row.append(f"m={m}:{union_bound_identifiable(m, m - c, 2, 29):.3g}")
        print(f"  sạch c={c}: " + "  ".join(row))


def table8_formulation():
    print("\n== Bảng 8: kích thước công thức ép khả nghịch + tập con vs |GL| ==")
    for n in range(2, 9):
        s = formulation_sizes(n, 100)
        print(f" n={n}: khai triển định thức {s['perm_terms']} hạng tử"
              f" ({s['perm_factors']} thừa số) | chứng chỉ nghịch đảo"
              f" {s['cert_vars']} biến, {s['cert_eqs']} phương trình,"
              f" {s['cert_products']} tích")
    for n, m in [(2, 100), (3, 100), (4, 100), (4, 40)]:
        print(f" n={n} m={m}: tập con C(m,n)={comb(m, n)}"
              f"  so |GL({n},29)|={gl_size(n, 29):.3g}")


if __name__ == "__main__":
    t0 = time.time()
    table1_census()
    table2_dmin_adversarial()
    table3_relaxation()
    table4_rank()
    table5_subset()
    table6_hash_scaling()
    table7_union_bound()
    table8_formulation()
    print(f"\nTổng thời gian benchmark: {time.time() - t0:.1f}s")
