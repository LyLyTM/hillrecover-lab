"""Khôi phục khóa Hill từ quan sát hỏng thưa trên trường hữu hạn F_p.

Mô hình (tái dựng tường minh từ abstract arXiv:2612.34517, chỉ đọc abstract):
khóa K khả nghịch n x n trên F_p, block bản rõ x_j (known-plaintext),
quan sát y_j = K x_j + e_j, trong đó e_j = 0 (block sạch) hoặc e_j != 0
(block hỏng). Mục tiêu khôi phục: cực tiểu hoá *metric block rời rạc*
của phần dư, tức số block mà K' x_j != y_j, trên các K' khả nghịch
(bài toán thật) hoặc trên mọi ma trận (relaxation).

Mọi phép đếm ở quy mô nhỏ đều vét cạn/chính xác (Fraction khi là xác suất);
quy mô lớn (p=29 như abstract) dùng Monte Carlo có seed cố định và ghi rõ.
Chỉ dùng thư viện chuẩn.
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb, exp, factorial, lgamma, log, sqrt


# ---------------------------------------------------------------- đại số F_p
def mat_vec(K, x, p):
    return tuple(sum(K[i][j] * x[j] for j in range(len(x))) % p
                 for i in range(len(K)))


def mat_mul(A, B, p):
    n, m, q = len(A), len(B), len(B[0])
    return tuple(tuple(sum(A[i][k] * B[k][j] for k in range(m)) % p
                       for j in range(q)) for i in range(n))


def det_mod(K, p):
    n = len(K)
    A = [list(row) for row in K]
    det = 1
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] % p), None)
        if piv is None:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        det = det * A[col][col] % p
        inv = pow(A[col][col], -1, p)
        for r in range(col + 1, n):
            f = A[r][col] * inv % p
            if f:
                for c in range(col, n):
                    A[r][c] = (A[r][c] - f * A[col][c]) % p
    return det % p


def inv_mod(K, p):
    """Nghịch đảo ma trận trên F_p, None nếu suy biến."""
    n = len(K)
    A = [list(K[i]) + [1 if i == j else 0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] % p), None)
        if piv is None:
            return None
        A[col], A[piv] = A[piv], A[col]
        inv = pow(A[col][col], -1, p)
        A[col] = [v * inv % p for v in A[col]]
        for r in range(n):
            if r != col and A[r][col]:
                f = A[r][col]
                A[r] = [(a - f * b) % p for a, b in zip(A[r], A[col])]
    return tuple(tuple(row[n:]) for row in A)


def rank_mod(cols, p):
    """Hạng của tập vector cột trên F_p."""
    if not cols:
        return 0
    n = len(cols[0])
    A = [[cols[j][i] for j in range(len(cols))] for i in range(n)]
    rank = 0
    for col in range(len(cols)):
        piv = next((r for r in range(rank, n) if A[r][col] % p), None)
        if piv is None:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        inv = pow(A[rank][col], -1, p)
        A[rank] = [v * inv % p for v in A[rank]]
        for r in range(n):
            if r != rank and A[r][col]:
                f = A[r][col]
                A[r] = [(a - f * b) % p for a, b in zip(A[r], A[rank])]
        rank += 1
    return rank


def key_from_blocks(X, Y, p):
    """K duy nhất với K x_j = y_j cho n block, None nếu X suy biến.

    X, Y là danh sách n vector cột. K = Y_mat * X_mat^{-1}."""
    n = len(X)
    if n == 2:
        (a, c), (b, d) = X
        det = (a * d - b * c) % p
        if det == 0:
            return None
        s = pow(det, -1, p)
        Xi = ((d * s % p, -b * s % p), (-c * s % p, a * s % p))
        Ym = ((Y[0][0], Y[1][0]), (Y[0][1], Y[1][1]))
        return mat_mul(Ym, Xi, p)
    Xm = tuple(tuple(X[j][i] for j in range(n)) for i in range(n))
    Ym = tuple(tuple(Y[j][i] for j in range(n)) for i in range(n))
    Xi = inv_mod(Xm, p)
    if Xi is None:
        return None
    return mat_mul(Ym, Xi, p)


def score(K, X, Y, p):
    """Metric block rời rạc: số block phần dư khác 0."""
    n = len(K)
    bad = 0
    for x, y in zip(X, Y):
        for i in range(n):
            row = K[i]
            if sum(row[j] * x[j] for j in range(n)) % p != y[i]:
                bad += 1
                break
    return bad


def all_matrices(n, p):
    for flat in product(range(p), repeat=n * n):
        yield tuple(tuple(flat[i * n:(i + 1) * n]) for i in range(n))


def gl_size(n, p):
    """|GL(n, F_p)|."""
    out = 1
    for i in range(n):
        out *= p ** n - p ** i
    return out


def rank_count(n, p, r):
    """Số ma trận n x n hạng r trên F_p (công thức q-binomial)."""
    if r == 0:
        return 1
    # Gaussian binomial C(n,r)_p^2 * |GL(r,p)|
    def qbinom(N, R):
        num = den = 1
        for i in range(R):
            num *= p ** (N - i) - 1
            den *= p ** (R - i) - 1
        return num // den
    return qbinom(n, r) ** 2 * gl_size(r, p)


# ------------------------------------------------------------- vét cạn khóa
def exhaustive_best(X, Y, p, invertible_only=True):
    """(điểm tốt nhất, danh sách mọi ma trận đạt điểm đó) bằng vét cạn."""
    n = len(X[0])
    best, winners = None, []
    for K in all_matrices(n, p):
        if invertible_only and det_mod(K, p) == 0:
            continue
        s = score(K, X, Y, p)
        if best is None or s < best:
            best, winners = s, [K]
        elif s == best:
            winners.append(K)
    return best, winners


def relaxation_exclusion(X, Y, p):
    """Relaxation (mọi ma trận) + loại ứng viên suy biến theo thứ tự điểm.

    Trả về (điểm relaxation, số minimizer relaxation, số minimizer suy biến,
    điểm khả nghịch tốt nhất, số ứng viên phải loại trước khi gặp khả nghịch
    ở mức điểm tối ưu khả nghịch)."""
    n = len(X[0])
    scored = sorted(((score(K, X, Y, p), K) for K in all_matrices(n, p)),
                    key=lambda t: t[0])
    relax_best = scored[0][0]
    relax_winners = [K for s, K in scored if s == relax_best]
    sing = sum(1 for K in relax_winners if det_mod(K, p) == 0)
    inv_best = next(s for s, K in scored if det_mod(K, p) != 0)
    excluded = sum(1 for s, K in scored
                   if s < inv_best or (s == inv_best and det_mod(K, p) == 0))
    return relax_best, len(relax_winners), sing, inv_best, excluded


# ------------------------------------------------------- giải mã tập con block
def subset_decode(X, Y, p, hash_consensus=False, top_l=20):
    """Vét cạn tập con n block: giải K từ tập con, chấm điểm, giữ tốt nhất.

    hash_consensus=True: đếm số lần mỗi ứng viên xuất hiện từ mọi tập con
    (khóa thật được sinh bởi mọi tập con sạch khả nghịch nên trùng lặp nhiều),
    chỉ chấm điểm top_l ứng viên trùng lặp nhất thay vì mọi ứng viên.
    Trả dict kết quả + thống kê công việc."""
    n, m = len(X[0]), len(X)
    counts = {}
    tried = singular_x = singular_k = 0
    candidates = []
    for S in combinations(range(m), n):
        tried += 1
        K = key_from_blocks([X[j] for j in S], [Y[j] for j in S], p)
        if K is None:
            singular_x += 1
            continue
        if det_mod(K, p) == 0:
            singular_k += 1
            continue
        if hash_consensus:
            counts[K] = counts.get(K, 0) + 1
        else:
            candidates.append(K)
    if hash_consensus:
        ranked = sorted(counts.items(), key=lambda kv: -kv[1])
        to_score = [K for K, _ in ranked[:top_l]]
        dup_top = ranked[0][1] if ranked else 0
        dup_second = ranked[1][1] if len(ranked) > 1 else 0
    else:
        to_score, dup_top, dup_second = candidates, None, None
    best_K, best_s = None, None
    for K in to_score:
        s = score(K, X, Y, p)
        if best_s is None or s < best_s:
            best_K, best_s = K, s
    return {"key": best_K, "score": best_s, "subsets": tried,
            "singular_x": singular_x, "singular_k": singular_k,
            "distinct_candidates": len(counts) if hash_consensus
            else len(set(candidates)),
            "scored": len(to_score), "dup_top": dup_top,
            "dup_second": dup_second}


# ------------------------------------------- bán kính giải mã / nhận dạng được
def min_block_weight(X, p):
    """d_min = min_{D != 0} #{j : D x_j != 0} (trọng lượng block tối thiểu
    của mã sinh bởi bản rõ). Bán kính giải mã duy nhất là floor((d_min-1)/2)."""
    n = len(X[0])
    zero = tuple(tuple(0 for _ in range(n)) for _ in range(n))
    best = None
    for D in all_matrices(n, p):
        if D == zero:
            continue
        w = sum(1 for x in X if any(mat_vec(D, x, p)))
        if best is None or w < best:
            best = w
    return best


def competitor_beat_probability(b, m, t, n, p):
    """Xác suất chính xác (Fraction) một đối thủ K+D với đúng b block mà
    D x_j != 0 đạt điểm <= t (tức hoà/thắng khóa thật), khi tập block hỏng
    cỡ t chọn đều và lỗi mỗi block hỏng đều trên các vector khác 0.

    Đối thủ cần Z >= b - s lần lỗi 'trúng' e_j = -D x_j, trong đó s là số
    block hỏng nằm trong b block D x_j != 0 (siêu hình học), Z ~ Bin(s, q),
    q = 1/(p^n - 1)."""
    q = Fraction(1, p ** n - 1)
    total = Fraction(0)
    for s in range(max(0, t - (m - b)), min(b, t) + 1):
        p_s = Fraction(comb(b, s) * comb(m - b, t - s), comb(m, t))
        need = b - s
        if need <= 0:
            p_z = Fraction(1)
        elif need > s:
            p_z = Fraction(0)
        else:
            p_z = sum(Fraction(comb(s, z)) * q ** z * (1 - q) ** (s - z)
                      for z in range(need, s + 1))
        total += p_s * p_z
    return total


def _log_comb(N, K):
    if K < 0 or K > N:
        return float("-inf")
    return lgamma(N + 1) - lgamma(K + 1) - lgamma(N - K + 1)


def beat_probability_float(b, m, t, n, p):
    """Bản float log-space của competitor_beat_probability cho m lớn."""
    q = 1.0 / (p ** n - 1)
    log_denom = _log_comb(m, t)
    total = 0.0
    for s in range(max(0, t - (m - b)), min(b, t) + 1):
        need = b - s
        if need > s:
            continue
        log_ps = _log_comb(b, s) + _log_comb(m - b, t - s) - log_denom
        if log_ps < -745:
            continue
        if need <= 0:
            tail = 1.0
        elif need == 1:
            tail = 1.0 - (1.0 - q) ** s
        else:
            # đuôi nhị thức từ z=need, tỉ số hạng liên tiếp nhỏ khi q bé
            log_term = (_log_comb(s, need) + need * log(q)
                        + (s - need) * log(1.0 - q))
            tail = 0.0
            z = need
            while z <= s and log_term > -745:
                tail += exp(log_term)
                if z == s:
                    break
                ratio = (s - z) / (z + 1) * q / (1.0 - q)
                if ratio < 1e-15:
                    break
                log_term += log(ratio)
                z += 1
            tail = min(tail, 1.0)
        total += exp(log_ps) * tail
    return total


def union_bound_identifiable(m, t, n, p):
    """Cận trên (float) xác suất tồn tại đối thủ hoà/thắng khóa thật, lấy
    kỳ vọng trên bản rõ x_j đều độc lập trên F_p^n (kể cả vector 0).

    Đối thủ D hạng r: b = #{D x_j != 0} ~ Bin(m, 1 - p^{-r}); cộng dồn xác
    suất hoà/thắng theo phân phối b (cắt đuôi ngoài 12 sigma, đóng góp bị
    cắt < 1e-30), nhân số ma trận hạng r."""
    total = 0.0
    for r in range(1, n + 1):
        cnt = rank_count(n, p, r)
        pr = 1.0 - p ** (-r)
        mean, sd = m * pr, sqrt(m * pr * (1 - pr))
        lo = max(0, int(mean - 12 * sd - 2))
        hi = min(m, int(mean + 12 * sd + 3))
        exp_beat = 0.0
        for b in range(lo, hi + 1):
            log_pb = (_log_comb(m, b) + b * log(pr)
                      + (m - b) * log(1 - pr))
            if log_pb < -745:
                continue
            exp_beat += exp(log_pb) * beat_probability_float(b, m, t, n, p)
        total += cnt * exp_beat
    return total


def exact_census(X, K, p):
    """Liệt kê MỌI mẫu lỗi (mỗi block: 0 hoặc vector khác 0 bất kỳ) và phân
    loại theo số block hỏng t: khóa thật là minimizer khả nghịch duy nhất /
    hoà / bị thắng. Trả dict t -> (duy_nhất, hoà, bị_thắng, tổng)."""
    n, m = len(X[0]), len(X)
    keys = [M for M in all_matrices(n, p) if det_mod(M, p) != 0]
    pred = [[mat_vec(M, x, p) for x in X] for M in keys]
    k_idx = keys.index(K)
    vecs = list(product(range(p), repeat=n))
    # matchers[j][y] = các khóa dự đoán đúng y ở block j (ít hơn nhiều so với
    # toàn bộ khóa); điểm = m - số khớp, khóa thật khớp đúng m - t block.
    matchers = []
    for j in range(m):
        by_y = {}
        for ki in range(len(keys)):
            by_y.setdefault(pred[ki][j], []).append(ki)
        matchers.append(by_y)
    out = {}
    matches = [0] * len(keys)

    def rec(j, t):
        if j == m:
            mine = m - t
            best_other = max(matches[ki] for ki in range(len(keys))
                             if ki != k_idx)
            u, h, b_, tot = out.get(t, (0, 0, 0, 0))
            if mine > best_other:
                u += 1
            elif mine == best_other:
                h += 1
            else:
                b_ += 1
            out[t] = (u, h, b_, tot + 1)
            return
        y_clean = mat_vec(K, X[j], p)
        for e in vecs:
            y = tuple((y_clean[i] + e[i]) % p for i in range(n))
            hit = matchers[j].get(y, ())
            for ki in hit:
                matches[ki] += 1
            rec(j + 1, t + (1 if any(e) else 0))
            for ki in hit:
                matches[ki] -= 1

    rec(0, 0)
    return out


def consistent_keys(X, K, p):
    """Số khóa khả nghịch khớp hoàn toàn quan sát không nhiễu y_j = K x_j,
    bằng liệt kê; kèm công thức prod_{i=r}^{n-1} (p^n - p^i), r = rank(X)."""
    n = len(X[0])
    Y = [mat_vec(K, x, p) for x in X]
    cnt = sum(1 for M in all_matrices(n, p)
              if det_mod(M, p) != 0 and score(M, X, Y, p) == 0)
    r = rank_mod(X, p)
    formula = 1
    for i in range(r, n):
        formula *= p ** n - p ** i
    return cnt, formula, r


def formulation_sizes(n, m):
    """Kích thước hai cách ép khả nghịch (đếm tường minh, tái dựng):
    khai triển hoán vị của định thức: n! hạng tử, mỗi hạng tử tích n biến;
    chứng chỉ ma trận nghịch đảo: 2n^2 biến, n^2 phương trình, n^3 tích.
    Metric block: m biến nhị phân (block hỏng hay không)."""
    return {"perm_terms": factorial(n), "perm_factors": factorial(n) * n,
            "cert_vars": 2 * n * n, "cert_eqs": n * n,
            "cert_products": n ** 3, "block_binaries": m}
