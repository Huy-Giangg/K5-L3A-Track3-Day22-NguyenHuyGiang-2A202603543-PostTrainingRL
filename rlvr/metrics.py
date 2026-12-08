"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, k phải là int.")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families phải là dict.")
    if not _is_strict_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương.")
    if not _is_strict_int(seed):
        raise ValueError("seed phải là int.")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")

    by_family: dict[str, list[str]] = defaultdict(list)
    for task_id in keys:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là str khác rỗng.")
        if not (_is_finite_number(a[task_id]) and _is_finite_number(b[task_id])):
            raise ValueError(f"Giá trị của {task_id} phải là số hữu hạn.")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError(f"Họ của {task_id} phải là str khác rỗng.")
        by_family[fam].append(task_id)

    family_deltas = [
        [float(a[tid]) - float(b[tid]) for tid in sorted(by_family[fam])]
        for fam in sorted(by_family)
    ]
    total_n = len(a)
    point = sum(delta for deltas in family_deltas for delta in deltas) / total_n

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for deltas in family_deltas:
            m = len(deltas)
            for _ in range(m):
                total += deltas[rng.randrange(m)]
        boot_means.append(total / total_n)

    boot_means.sort()
    lo_idx = max(0, min(iters - 1, math.ceil(0.025 * iters) - 1))
    hi_idx = max(0, min(iters - 1, math.ceil(0.975 * iters) - 1))
    return (point, boot_means[lo_idx], boot_means[hi_idx])


def _aggregate_subset(subset_rows: list[dict], pair_stats: list[tuple[int, int, int]], ks: list[int]) -> dict:
    out = {
        f"pass_at_{k}": sum(pass_at_k(n_s, c_s, k) for n_s, c_s, _ in pair_stats) / len(pair_stats)
        for k in ks
    }
    out["greedy_accuracy"] = sum(g_corr for _, _, g_corr in pair_stats) / len(pair_stats)
    total_rows = len(subset_rows)
    out["format_rate"] = sum(1 for row in subset_rows if row["formatted"]) / total_rows
    out["truncation_rate"] = sum(1 for row in subset_rows if row["truncated"]) / total_rows
    out["mean_length"] = sum(row["length"] for row in subset_rows) / total_rows
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if isinstance(k_list, (str, bytes, dict)):
        raise ValueError("k_list phải là dãy int dương.")
    try:
        ks = list(k_list)
    except TypeError as error:
        raise ValueError("k_list phải là iterable.") from error
    if not ks or not all(_is_strict_int(k) and k >= 1 for k in ks) or len(set(ks)) != len(ks):
        raise ValueError("k_list phải là dãy các int dương duy nhất.")

    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    if not rows:
        return {}

    by_ckpt_id: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        tid = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(tid)):
            raise ValueError("checkpoint, family và id phải là str khác rỗng.")
        if not _is_strict_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted và truncated phải là bool.")
        if not _is_strict_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_strict_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")
        by_ckpt_id[(ckpt, tid)].append(row)

    ckpt_rows: dict[str, list[dict]] = defaultdict(list)
    ckpt_fam_rows: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    ckpt_pairs: dict[str, list[tuple[int, int, int]]] = defaultdict(list)
    ckpt_fam_pairs: dict[str, dict[str, list[tuple[int, int, int]]]] = defaultdict(lambda: defaultdict(list))

    max_k = max(ks)
    for (ckpt, tid), group in by_ckpt_id.items():
        families = {r["family"] for r in group}
        if len(families) != 1:
            raise ValueError(f"Cặp ({ckpt}, {tid}) có nhiều hơn một family.")
        fam = next(iter(families))

        sample_indices = [r["sample_idx"] for r in group]
        if len(set(sample_indices)) != len(sample_indices):
            raise ValueError(f"Trùng sample_idx trong cặp ({ckpt}, {tid}).")

        greedy_rows = [r for r in group if r["greedy"]]
        sampled_rows = [r for r in group if not r["greedy"]]
        if len(greedy_rows) != 1 or not sampled_rows:
            raise ValueError(f"Cặp ({ckpt}, {tid}) phải có đúng 1 greedy và ít nhất 1 mẫu thường.")
        if max_k > len(sampled_rows):
            raise ValueError(f"k={max_k} vượt quá số mẫu thường của ({ckpt}, {tid}).")

        stats = (len(sampled_rows), sum(r["correct"] for r in sampled_rows), greedy_rows[0]["correct"])
        ckpt_rows[ckpt].extend(group)
        ckpt_fam_rows[ckpt][fam].extend(group)
        ckpt_pairs[ckpt].append(stats)
        ckpt_fam_pairs[ckpt][fam].append(stats)

    result = {}
    for ckpt in sorted(ckpt_rows):
        summary = _aggregate_subset(ckpt_rows[ckpt], ckpt_pairs[ckpt], ks)
        summary["by_family"] = {
            fam: _aggregate_subset(ckpt_fam_rows[ckpt][fam], ckpt_fam_pairs[ckpt][fam], ks)
            for fam in sorted(ckpt_fam_rows[ckpt])
        }
        result[ckpt] = summary
    return result
