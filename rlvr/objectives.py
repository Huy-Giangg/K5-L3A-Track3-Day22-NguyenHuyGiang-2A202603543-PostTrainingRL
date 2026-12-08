"""Scalar exercises for grouped policy objectives."""

import math


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((x - mean) ** 2 for x in values) / (n - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số -> ValueError. rewards rỗng -> ([], 0.0).
    # 2. Nếu scale="batch": batch_std = std mẫu (n - 1) của toàn bộ rewards.
    # 3. Với mỗi nhóm G phần tử liên tiếp:
    #        mean_g, std_g = trung bình và std mẫu của nhóm
    #        nếu std (theo scale) <= 1e-8: đếm là nhóm zero-std
    #        mẫu số: group -> std_g + eps, batch -> batch_std + eps, none -> 1
    #        advantage_i = (r_i - mean_g) / mẫu số   (mẫu số = 0 -> 0)
    # 4. return (advantages, số nhóm zero-std / số nhóm)
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số hữu hạn.")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int dương.")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là 'group', 'batch' hoặc 'none'.")
    if not _is_finite_number(eps) or eps < 0:
        raise ValueError("eps phải là số hữu hạn không âm.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not rewards:
        return ([], 0.0)

    vals = [float(r) for r in rewards]
    eps = float(eps)
    batch_std = _sample_std(vals) if scale == "batch" else 0.0

    advantages: list[float] = []
    zero_std_groups = 0
    num_groups = len(vals) // G

    for start in range(0, len(vals), G):
        group = vals[start:start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1

        if scale == "none":
            denom = 1.0
        elif scale == "batch":
            denom = batch_std + eps
        else:
            denom = std_g + eps

        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((r - mean_g) / denom for r in group)

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError. eps_high None -> dùng eps_low.
    # 2. clipped = clamp(ratio, 1 - eps_low, 1 + eps_high)
    # 3. return -min(ratio * adv, clipped * adv)
    if not _is_finite_number(ratio) or ratio < 0:
        raise ValueError("ratio phải là số hữu hạn không âm.")
    if not _is_finite_number(adv):
        raise ValueError("adv phải là số hữu hạn.")
    if not _is_finite_number(eps_low) or eps_low < 0:
        raise ValueError("eps_low phải là số hữu hạn không âm.")
    if eps_high is None:
        eps_high = eps_low
    elif not _is_finite_number(eps_high) or eps_high < 0:
        raise ValueError("eps_high phải là số hữu hạn không âm hoặc None.")

    ratio = float(ratio)
    adv = float(adv)
    eps_low = float(eps_low)
    eps_high = float(eps_high)
    clipped = min(max(ratio, 1.0 - eps_low), 1.0 + eps_high)
    loss = -min(ratio * adv, clipped * adv)
    return 0.0 if loss == 0.0 else float(loss)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    # Pseudo-code
    # 1. Kiểm tra hình dạng, kiểu, mask chỉ 0/1, loss_type -> ValueError.
    # 2. kept_i = các token loss của completion i có mask = 1
    # 3. grpo: trung bình mỗi completion (rỗng -> 0), rồi trung bình các completion
    #    dapo: tổng mọi token giữ lại / tổng số token giữ lại (0 token -> 0.0)
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là 'grpo' hoặc 'dapo'.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài.")

    kept_rows: list[list[float]] = []
    for losses, masks in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(masks, list) or len(losses) != len(masks):
            raise ValueError("Mỗi hàng trong per_token và mask phải là list cùng độ dài.")
        kept: list[float] = []
        for loss_val, m in zip(losses, masks):
            if not _is_finite_number(loss_val):
                raise ValueError("Mọi token loss phải là số hữu hạn.")
            if not _is_strict_int(m) or m not in (0, 1):
                raise ValueError("Mọi giá trị mask phải là int 0 hoặc 1.")
            if m == 1:
                kept.append(float(loss_val))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        comp_means = [sum(row) / len(row) if row else 0.0 for row in kept_rows]
        return sum(comp_means) / len(comp_means)

    total_tokens = sum(len(row) for row in kept_rows)
    if total_tokens == 0:
        return 0.0
    return sum(sum(row) for row in kept_rows) / total_tokens
