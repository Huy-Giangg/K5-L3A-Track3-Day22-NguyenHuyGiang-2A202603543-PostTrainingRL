"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}
_VALID_SPLITS = frozenset(_SPLIT_PRIORITY)


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _validate_passrates(passrates) -> list[dict]:
    if isinstance(passrates, (str, bytes, dict)):
        raise ValueError("passrates phải là một chuỗi/list các dict.")
    try:
        rows = list(passrates)
    except TypeError as error:
        raise ValueError("passrates phải là iterable.") from error

    seen_ids = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng passrate phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        c = row.get("c")
        if not _is_nonempty_str(task_id):
            raise ValueError("Thiếu hoặc sai trường id.")
        if task_id in seen_ids:
            raise ValueError(f"ID bị trùng: {task_id}")
        seen_ids.add(task_id)
        if not _is_nonempty_str(family):
            raise ValueError(f"Thiếu hoặc sai trường family cho {task_id}.")
        if not _is_strict_int(c) or not 0 <= c <= 8:
            raise ValueError(f"Trường c phải là int từ 0 đến 8 cho {task_id}.")
        if "n" in row and (not _is_strict_int(row["n"]) or row["n"] != 8):
            raise ValueError(f"Trường n nếu có phải bằng 8 cho {task_id}.")
    return rows


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu: không phải str -> TypeError.
    # 2. Parse expr thành cây (tự viết parser, hoặc dùng ast.parse(mode="eval") rồi
    #    chỉ cho phép: số nguyên, dấu trừ một ngôi trước số, +, -, *). Sai -> ValueError.
    # 3. canonical(node):
    #        lá số   -> str(int(giá trị))
    #        nút op  -> left, right = canonical(con trái), canonical(con phải)
    #                   nếu op là + hoặc *: sắp (left, right) theo thứ tự từ điển
    #                   trả "(" + left + op + right + ")"
    # 4. return canonical(gốc)
    if not isinstance(expr, str):
        raise TypeError("expr phải là str.")

    length = len(expr)
    pos = 0

    def skip_ws() -> None:
        nonlocal pos
        while pos < length and expr[pos].isspace():
            pos += 1

    def combine(op: str, left: str, right: str) -> str:
        if op in ("+", "*") and right < left:
            left, right = right, left
        return f"({left}{op}{right})"

    def parse_expr() -> str:
        nonlocal pos
        node = parse_term()
        while True:
            skip_ws()
            if pos < length and expr[pos] in ("+", "-"):
                op = expr[pos]
                pos += 1
                node = combine(op, node, parse_term())
            else:
                return node

    def parse_term() -> str:
        nonlocal pos
        node = parse_factor()
        while True:
            skip_ws()
            if pos < length and expr[pos] == "*":
                pos += 1
                node = combine("*", node, parse_factor())
            else:
                return node

    def parse_factor() -> str:
        nonlocal pos
        skip_ws()
        if pos >= length:
            raise ValueError("Biểu thức kết thúc bất ngờ.")
        if expr[pos] == "(":
            pos += 1
            node = parse_expr()
            skip_ws()
            if pos >= length or expr[pos] != ")":
                raise ValueError("Thiếu ngoặc đóng ')'.")
            pos += 1
            return node

        start = pos
        if expr[pos] == "-":
            pos += 1
            if pos >= length or not _is_ascii_digit(expr[pos]):
                raise ValueError("Dấu âm một ngôi phải đứng liền trước chữ số ASCII.")
        if pos >= length or not _is_ascii_digit(expr[pos]):
            raise ValueError(f"Ký tự không hợp lệ tại vị trí {pos}.")
        while pos < length and _is_ascii_digit(expr[pos]):
            pos += 1
        return str(int(expr[start:pos]))

    try:
        result = parse_expr()
    except RecursionError as error:
        raise ValueError("Biểu thức lồng nhau quá sâu.") from error
    skip_ws()
    if pos != length:
        raise ValueError(f"Ký tự dư thừa tại vị trí {pos}.")
    return result


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    # Pseudo-code
    # 1. Kiểm tra từng dòng (id, family, expr, prompt, split) -> ValueError nếu sai.
    # 2. Duyệt rows theo id tăng dần (quy tắc tie-break khi trùng id: xem docstring).
    # 3. Giữ ba tập đã thấy: id, prompt_hash(prompt) (import từ rlvr.prompting),
    #    expr_fingerprint(expr). Trùng bất kỳ tập nào -> bỏ dòng.
    # 4. split = "heldout" nếu family thuộc heldout_families, ngược lại dùng split
    #    gốc (phải là train_pool hoặc dev).
    # 5. return {"train_pool": [...], "dev": [...], "heldout": [...]}
    if isinstance(heldout_families, (str, bytes, dict)):
        raise ValueError("heldout_families phải là iterable các tên họ.")
    try:
        heldout_list = list(heldout_families)
    except TypeError as error:
        raise ValueError("heldout_families phải là iterable.") from error
    for family in heldout_list:
        if not _is_nonempty_str(family):
            raise ValueError("Tên họ trong heldout_families phải là str khác rỗng.")
    heldout_set = set(heldout_list)

    if isinstance(rows, (str, bytes, dict)):
        raise ValueError("rows phải là iterable các dict.")
    try:
        row_list = list(rows)
    except TypeError as error:
        raise ValueError("rows phải là iterable.") from error

    prepared = []
    for row in row_list:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        task_id = row.get("id")
        family = row.get("family")
        expr = row.get("expr")
        prompt = row.get("prompt")
        raw_split = row.get("split")

        if not _is_nonempty_str(task_id) or not _is_nonempty_str(family):
            raise ValueError("id và family phải là str khác rỗng.")
        if not isinstance(expr, str):
            raise ValueError(f"expr phải là str cho {task_id}.")
        try:
            fp = expr_fingerprint(expr)
        except TypeError as error:
            raise ValueError(f"expr không hợp lệ cho {task_id}.") from error

        if not isinstance(prompt, list) or not all(isinstance(msg, dict) for msg in prompt):
            raise ValueError(f"prompt phải là list các dict cho {task_id}.")
        try:
            p_hash = prompt_hash(prompt)
        except (TypeError, ValueError) as error:
            raise ValueError(f"prompt không thể hash cho {task_id}.") from error

        if raw_split not in _VALID_SPLITS:
            raise ValueError(f"split không hợp lệ cho {task_id}: {raw_split}")
        if family in heldout_set:
            target_split = "heldout"
        else:
            if raw_split == "heldout":
                raise ValueError(f"Họ ngoài heldout_families không được có split='heldout': {task_id}")
            target_split = raw_split

        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Không thể tuần tự hóa dòng {task_id}.") from error

        prepared.append((
            (task_id, _SPLIT_PRIORITY[target_split], canonical_json),
            target_split,
            task_id,
            p_hash,
            fp,
            row,
        ))

    prepared.sort(key=lambda item: item[0])

    splits: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids = set()
    seen_prompts = set()
    seen_fps = set()

    for _, target_split, task_id, p_hash, fp, row in prepared:
        if task_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        splits[target_split].append(row)

    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    # Pseudo-code
    # 1. Kiểm tra miền của p và G -> ValueError.
    # 2. return P(cả G mẫu đúng) + P(cả G mẫu sai)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0.0 <= p <= 1.0:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")
    p = float(p)
    if G == 1 or p == 0.0 or p == 1.0:
        return 1.0
    return float((p ** G) + ((1.0 - p) ** G))


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    # Pseudo-code
    # 1. Kiểm tra miền tham số và từng dòng -> ValueError.
    # 2. eligible = các dòng có lo <= c <= hi, sắp theo (abs(c - 4), id).
    #    Ít hơn n dòng -> ValueError.
    # 3. Nếu per_family=False: lấy n id đầu của eligible.
    # 4. Ngược lại: gom eligible theo family; mỗi vòng duyệt family theo tên,
    #    lấy id kế tiếp của family đó (bỏ family đã hết), đến khi đủ n.
    if not _is_strict_int(n) or n < 0:
        raise ValueError("n phải là int không âm.")
    if not _is_strict_int(lo) or not _is_strict_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("lo và hi phải là int thỏa 0 <= lo <= hi <= 8.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    validated = _validate_passrates(passrates)
    eligible = [row for row in validated if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} dòng đủ điều kiện, nhỏ hơn n={n}.")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    buckets: dict[str, deque[str]] = {}
    for row in eligible:
        family = row["family"]
        if family not in buckets:
            buckets[family] = deque()
        buckets[family].append(row["id"])

    family_order = sorted(buckets)
    selected: list[str] = []
    while len(selected) < n:
        for family in family_order:
            bucket = buckets[family]
            if bucket:
                selected.append(bucket.popleft())
                if len(selected) == n:
                    break
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    # Pseudo-code
    # 1. Tạo dict id -> c, kiểm id thiếu hoặc lặp -> ValueError.
    # 2. Với mỗi id trong ids: p = c / 8, tính zero_std_prob(p, G).
    # 3. return trung bình (ids rỗng -> 0.0)
    if not _is_strict_int(G) or G < 1:
        raise ValueError("G phải là int >= 1.")

    validated = _validate_passrates(passrates)
    c_by_id = {row["id"]: row["c"] for row in validated}

    if isinstance(ids, (str, bytes, dict)):
        raise ValueError("ids phải là iterable các chuỗi ID.")
    try:
        id_list = list(ids)
    except TypeError as error:
        raise ValueError("ids phải là iterable.") from error

    seen_req = set()
    for task_id in id_list:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID trong ids phải là str khác rỗng.")
        if task_id in seen_req:
            raise ValueError(f"ID lặp trong ids: {task_id}")
        seen_req.add(task_id)
        if task_id not in c_by_id:
            raise ValueError(f"Thiếu ID trong passrates: {task_id}")

    if not id_list:
        return 0.0

    total = sum(zero_std_prob(c_by_id[task_id] / 8.0, G) for task_id in id_list)
    return total / len(id_list)
