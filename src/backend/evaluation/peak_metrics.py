"""Ghép đỉnh phát hiện với nhãn theo chỉ số mẫu, tính các chỉ số theo %."""
from dataclasses import dataclass
from numbers import Real

import numpy as np

from backend.exceptions import SignalError
from backend.loaders.validation import positive, validate_annotations


@dataclass
class MatchingResult:
    method: str
    tolerance_samples: int
    pairs: np.ndarray
    false_positives: np.ndarray
    false_negatives: np.ndarray


@dataclass
class EvaluationResult:
    matching: MatchingResult
    tp: int
    fp: int
    fn: int
    sensitivity: float | None
    ppv: float | None
    f1: float | None
    mae_samples: float | None
    mae_ms: float | None


def _lab_pairs(detected, reference, tol):
    """Cell 41. Chọn nhãn gần nhất, bỏ qua nếu nhãn đã ghép."""
    used = set()
    for d in detected:
        if not reference.size:
            break
        distances = np.abs(reference-d)
        j = int(np.argmin(distances))
        if distances[j] <= tol and j not in used:
            used.add(j)
            yield d, reference[j]


def _optimal_pairs(detected, reference, tol):
    """Ghép theo thứ tự, tối đa số cặp rồi tối thiểu tổng lệch tuyệt đối.

    Cây Fenwick lưu phương án tốt nhất trên mỗi tiền tố nhãn.
    Duyệt nhãn từ phải sang trái để không dùng lại cùng một phát hiện.
    """
    tree = [(0, 0, 0)] * (len(reference)+1)
    nodes = [None]

    def best(j):
        score = (0, 0, 0)
        while j:
            score = max(score, tree[j])
            j -= j & -j
        return score

    for d in detected.tolist():
        lo = int(reference.searchsorted(d-tol))
        hi = int(reference.searchsorted(d+tol, side="right"))
        for j in range(hi-1, lo-1, -1):
            size, neg_cost, previous = best(j)
            r = int(reference[j])
            nodes.append((d, r, previous))
            score = (size+1, neg_cost-abs(d-r), len(nodes)-1)
            k = j+1
            while k < len(tree):
                tree[k] = max(tree[k], score)
                k += k & -k

    index = best(len(reference))[2]
    pairs = []
    while index:
        d, r, index = nodes[index]
        pairs.append((d, r))
    return reversed(pairs)


def match_r_peaks(detected, reference, fs, tolerance_ms=50, method="lab", *, n_samples=None):
    """Cột 0 là mẫu phát hiện, cột 1 là mẫu tham chiếu. Tính cả biên dung sai."""
    fs = positive(fs, "fs")
    if (not isinstance(tolerance_ms, Real) or isinstance(tolerance_ms, bool)
            or not np.isfinite(tolerance_ms) or tolerance_ms < 0):
        raise SignalError("Dung sai phải hữu hạn và không âm.")
    if method not in ("lab", "optimal"):
        raise SignalError("Chọn phương pháp ghép lab hoặc optimal.")
    tol = round(fs * tolerance_ms / 1000)
    limit = np.iinfo(np.int64).max if n_samples is None else n_samples
    detected = validate_annotations(detected, limit)
    if reference is None:
        return None
    reference = validate_annotations(reference, limit)
    algorithm = _lab_pairs if method == "lab" else _optimal_pairs
    pairs = np.asarray(list(algorithm(detected, reference, tol)), dtype=np.int64).reshape(-1, 2)
    return MatchingResult(method, tol, pairs, np.setdiff1d(detected, pairs[:, 0]),
                          np.setdiff1d(reference, pairs[:, 1]))


def evaluate_r_peaks(detected, reference, fs, tolerance_ms=50, method="lab", *, n_samples=None):
    """Thiếu nhãn trả None. Chỉ số có mẫu số bằng 0 được để trống."""
    match = match_r_peaks(detected, reference, fs, tolerance_ms, method, n_samples=n_samples)
    if match is None:
        return None
    tp, fp, fn = len(match.pairs), len(match.false_positives), len(match.false_negatives)
    mae = float(np.abs(match.pairs[:, 0]-match.pairs[:, 1]).mean()) if tp else None
    return EvaluationResult(match, tp, fp, fn,
                            100*tp/(tp+fn) if tp+fn else None,
                            100*tp/(tp+fp) if tp+fp else None,
                            200*tp/(2*tp+fp+fn) if tp+fp+fn else None,
                            mae, 1000*mae/fs if tp else None)
