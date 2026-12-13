import numpy as np


DISCOUNT = 1.0 / np.log2(np.arange(2, 12))
DISCOUNT_PREFIX = np.r_[0.0, DISCOUNT.cumsum()]


def ndcg_per_search(target, scores, sizes):
    """Вычисляет NDCG@10 для каждой выдачи в порядке sizes.

    Строки одной выдачи должны идти подряд, а внутри выдачи исходный
    порядок строк должен соответствовать лексикографическому item_id.
    Результат для выдачи без целевых действий равен NaN.
    """
    target = np.asarray(target)
    scores = np.asarray(scores, dtype=float)
    sizes = np.asarray(sizes)
    if target.ndim != 1 or scores.shape != target.shape or sizes.ndim != 1:
        raise ValueError("Ожидаются одномерные target, scores и размеры выдач")
    if sizes.size == 0 and target.size == 0:
        return np.empty(0)
    if sizes.dtype.kind not in "ui" or (sizes <= 0).any() or sizes.sum() != len(target):
        raise ValueError("Размеры выдач должны быть положительными целыми и покрывать все строки")
    if not np.isfinite(scores).all() or not np.isin(target, (0, 1, 3)).all():
        raise ValueError("Скоры должны быть конечными, а target принимать значения 0, 1, 3")

    sizes = sizes.astype(np.intp, copy=False)
    starts = sizes.cumsum() - sizes
    group = np.repeat(np.arange(len(sizes)), sizes)
    # Стабильная сортировка сохраняет порядок item_id при одинаковом скоре.
    ranked = np.lexsort((-scores, group))
    ranks = np.arange(len(DISCOUNT))
    in_group = ranks < sizes[:, None]
    positions = starts[:, None] + ranks
    positions[~in_group] = 0
    gains = target[ranked[positions]]
    dcg = (gains * DISCOUNT).sum(axis=1, where=in_group)

    engagements = np.add.reduceat(target > 0, starts).clip(max=len(DISCOUNT))
    contacts = np.add.reduceat(target == 3, starts).clip(max=len(DISCOUNT))
    idcg = DISCOUNT_PREFIX[engagements] + 2 * DISCOUNT_PREFIX[contacts]
    result = np.full(len(sizes), np.nan)
    return np.divide(dcg, idcg, out=result, where=idcg > 0)
