"""Sentence windows over a judgment and merging of window outputs."""
def plan_windows(n, size, stride):
    if n <= 0 or size <= 0 or stride <= 0:
        raise ValueError(f"plan_windows needs positive n, size, stride (got {n}, {size}, {stride})")
    if n <= size:
        return [(0, n)]
    starts = list(range(0, n - size + 1, stride))
    if starts[-1] + size < n:
        starts.append(n - size)
    return [(s, s + size) for s in starts]


def merge_window_probs(n, windows, window_probs):
    sums, counts = [None] * n, [0] * n
    for (start, end), probs in zip(windows, window_probs):
        if len(probs) != end - start:
            raise ValueError(f"window ({start}, {end}) has {len(probs)} probability rows")
        for offset, p in enumerate(probs):
            i = start + offset
            sums[i] = list(p) if sums[i] is None else [a + b for a, b in zip(sums[i], p)]
            counts[i] += 1
    missing = [i for i in range(n) if counts[i] == 0]
    if missing:
        raise ValueError(f"sentences not covered by any window: {missing[:5]}")
    return [[v / counts[i] for v in sums[i]] for i in range(n)]
