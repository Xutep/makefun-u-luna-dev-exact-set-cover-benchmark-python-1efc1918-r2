import sys
import random

def solve_case(U, M, data, pos):
    full = (1 << U) - 1
    masks = []
    for _ in range(M):
        k = data[pos]
        pos += 1
        mask = 0
        for x in data[pos:pos + k]:
            mask |= 1 << x
        pos += k
        if mask:
            masks.append(mask)

    union = 0
    for s in masks:
        union |= s
    if union != full:
        return -1, pos

    masks = sorted(set(masks), key=int.bit_count, reverse=True)
    kept = []
    for s in masks:
        if not any((s | t) == t for t in kept):
            kept.append(s)
    masks = kept
    Ksets = len(masks)

    by_elem = [[] for _ in range(U)]
    for j, s in enumerate(masks):
        x = s
        while x:
            b = x & -x
            by_elem[b.bit_length() - 1].append(j)
            x ^= b
    degree_order = sorted(range(U), key=lambda e: (len(by_elem[e]), e))
    conflict = []
    for e in range(U):
        cm = 0
        for j in by_elem[e]:
            cm |= 1 << j
        conflict.append(cm)

    def reduce_solution(chosen):
        i = 0
        while i < len(chosen):
            covered = 0
            for q, j in enumerate(chosen):
                if q != i:
                    covered |= masks[j]
            if covered == full:
                chosen.pop(i)
            else:
                i += 1
        return chosen

    rng_seed = (U << 32) ^ M
    for s in masks:
        rng_seed = ((rng_seed * 1000003) ^ s) & ((1 << 64) - 1)
    rng = random.Random(rng_seed)
    max_size = max(s.bit_count() for s in masks)
    trivial_lb = (U + max_size - 1) // max_size
    best = Ksets + 1
    for trial in range(31):
        uncovered = full
        chosen = []
        while uncovered:
            gains = [(s & uncovered).bit_count() for s in masks]
            top = max(gains)
            if not top:
                break
            if trial == 0:
                j = gains.index(top)
            else:
                eligible = [j for j, g in enumerate(gains) if g >= top - 1 and g > 0]
                j = eligible[rng.randrange(len(eligible))]
            chosen.append(j)
            uncovered &= ~masks[j]
        if not uncovered:
            size = len(reduce_solution(chosen))
            if size < best:
                best = size
                if best == trivial_lb:
                    break

    weights = [0.0] * U
    orders = [degree_order, list(reversed(degree_order))]
    base = list(range(U))
    for _ in range(16):
        order = base[:]
        rng.shuffle(order)
        orders.append(order)
    best_sum = -1.0
    for order in orders:
        residual = [1.0] * Ksets
        w = [0.0] * U
        total = 0.0
        for e in order:
            js = by_elem[e]
            v = min(residual[j] for j in js)
            w[e] = v
            total += v
            for j in js:
                residual[j] -= v
        if total > best_sum:
            best_sum, weights = total, w

    weights.extend([0.0] * (40 - U))
    def make_table(start):
        table = [0.0] * 1024
        for x in range(1, 1024):
            b = x & -x
            table[x] = table[x ^ b] + weights[start + b.bit_length() - 1]
        return table
    t0 = make_table(0)
    t1 = make_table(10)
    t2 = make_table(20)
    t3 = make_table(30)

    def dual_sum(mask):
        return (t0[mask & 1023] + t1[(mask >> 10) & 1023] +
                t2[(mask >> 20) & 1023] + t3[(mask >> 30) & 1023])

    used = 0
    packed = 0
    for e in degree_order:
        if not (used & conflict[e]):
            used |= conflict[e]
            packed += 1
    root_lb = max((best_sum - 1e-9).__ceil__(),
                  (U + max_size - 1) // max_size, packed)
    if root_lb == best:
        return best, pos

    def feasible(limit):
        memo = {}

        def visit(uncovered, rem):
            if not uncovered:
                return True
            if rem <= 0 or uncovered.bit_count() > rem * max_size:
                return False
            if dual_sum(uncovered) > rem + 1e-9:
                return False
            old = memo.get(uncovered)
            if old is not None and old >= rem:
                return False
            memo[uncovered] = rem

            e = -1
            for q in degree_order:
                if uncovered >> q & 1:
                    e = q
                    break
            cand = by_elem[e]
            if rem == 1:
                return any((masks[j] & uncovered) == uncovered for j in cand)

            ranked = [(masks[j] & uncovered, j) for j in cand]
            ranked.sort(key=lambda item: -item[0].bit_count())
            gains = []
            for gain, j in ranked:
                if any((gain | prior) == prior for prior in gains):
                    continue
                gains.append(gain)
                if visit(uncovered & ~masks[j], rem - 1):
                    return True
            return False

        return visit(full, limit)

    while best > root_lb and feasible(best - 1):
        best -= 1
    return best, pos

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    T = data[0]
    pos = 1
    answers = []
    for _ in range(T):
        U, M = data[pos], data[pos + 1]
        pos += 2
        answer, pos = solve_case(U, M, data, pos)
        answers.append(str(answer))
    sys.stdout.write("\n".join(answers))

if __name__ == "__main__":
    main()
