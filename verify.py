"""Exact checks of residue-class representing detecting matrices. Python 3.10+, no packages or file writes."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import comb
from random import Random


def transpose(a):
    return tuple(zip(*a))


def matvec(a, x):
    return [sum(v * w for v, w in zip(row, x)) for row in a]


def kronecker(a, b):
    return tuple(tuple(u * v for u in row_a for v in row_b)
                 for row_a in a for row_b in b)


def hadamard(order):
    """Kronecker factors of orders 2 and 12. H12 is non-symmetric."""
    squares = {x * x % 11 for x in range(1, 11)}
    h12 = ((1,) * 12,) + tuple(
        (1,) + tuple(1 if (i - j) % 11 in squares else -1 for j in range(11))
        for i in range(11))
    h = ((1,),)
    for factor in (h12, ((1, 1), (1, -1))):
        while order % len(factor) == 0:
            h = kronecker(h, factor)
            order //= len(factor)
    assert order == 1
    for i, row in enumerate(h):
        assert matvec(h, row) == [len(h) * int(i == j) for j in range(len(h))]
    return h


def gray(v, k):
    if not k or k == v:
        return [(1 << k) - 1]
    return gray(v - 1, k) + [t | (1 << (v - 1)) for t in reversed(gray(v - 1, k - 1))]


def char(mask, x):
    return 1 - 2 * ((mask & x).bit_count() & 1)


@lru_cache(None)
def atoms(v, s, t, a, b, ternary=False):
    """An actual column function. The sentinel t = -1 asks for only s."""
    if ternary:
        sign = 1 if a >= 0 else -1
        if not b:
            patterns = [x for x in range(1 << v) if x & s == x]
            assert abs(a) <= len(patterns)
            keep = set(patterns[:abs(a)])
            return tuple(sign * char(s, x) if x & s in keep else 0
                         for x in range(1 << v))
        assert abs(a) == (1 << s.bit_count()) - 1 and b == -1
        return tuple(sign * char(s, x) if x & (s & t) else
                     (sign * char(s, x) - char(t, x)) // 2 for x in range(1 << v))
    if t == -1:
        assert not b
        patterns = [x for x in range(1 << v) if x & s == x
                    and char(s, x) == (1 if a >= 0 else -1)]
        assert abs(a) <= len(patterns)
        keep = set(patterns[:abs(a)])
        return tuple(int(x & s in keep) for x in range(1 << v))
    common = s & t
    assert s.bit_count() == t.bit_count() == common.bit_count() + 1
    assignments = [x for x in range(1 << v) if x & common == x]
    assert abs(a) + abs(b) <= len(assignments)
    keep_s = set(assignments[:abs(a)])
    keep_t = set(assignments[abs(a):abs(a) + abs(b)])
    return tuple(int((x & common in keep_s and a * char(s, x) > 0) or
                     (x & common in keep_t and b * char(t, x) > 0))
                 for x in range(1 << v))


def walsh(values):
    """Unnormalized Walsh transform, indexed by subsets as bit masks."""
    y = list(values)
    step = 1
    while step < len(y):
        for start in range(0, len(y), step * 2):
            for j in range(start, start + step):
                y[j], y[j + step] = y[j] + y[j + step], y[j] - y[j + step]
        step *= 2
    return y


def weights(d, q, length, alphabet):
    """Greedy weights with (weight, frequency index, atom multiplicity)."""
    radix = d * q * q
    modulus = radix ** (length // 2)
    threshold = 1
    result = []
    prior = 1
    for j in range(length):
        step = radix ** (j // 2) * (d * q if j % 2 else 1)
        for z in range(1, q + 1):
            w = z * step
            assert prior <= w <= max(2, d) * prior
            prior = w
            if w < threshold:
                continue
            assert w <= max(2, d) * threshold
            if alphabet * w > modulus:
                assert (alphabet * max(2, d)) ** (len(result) + 1) > modulus
                if d == 1:
                    assert alphabet ** (len(result) + 1) * (1 << length) >= modulus
                return result
            result.append((w, j, z))
            threshold = alphabet * w
    raise AssertionError("Missing rejection endpoint")


@dataclass
class Layer:
    k: int
    chain: list
    single: list
    chosen: list
    columns: list


def build(d, v, alphabet, h, ternary=False):
    """Emit raw Walsh columns and independently check all top and higher rows."""
    unit = 1 << v
    out = []
    for k in range(v, -1, -1):
        q = (1 << (k - 1 + int(ternary))) - 1 if k else 0
        sets = gray(v, k)
        assert len(sets) == len(set(sets)) == comb(v, k)
        assert all(t.bit_count() == k for t in sets)
        length = len(sets) // 2 * 2 if k >= 3 else 0
        selected, single = sets[:length], sets[length:]
        chosen = weights(d, q, length, alphabet) if length else []
        columns = []

        def add(s, t, left, right):
            raw = []
            for a, b in zip(left, right):
                part = atoms(v, s, t, a, b, ternary)
                assert all(-int(ternary) <= value <= 1 for value in part)
                spectrum = walsh(part)
                for freq, coefficient in enumerate(spectrum):
                    if freq.bit_count() >= k:
                        expected = a if freq == s else b if freq == t else 0
                        assert coefficient == expected * (unit >> k)
                raw.extend(part)
            assert len(raw) == d * unit
            columns.append(tuple(raw))

        zero = (0,) * d
        for j, s in enumerate(selected):
            matrix = h if j % 2 == 0 else transpose(h)
            t = selected[j + 1] if j + 1 < length else -1
            for col in range(d):
                add(s, t, [q * row[col] for row in matrix],
                    [-int(row == col and t != -1) for row in range(d)])
        for ell in range(d):
            for _, j, z in chosen:
                target = h[ell] if j % 2 else [int(i == ell) for i in range(d)]
                add(selected[j], -1, [z * u for u in target], zero)
        for s in single:
            for ell in range(d):
                add(s, -1, [int(i == ell) for i in range(d)], zero)
        assert len(columns) == d * (len(sets) + len(chosen))
        out.append(Layer(k, selected, single, chosen, columns))
    return out


def exact(value, divisor):
    quotient, remainder = divmod(value, divisor)
    assert not remainder
    return quotient


def decode(y, d, v, alphabet, h, layers, ternary=False):
    """Use only the unmodified observations and the public construction."""
    unit = 1 << v
    residual = list(y)
    recovered = []
    for layer in layers:
        k = layer.k
        spectrum = [walsh(residual[i * unit:(i + 1) * unit]) for i in range(d)]

        def read(s):
            return [exact(row[s], unit >> k) for row in spectrum]

        blocks = [read(s) for s in layer.chain]
        extras = []
        main = []
        if blocks:
            q = (1 << (k - 1 + int(ternary))) - 1
            radix = d * q * q
            modulus = radix ** (len(blocks) // 2)
            totals = [0] * d
            for j, row in enumerate(blocks):
                term = [q * z for z in matvec(h, row)] if j % 2 else row
                for ell in range(d):
                    totals[ell] += radix ** (j // 2) * term[ell]
            for ell in range(d):
                rest = totals[ell] % modulus
                digits = []
                for w, j, z in reversed(layer.chosen):
                    value, rest = divmod(rest, w)
                    assert 0 <= value < alphabet
                    digits.append(value)
                    for i in range(d):
                        scale = h[ell][i] if j % 2 else int(i == ell)
                        blocks[j][i] -= z * scale * value
                assert rest == 0
                extras.extend(reversed(digits))
            previous = [0] * d
            for j, row in enumerate(blocks):
                rhs = [u + x for u, x in zip(row, previous)]
                transposed = h if j % 2 else transpose(h)
                previous = [exact(z, d * q) for z in matvec(transposed, rhs)]
                main.extend(previous)
        current = main + extras + [value for s in layer.single for value in read(s)]
        assert len(current) == len(layer.columns)
        # The nested construction gives the ternary inner matrix unrestricted signed principal inputs.
        if not ternary:
            assert all(0 <= value < alphabet for value in current)
        for col, value in zip(layer.columns, current):
            for i, bit in enumerate(col):
                if bit:
                    residual[i] -= bit * value
        recovered.extend(current)
    assert not any(residual)
    return recovered


def run_case(d, v, alphabet, rng):
    h = hadamard(d)
    layers = build(d, v, alphabet, h)
    columns = [col for layer in layers for col in layer.columns]
    rows = transpose(columns)
    m = d << v
    n = len(columns)
    assert n == m + d * sum(len(layer.chosen) for layer in layers)
    count = 0

    def check(x):
        nonlocal count
        y = matvec(rows, x)
        assert decode(y, d, v, alphabet, h, layers) == x
        count += 1

    check([0] * n)
    check([alphabet - 1] * n)
    check([(alphabet - 1) * (i % 2) for i in range(n)])
    for _ in range(7):
        check([rng.randrange(alphabet) for _ in range(n)])
    if n <= 10:
        for x in product(range(alphabet), repeat=n):
            check(list(x))
    if d == 1 and v == 4 and alphabet == 3:
        chain = next(layer for layer in layers if layer.chain)
        assert [w for w, _, _ in chain.chosen] == [1, 3, 9, 27]
        offset = sum(len(layer.columns) for layer in layers if layer.k > chain.k)
        offset += len(chain.chain)
        for digits in product(range(3), repeat=4):
            x = [2] * n
            x[offset:offset + 4] = digits
            check(x)
    print(f"d={d:2d} v={v} D={alphabet} rows={m:3d} cols={n:4d} inputs={count}")
    return count


def paired_weights(q, length, alphabet):
    """Accepted weights and the two adjacent signed coefficients."""
    modulus = q ** length
    w, j, a, b = 1, 0, 1, 0
    while alphabet * w <= modulus:
        yield w, j, a, b
        n = alphabet * w
        if n == modulus:
            break
        j = 0
        while q**(j + 1) <= n:
            j += 1
        power = q**j
        if j == 0 or 2 * n > q * power:
            a, b = (n + power - 1) // power, 0
        else:
            unit = power // q
            z = (n + unit - 1) // unit
            a = (z + q // 2) // q
            b = z - a * q
        assert a + abs(b) <= q
        w = a * power + b * (power // q)
        assert q * n <= q * w <= (q + 2) * n


def check_two_frequencies():
    """Realize each accepted weight on the adjacent pair itself."""
    trials = pairs = 0
    for v in (4, 5, 6, 7, 8):
        for k in range(3, v):
            masks = gray(v, k)
            length = len(masks) // 2 * 2
            q = (1 << (k - 1)) - 1
            modulus = q ** length
            for alphabet in (2, 3, 5, 11, q, q + 1, 2**v, modulus, modulus + 1):
                previous_sum = 0
                for w, j, a, b in paired_weights(q, length, alphabet):
                    assert (alphabet - 1) * previous_sum < w
                    previous_sum += w
                    s = masks[j]
                    t = masks[j - 1] if b else -1
                    spectrum = walsh(atoms(v, s, t, a, b))
                    observed = [exact(spectrum[mask], 1 << (v - k)) for mask in masks]
                    assert sum(x * q**i for i, x in enumerate(observed)) == w
                    pairs += bool(b)
                assert (alphabet - 1) * previous_sum < modulus
                trials += 1
    assert pairs > 0
    print(f"PASS scalar chains={trials} nonzero_companion_terms={pairs}")


def nested_test(e, outer_v, k, alphabet, bundle, rng):
    """One nontrivial outer chain, all remaining frequencies as singleton columns."""
    inner_v = 4
    d = e << inner_v
    tags = hadamard(e)
    inner_alphabet = alphabet ** bundle
    inner = build(e, inner_v, inner_alphabet, tags, ternary=True)
    extra_ids = []
    internal = []
    for layer in inner:
        start = len(internal) + e * len(layer.chain)
        extra_ids.extend(range(start, start + e * len(layer.chosen)))
        internal.extend(layer.columns)
    main_ids = [i for i in range(len(internal)) if i not in extra_ids]
    h = [internal[i] for i in main_ids]  # columns, not rows
    extra = [internal[i] for i in extra_ids]
    assert len(h) == d and extra and any(-1 in col for col in h)
    q = (1 << (k - 1)) - 1
    assert inner_alphabet <= q
    sets = gray(outer_v, k)
    size = (len(sets) // 2) * 2
    chain = sets[:size]
    selected = list(paired_weights(q, size, alphabet))
    unit = 1 << outer_v
    m = d * unit

    def column(j, vector, a, b):
        t = chain[j - 1] if b else -1
        col = tuple(bit for sign in vector for bit in
                    atoms(outer_v, chain[j], t, a * sign, b * sign))
        assert len(col) == m and set(col) <= {0, 1}
        return col

    base = []
    for j in range(size):
        for vector in h:
            if j + 1 < size:
                base.append(column(j + 1, vector, -1, q))
            else:
                base.append(column(j, vector, q, 0))
    bundled = [column(j, vector, alphabet ** i, 0) for j in range(size)
               for vector in extra for i in range(bundle)]
    across = [column(j, vector, a, b) for vector in h for _, j, a, b in selected]
    singles = [(s, label) for s in range(unit) if s not in chain for label in range(d)]
    single_cols = [tuple(0 if i != label else int(x & s == 0)
                         for i in range(d) for x in range(unit))
                   for s, label in singles]
    all_columns = base + single_cols + bundled + across
    assert len(base) + len(single_cols) == m

    def solve(y):
        rem = list(y)
        plain = {}

        def subtract(cols, vals):
            assert len(cols) == len(vals)
            for col, z in zip(cols, vals):
                for pos, bit in enumerate(col):
                    if bit:
                        rem[pos] -= z

        def single_step(grade):
            spectrum = [walsh(rem[i * unit:(i + 1) * unit]) for i in range(d)]
            for entry, col in zip(singles, single_cols):
                s, i = entry
                if s.bit_count() == grade:
                    plain[entry] = exact(spectrum[i][s], unit >> grade)
                    subtract([col], [plain[entry]])

        for grade in range(outer_v, k - 1, -1):
            single_step(grade)
        spectrum = [walsh(rem[i * unit:(i + 1) * unit]) for i in range(d)]
        separated, digits = [], []
        for mask in chain:
            row = [exact(spec[mask], unit >> k) for spec in spectrum]
            z = decode(row, e, inner_v, inner_alphabet, tags, inner, ternary=True)
            separated.append([z[i] for i in main_ids])
            for i in extra_ids:
                digits.extend((z[i] // alphabet**j) % alphabet for j in range(bundle))
        mixed = []
        for label in range(d):
            rest = sum(row[label] * q**j for j, row in enumerate(separated)) % q**size
            batch = []
            for weight, j, a, b in reversed(selected):
                value, rest = divmod(rest, weight)
                assert 0 <= value < alphabet
                batch.append(value)
                separated[j][label] -= value * a
                if b:
                    separated[j - 1][label] -= value * b
            assert rest == 0
            mixed.extend(reversed(batch))
        primary = []
        previous = [0] * d
        for row in separated:
            previous = [exact(a + b, q) for a, b in zip(row, previous)]
            primary.extend(previous)
        subtract(base + bundled + across, primary + digits + mixed)
        for grade in range(k - 1, -1, -1):
            single_step(grade)
        assert not any(rem)
        return primary + [plain[item] for item in singles] + digits + mixed

    rows = transpose(all_columns)
    n = len(all_columns)
    for trial in range(6):
        x = [alphabet - 1] * n if not trial else [rng.randrange(alphabet) for _ in range(n)]
        if trial >= 3:
            x[:m] = [rng.randrange(-100, 101) for _ in range(m)]
        assert solve(matvec(rows, x)) == x
    print(f"PASS nested d={d} D={alphabet} T={inner_alphabet} matrix={m}x{n} "
          f"inner_extras={len(extra)} inputs=6")


def main():
    assert __debug__, "Assertions must be enabled"
    rng = Random(0xC011A72)
    cases = [(1, 3, 2), (1, 4, 3), (1, 4, 81), (1, 4, 82),
             (1, 5, 5), (1, 6, 64), (1, 7, 127), (1, 7, (1 << 37) + 1),
             (2, 5, 2), (4, 5, 17), (12, 4, 5), (12, 5, 383), (12, 5, 1 << 74)]
    total = sum(run_case(*case, rng) for case in cases)
    # Without the rejection D*w > N, retaining the D=81 matrix at D=82
    # collides even before taking a Walsh transform or reducing modulo N.
    old = build(1, 4, 81, hadamard(1))
    rows = transpose([col for layer in old for col in layer.columns])
    delta = [0, -27, -9, -3, -1, 81, -25, -21, -36, 15, 4, 20, -3, -8, 0, -26, 39]
    assert len(delta) == len(rows[0]) and max(map(abs, delta)) == 81
    plus = [max(0, t) for t in delta]
    minus = [max(0, -t) for t in delta]
    assert plus != minus and matvec(rows, plus) == matvec(rows, minus)
    print("PASS negative control: D=81 matrix collides at D=82")
    trials = 0
    for d, k, length in product((1, 2, 4, 12), range(3, 9), (2, 4, 8, 18)):
        q = (1 << (k - 1)) - 1
        modulus = (d * q * q) ** (length // 2)
        for alphabet in (2, 3, q, q + 1, d * q, modulus - 1, modulus, modulus + 1):
            chosen = weights(d, q, length, alphabet)
            w = [t[0] for t in chosen]
            assert (alphabet - 1) * sum(w) < modulus
            assert all(b >= alphabet * a for a, b in zip(w, w[1:]))
            assert bool(chosen) == (alphabet <= modulus)
            trials += 1
    print(f"PASS cases={len(cases)} raw_inputs={total} weight_trials={trials}")
    check_two_frequencies()
    nested_test(1, 5, 4, 2, 2, rng)
    nested_test(2, 4, 3, 3, 1, rng)
    nested_test(1, 6, 5, 3, 2, rng)


if __name__ == "__main__":
    main()
