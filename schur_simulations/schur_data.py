"""Exact split Schur data for the physical query-first IP:OF convention.

No numerical representation matrices or recoupling rotations are needed.  The
labels index a real basis adapted to S_k x S_ell, with all Littlewood--Richardson
copies retained.  Each right-hand matrix unit is identified with its real
left-hand counterpart by I -> O and P -> F.

Only the Python standard library is required.  Dimensions, multiplicities and
analytical bounds are computed exactly.  The intended applications are modest
finite-size SDPs; the number of split labels is f^lambda and can grow rapidly.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import json
from math import comb, factorial
from pathlib import Path
from typing import Mapping, Optional, Sequence


Partition = tuple[int, ...]
GroupKey = tuple[Partition, Partition, int, int]


def canonical(shape: Sequence[int]) -> Partition:
    """Validate a partition, removing trailing zero rows only."""
    values = tuple(shape)
    if any(isinstance(x, bool) or not isinstance(x, int) for x in values):
        raise TypeError("Partition entries must be integers.")
    while values and values[-1] == 0:
        values = values[:-1]
    if any(x <= 0 for x in values) or any(a < b for a, b in zip(values, values[1:])):
        raise ValueError(f"Not a partition: {shape!r}")
    return values


def _integer(value: int, name: str, minimum: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _parameters(d: int, k: int, ell: int) -> None:
    _integer(d, "d", 2)
    _integer(k, "k", 1)
    _integer(ell, "ell", 1)


@lru_cache(maxsize=None)
def _partitions(n: int, max_rows: int, max_part: int) -> tuple[Partition, ...]:
    if n == 0:
        return ((),)
    if max_rows == 0:
        return ()
    result: list[Partition] = []
    for first in range(min(n, max_part), 0, -1):
        for tail in _partitions(n - first, max_rows - 1, first):
            result.append((first,) + tail)
    return tuple(result)


def partitions(n: int, max_rows: Optional[int] = None) -> tuple[Partition, ...]:
    """Partitions in descending lexicographic order, optionally height-limited."""
    _integer(n, "n", 0)
    if max_rows is None:
        max_rows = n
    _integer(max_rows, "max_rows", 0)
    return _partitions(n, max_rows, n)


def is_subpartition(mu: Partition, lam: Partition) -> bool:
    mu, lam = canonical(mu), canonical(lam)
    return len(mu) <= len(lam) and all(x <= lam[i] for i, x in enumerate(mu))


@lru_cache(maxsize=None)
def specht_dimension(shape: Partition) -> int:
    """f^lambda by the integral hook-length formula."""
    shape = canonical(shape)
    hooks = 1
    for r, width in enumerate(shape):
        for c in range(width):
            hooks *= width - c + sum(other > c for other in shape[r + 1:])
    value = Fraction(factorial(sum(shape)), hooks)
    if value.denominator != 1:
        raise ArithmeticError(f"Nonintegral Specht dimension: {shape}, {value}")
    return value.numerator


@lru_cache(maxsize=None)
def unitary_dimension(shape: Partition, d: int) -> int:
    """m_lambda^(d) by hook-content; zero for a diagram taller than d."""
    _integer(d, "d", 1)
    shape = canonical(shape)
    if len(shape) > d:
        return 0
    value = Fraction(1)
    for r, width in enumerate(shape):
        for c in range(width):
            hook = width - c + sum(other > c for other in shape[r + 1:])
            value *= Fraction(d + c - r, hook)
    if value.denominator != 1:
        raise ArithmeticError(f"Nonintegral U(d) dimension: {shape}, d={d}, {value}")
    return value.numerator


# Short aliases used in formulas, retaining explicit public names above.
specht_dim = specht_dimension
u_dim = unitary_dimension
weyl_dim = unitary_dimension


@lru_cache(maxsize=None)
def _lr_coefficient(alpha: Partition, beta: Partition, lam: Partition) -> int:
    """Count LR tableaux of lam/alpha with content beta.

    Read rows right-to-left, from the top row downward.  During backtracking,
    enforce weak rows, strict columns, and the lattice-word prefix condition.
    No floating-point arithmetic or numerical rank determination is involved.
    """
    if sum(alpha) + sum(beta) != sum(lam):
        return 0
    if not is_subpartition(alpha, lam):
        return 0
    if not beta:
        return int(alpha == lam)
    inner = alpha + (0,) * (len(lam) - len(alpha))
    cells = tuple((r, c) for r, width in enumerate(lam)
                  for c in range(width - 1, inner[r] - 1, -1))
    if len(cells) != sum(beta):
        return 0
    filling: dict[tuple[int, int], int] = {}
    counts = [0] * len(beta)

    def visit(index: int) -> int:
        if index == len(cells):
            return int(tuple(counts) == beta)
        r, c = cells[index]
        low = filling.get((r - 1, c), 0) + 1
        high = filling.get((r, c + 1), len(beta))
        total = 0
        for symbol in range(low, high + 1):
            j = symbol - 1
            if counts[j] >= beta[j]:
                continue
            if j > 0 and counts[j] + 1 > counts[j - 1]:
                continue
            counts[j] += 1
            filling[(r, c)] = symbol
            total += visit(index + 1)
            counts[j] -= 1
            del filling[(r, c)]
        return total

    return visit(0)


def lr_coefficient(alpha: Partition, beta: Partition, lam: Partition) -> int:
    """Exact c_{alpha,beta}^lambda, including multiplicities greater than one."""
    alpha, beta, lam = canonical(alpha), canonical(beta), canonical(lam)
    # Commutativity reduces the number of skew boxes enumerated.  A fixed
    # tie-break also shares cache entries between swapped arguments.
    if (sum(alpha), alpha) < (sum(beta), beta):
        alpha, beta = beta, alpha
    return _lr_coefficient(alpha, beta, lam)


@dataclass(frozen=True)
class SplitLabel:
    alpha: Partition
    u: int
    beta: Partition
    a: int
    r: int

    def to_dict(self) -> dict:
        return {"alpha": list(self.alpha), "u": self.u,
                "beta": list(self.beta), "a": self.a, "r": self.r}


@dataclass(frozen=True)
class Sector:
    lam: Partition
    m: int
    f: int
    labels: tuple[SplitLabel, ...]
    # Each tuple contains all u in increasing order for fixed alpha,beta,a,r.
    groups: Mapping[GroupKey, tuple[int, ...]]


@dataclass(frozen=True)
class SchurData:
    d: int
    k: int
    ell: int
    N: int
    sectors: Mapping[Partition, Sector]
    query_shapes: tuple[Partition, ...]
    target_shapes: tuple[Partition, ...]
    m_query: Mapping[Partition, int]
    m_target: Mapping[Partition, int]
    f_query: Mapping[Partition, int]
    f_target: Mapping[Partition, int]

    @property
    def sector_shapes(self) -> tuple[Partition, ...]:
        return tuple(self.sectors)

    def to_dict(self) -> dict:
        return label_manifest(self)


def build_schur_data(d: int, k: int, ell: int, *,
                     max_sector_dimension: Optional[int] = None) -> SchurData:
    """Build exact split labels and partial-trace groups.

    Ordering is alpha, beta, r, a, u, with partitions descending
    lexicographically and all indices zero-based.  The explicit optional cap
    is checked before allocating labels.  No LR copies are discarded.
    """
    _parameters(d, k, ell)
    if max_sector_dimension is not None:
        _integer(max_sector_dimension, "max_sector_dimension", 1)
    query_shapes, target_shapes = partitions(k, d), partitions(ell, d)
    m_query = {a: unitary_dimension(a, d) for a in query_shapes}
    m_target = {b: unitary_dimension(b, d) for b in target_shapes}
    f_query = {a: specht_dimension(a) for a in query_shapes}
    f_target = {b: specht_dimension(b) for b in target_shapes}
    sectors: dict[Partition, Sector] = {}
    for lam in partitions(k + ell, d):
        f = specht_dimension(lam)
        if max_sector_dimension is not None and f > max_sector_dimension:
            raise ValueError(f"Sector {lam} has f={f}, above cap {max_sector_dimension}.")
        labels: list[SplitLabel] = []
        groups: dict[GroupKey, tuple[int, ...]] = {}
        for alpha in query_shapes:
            for beta in target_shapes:
                multiplicity = lr_coefficient(alpha, beta, lam)
                for r in range(multiplicity):
                    for a in range(f_target[beta]):
                        start = len(labels)
                        for u in range(f_query[alpha]):
                            labels.append(SplitLabel(alpha, u, beta, a, r))
                        groups[(alpha, beta, a, r)] = tuple(range(start, len(labels)))
        if len(labels) != f:
            raise ArithmeticError(
                f"Restriction dimension failed for {lam}: {len(labels)} != {f}.")
        sectors[lam] = Sector(lam, unitary_dimension(lam, d), f,
                              tuple(labels), groups)
    return SchurData(d, k, ell, k + ell, sectors, query_shapes, target_shapes,
                     m_query, m_target, f_query, f_target)


def label_manifest(data: SchurData) -> dict:
    """JSON-safe, deterministic convention/dimension/label manifest.

    LR copy indices specify an arbitrary fixed real orthonormal basis.  No
    explicit physical Clebsch--Gordan matrices are claimed by this manifest.
    All reduced trace maps and objective coefficients are independent of that
    choice provided the two physical copies are paired consistently.
    """
    return {
        "schema": "split-schur-ip-of-v1",
        "parameters": {"d": data.d, "k": data.k, "ell": data.ell, "N": data.N},
        "tensor_order": "IP:OF",
        "basis": "paired real S_k x S_ell split matrix units",
        "index_base": 0,
        "label_order": ["alpha", "beta", "r", "a", "u"],
        "partition_order": "descending lexicographic",
        "lr_copy_basis": "arbitrary fixed real orthonormal; paired on both sides",
        "query_sectors": [{"shape": list(a), "m": data.m_query[a],
                            "f": data.f_query[a]} for a in data.query_shapes],
        "target_sectors": [{"shape": list(b), "m": data.m_target[b],
                             "f": data.f_target[b]} for b in data.target_shapes],
        "sectors": [
            {"shape": list(lam), "m": sector.m, "f": sector.f,
             "labels": [label.to_dict() for label in sector.labels],
             "trace_F_groups": [
                 {"alpha": list(alpha), "beta": list(beta), "a": a, "r": r,
                  "indices": list(indices)}
                 for (alpha, beta, a, r), indices in sector.groups.items()]}
            for lam, sector in data.sectors.items()],
    }


def write_label_manifest(data: SchurData, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(label_manifest(data), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def antisymmetric_fidelity_bound(d: int, k: int, ell: int) -> Optional[Fraction]:
    """Exact column-subcomb contribution; unavailable when k+ell>d."""
    _parameters(d, k, ell)
    if k + ell > d:
        return None
    return Fraction(comb(d, ell) * comb(d, k), d ** (2 * ell) * comb(d, k + ell))


def antisymmetric_completed_fidelity(d: int, k: int, ell: int) -> Optional[Fraction]:
    """Full fidelity of the note's specified maximally mixed completion."""
    bound = antisymmetric_fidelity_bound(d, k, ell)
    if bound is None:
        return None
    return bound + Fraction(d ** ell - comb(d, ell), d ** (3 * ell))


def sector_complement_data(d: int, k: int, ell: int,
                           s: Optional[int] = None) -> dict:
    """Exact sector weight, branch score and mixed completed fidelity.

    ``s`` defaults to floor((k+ell)/d), and may be any smaller nonnegative
    integer.  Empty allowed support means replacement only: q=None rather
    than a fictitious negative-query circuit.  ``formal_q`` always equals
    d*s-ell, so that this edge case is fully explicit in exported results.
    """
    _parameters(d, k, ell)
    if s is None:
        s = (k + ell) // d
    _integer(s, "s", 0)
    if d * s - ell > k:
        raise ValueError("Chosen sector-complement core requires more than k queries.")
    allowed = tuple(b for b in partitions(ell, d) if b[0] <= s)
    allowed_dimension = sum(unitary_dimension(b, d) * specht_dimension(b) for b in allowed)
    D = d ** ell
    p = Fraction(allowed_dimension, D)
    q = d * s - ell if allowed else None
    return {"s": s, "q": q, "formal_q": d * s - ell,
            "unused_queries": k - q if q is not None else k,
            "core_exists": bool(allowed), "allowed_shapes": allowed,
            "allowed_dimension": allowed_dimension, "p": p,
            "branch_fidelity": p * p,
            "completed_mixed_fidelity": p * p + (1 - p) / (D * D)}


def wrapped_shape(N: int, d: int) -> Partition:
    """Balanced size-N diagram (a+1)^b a^(d-b), omitting zero rows."""
    _integer(N, "N", 0)
    _integer(d, "d", 1)
    a, b = divmod(N, d)
    return (a + 1,) * b + ((a,) * (d - b) if a else ())


@lru_cache(maxsize=None)
def skew_path_count(lam: Partition, mu: Partition) -> int:
    """f^(lam/mu): standard skew-tableau count, with OUTER shape first.

    This argument order intentionally follows the notation lambda/mu and
    differs from the old scripts' (inner, outer, d) helper.
    """
    lam, mu = canonical(lam), canonical(mu)
    if not is_subpartition(mu, lam):
        return 0
    if lam == mu:
        return 1
    result = 0
    for r, width in enumerate(lam):
        if r + 1 < len(lam) and width <= lam[r + 1]:
            continue
        if width <= (mu[r] if r < len(mu) else 0):
            continue
        smaller = list(lam)
        smaller[r] -= 1
        result += skew_path_count(canonical(smaller), mu)
    return result


def scalar_path_bound(d: int, k: int, ell: int) -> tuple[Fraction, tuple[Partition, ...]]:
    """Return (exact C_path, all maximizing diagrams in canonical order).

    C_path=max_lambda sum_alpha f^(lambda/alpha)m_alpha/(d^ell m_lambda).
    This independently proved upper bound is not an SDP optimum.  It is not
    artificially clipped to one; min(1,C_path) is also a valid upper bound.
    """
    _parameters(d, k, ell)
    queries = partitions(k, d)
    dimensions = {a: unitary_dimension(a, d) for a in queries}
    best = Fraction(-1)
    maximizers: list[Partition] = []
    for lam in partitions(k + ell, d):
        numerator = sum(skew_path_count(lam, a) * dimensions[a] for a in queries)
        value = Fraction(numerator, d ** ell * unitary_dimension(lam, d))
        if value > best:
            best, maximizers = value, [lam]
        elif value == best:
            maximizers.append(lam)
    return best, tuple(maximizers)
