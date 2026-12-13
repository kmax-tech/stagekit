"""Bradley-Terry log-strengths from pairwise choices, order-corrected.

Refactored from fallacy-detection ``src/stages/derive/bt_score.py``
(``bradley_terry``, ``fold_votes``), itself a port of the lab's
57-szenario-turnier ``lib/bt.py``; the fit is the MM algorithm of Hunter
2004, "MM algorithms for generalized Bradley-Terry models", Annals of
Statistics 32(1). Pure functions: no model, no file.

The chain: ``fold_orders`` turns the rows of ``pairwise_choice`` into one
preference per pair (the share of calls choosing the first option, averaged
over the two orders, so a position preference cancels); ``bradley_terry``
fits log-strengths to the resulting win masses; ``strengths_by_group`` does
both per group of rows.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence

#: (group values, first option, second option)
PairKey = tuple[tuple, str, str]


def bradley_terry(
    options: Sequence[str], wins: Mapping[tuple[str, str], float], *, iters: int, prior: float,
) -> dict[str, float]:
    """Log-strength per option, normalised to sum 0, by ITERS MM steps.

    Args:
        options: The options compared, each once.
        wins: ``wins[(i, j)]``: the (graded) win mass of option i over j.
        iters: MM iterations; a fixed count, as in the source, not a
            convergence test.
        prior: Pseudo-ties added to every ordered pair. Without them an
            option that wins (or loses) every comparison diverges (complete
            separation); 0 adds none.

    Raises:
        ValueError: Options repeat, a win names an option not in OPTIONS,
            or ITERS < 1 or PRIOR < 0.
    """
    if len(set(options)) != len(options):
        raise ValueError(f"options repeat: {sorted(options)}")
    unknown = sorted({o for pair in wins for o in pair} - set(options))
    if unknown:
        raise ValueError(f"wins name options not compared: {unknown}")
    if iters < 1 or prior < 0:
        raise ValueError(f"iters must be >= 1 and prior >= 0, got iters={iters}, prior={prior}")
    mass = {(i, j): wins.get((i, j), 0.0) + prior for i in options for j in options if i != j}
    s = dict.fromkeys(options, 1.0)
    n = len(options)
    for _ in range(iters):
        new = {}
        for i in options:
            num = sum(mass[(i, j)] for j in options if j != i)
            den = sum((mass[(i, j)] + mass[(j, i)]) / (s[i] + s[j]) for j in options if j != i)
            new[i] = num / den if den > 0 else s[i]
        norm = math.exp(sum(math.log(max(x, 1e-12)) for x in new.values()) / n)
        s = {i: x / norm for i, x in new.items()}
    return {i: math.log(max(x, 1e-12)) for i, x in s.items()}


def fold_orders(rows: Iterable[Mapping], *, group_by: Sequence[str]) -> tuple[dict[PairKey, float], list[PairKey]]:
    """One preference per pair: the share of readable calls choosing the first option, averaged over both orders.

    ROWS are ``pairwise_choice`` rows plus the GROUP_BY fields. Two kinds of
    "first": the fields ``first`` and ``second`` hold the two options' ids
    (``c1``, ``n1``); ``chosen`` holds the literal ``"first"`` or
    ``"second"``, naming which of those two fields the answer picked. ``pref = (P(first | lr) +
    P(first | rl)) / 2``; a slot preference — A chosen whatever stands
    there — gives 0.5. A pair counts only when both orders have at least
    one readable call (``chosen`` not None): a one-order share is not
    position-corrected.

    Returns:
        (preferences by (group values, first, second), the pairs dropped for
        a missing order, sorted) — the caller reports the dropped ones.

    Raises:
        ValueError: A row's ``chosen`` is neither "first", "second" nor None,
            e.g. "tie" from a prompt with a third answer: the fold has no
            rule for it, and counting it as "second" would be a loss of the
            first option nobody answered.
    """
    shares: dict[PairKey, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    seen: set[PairKey] = set()
    for row in rows:
        key = (tuple(row[f] for f in group_by), row["first"], row["second"])
        seen.add(key)
        if row["chosen"] is None:
            continue
        if row["chosen"] not in ("first", "second"):
            raise ValueError(
                f"row {row.get('id', key)!r}: chosen is {row['chosen']!r}, not 'first' or 'second' — "
                f"the fold over both orders has no rule for a third answer")
        shares[key][row["order"]].append(row["chosen"] == "first")
    prefs: dict[PairKey, float] = {}
    for key, by_order in shares.items():
        if set(by_order) == {"lr", "rl"}:
            prefs[key] = sum(sum(v) / len(v) for v in by_order.values()) / 2
    return prefs, sorted(seen - set(prefs), key=repr)


def strengths_by_group(
    rows: Iterable[Mapping], *, group_by: Sequence[str], iters: int, prior: float,
) -> tuple[list[dict], list[PairKey]]:
    """Bradley-Terry log-strengths per group of ROWS (``fold_orders``, then ``bradley_terry``).

    Returns:
        (one row per group and option — the GROUP_BY fields, ``option``,
        ``log_strength``, ``n_pairs`` (folded pairs the option is in) —,
        the pairs dropped for a missing order).
    """
    prefs, dropped = fold_orders(rows, group_by=group_by)
    by_group: dict[tuple, dict[tuple[str, str], float]] = defaultdict(dict)
    for (group, first, second), pref in prefs.items():
        wins = by_group[group]
        wins[(first, second)] = wins.get((first, second), 0.0) + pref
        wins[(second, first)] = wins.get((second, first), 0.0) + 1 - pref
    out = []
    for group, wins in sorted(by_group.items(), key=repr):
        options = sorted({o for pair in wins for o in pair}, key=repr)
        n_pairs = {o: sum(o in (f, s) for (g, f, s) in prefs if g == group) for o in options}
        for option, strength in bradley_terry(options, wins, iters=iters, prior=prior).items():
            out.append({**dict(zip(group_by, group, strict=True)), "option": option,
                        "log_strength": strength, "n_pairs": n_pairs[option]})
    return out, dropped
