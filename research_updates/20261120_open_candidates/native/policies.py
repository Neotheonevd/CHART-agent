from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations

GATES = ("never", "both_refuted", "one_refuted", "no_supported", "always")

def allow_outside(gate, statuses):
    """Missing candidates are absent. Missing evidence for a real candidate is unknown."""
    if not all(s in ("supported", "refuted", "unknown") for s in statuses):
        raise ValueError("Unrecognized evidence status")
    if gate == "never":
        return False
    if gate == "both_refuted":
        return all(s == "refuted" for s in statuses)
    if gate == "one_refuted":
        return not statuses or "refuted" in statuses
    if gate == "no_supported":
        return "supported" not in statuses
    if gate == "always":
        return True
    raise ValueError(gate)


class Investigator:
    def __init__(self, worlds, faults, probes, manual):
        self.training = tuple((active, readings) for (_, active), readings in worlds.items())
        self.faults, self.probes, self.manual = faults, probes, manual
        self.first_ids = {f: probes.index(manual[f][0]) for f in faults}
        # Each training fold owns its cache. The first observation fixes the second query.
        self.follow = lru_cache(maxsize=256)(self._follow)
        self.infer = lru_cache(maxsize=2048)(self._infer)

    def _follow(self, first, receipt):
        compatible = [(active, values) for active, values in self.training if values[first] == receipt]
        def separation(query):
            by_result = defaultdict(Counter)
            for active, values in compatible:
                by_result[values[query]][active] += 1
            return sum(max(n.values()) for n in by_result.values())
        return max((q for q in range(len(self.probes)) if q != first), key=separation)

    def _infer(self, first, first_value, second, second_value):
        matches = [active for active, values in self.training
                   if values[first] == first_value and values[second] == second_value]
        counts = Counter(f for active in matches for f in active)
        statuses = {}
        for fault in self.faults:
            if matches and counts[fault] == len(matches):
                statuses[fault] = "supported"
            elif matches and counts[fault] == 0:
                statuses[fault] = "refuted"
            else:
                statuses[fault] = "unknown"
        return counts, statuses, len(matches)

    def inspect(self, pair, readings, manual_second=False):
        first = self.first_ids[pair[0]]
        second = self.first_ids[pair[1]] if manual_second else self.follow(first, readings[first])
        # If both handbook questions use exactly the same tool, one observed return suffices.
        counts, statuses, compatible = self.infer(first, readings[first], second, readings[second])
        return (first, second), counts, statuses, compatible

    def order(self, pair, counts, statuses, gate):
        available = list(pair)
        if allow_outside(gate, [statuses[f] for f in pair]):
            available.extend(f for f in self.faults if f not in pair and statuses[f] == "supported")
        return tuple(sorted(available, key=lambda f: -counts[f])[:2])


class Handbook:
    def __init__(self, faults, probes, manual):
        self.faults, self.probes, self.manual = faults, probes, manual
        self.possible = tuple(combinations(faults, 1)) + tuple(combinations(faults, 2))
        self.fields = {q: tuple(f for f in faults if manual[f][0] == q) for q in probes}

    def expected(self, active, query):
        return tuple(f in active for f in self.fields[query])

    def observed(self, readings, query):
        text = readings[query].lower()
        return tuple((self.manual[f][1] in text) == self.manual[f][2] for f in self.fields[query])

    @lru_cache(maxsize=512)
    def best(self, possible, available, depth):
        def distinguish(query):
            groups = defaultdict(list)
            for active in possible:
                groups[self.expected(active, query)].append(active)
            if depth == 1:
                return len(groups)
            remaining = tuple(q for q in available if q != query)
            return sum(self.best(tuple(g), remaining, depth - 1)[1] for g in groups.values())
        return max(((q, distinguish(q)) for q in available), key=lambda x: x[1])

    def choose(self, pair, reads, initial, second=None):
        possible = self.possible
        queries = []
        for q in (initial, second):
            if q is None:
                available = tuple(p for p in self.probes if p not in queries)
                q = self.best(possible, available, 2 - len(queries))[0]
            observed = self.observed(reads, q)
            possible = tuple(active for active in possible if self.expected(active, q) == observed)
            queries.append(q)
        counts = Counter(f for subset in possible for f in subset)
        priority = list(pair) + [f for f in self.faults if f not in pair]
        if not possible:
            direct = {f: v for q in queries for f, v in zip(self.fields[q], self.observed(reads, q))}
            counts = {f: 2 if direct.get(f) else 0 if f in direct else 1 for f in self.faults}
        order = tuple(sorted(priority, key=lambda f: -counts[f])[:2])
        return order, queries

