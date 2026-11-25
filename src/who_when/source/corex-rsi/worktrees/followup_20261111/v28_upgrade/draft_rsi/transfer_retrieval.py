"""Rank an actor's recorded operations from its action and the paired response."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import log
import re

from . import action_transfers as transfer
from .responsibility_location import STOP


ARMS = ("calibrated", "fixed_agreement", "owned_only", "control")
WORD = re.compile(r"[^\W_]+(?:[.'-][^\W_]+)*", re.UNICODE)
IGNORED = STOP | set("agent expert orchestrator assistant websurfer filesurfer terminal computer analyst python".split())


def words(text):
    tokens = [m.group().casefold() for m in WORD.finditer(text)]
    # Bound very long webpages and terminal dumps equally on both sides.
    if len(tokens) > 900:
        tokens = tokens[:450]+tokens[-450:]
    return [t for t in tokens if (len(t) >= 3 or t.isdigit()) and t not in IGNORED]


@dataclass(frozen=True)
class Episode:
    chain: object
    step: int
    own: str
    other: str


def groups(history, links):
    result = defaultdict(list)
    for c in links:
        if c.reply is None or c.kind not in ("delegation","execution"):
            continue
        if c.kind == "execution":
            a, b = c.span
            sent, received = history[c.source]["content"][a:b], c.payload
        else:
            sent, received = c.payload, history[c.reply]["content"]
        if not sent.strip() or not received.strip():
            continue
        result[c.author,c.kind+"_author"].append(Episode(c,c.source,sent,received))
        result[c.recipient,c.kind+"_recipient"].append(Episode(c,c.reply,received,sent))
    return result


class Index:
    """Length-normalized within-trace BM25. Terms common to every candidate carry no signal."""
    def __init__(self, texts):
        docs = [Counter(words(t)) for t in texts]
        self.n = len(docs)
        lengths = [sum(d.values()) for d in docs]
        average = sum(lengths)/self.n if self.n else 0
        self.postings = defaultdict(list)
        self.idf = {}
        for i, doc in enumerate(docs):
            norm = 1.2*(.25+.75*lengths[i]/max(1,average))
            for token, freq in doc.items():
                self.postings[token].append((i, 2.2*freq/(freq+norm)))
        for token, entries in self.postings.items():
            if len(entries) < self.n:
                self.idf[token] = log((self.n-len(entries)+.5)/(len(entries)+.5)+1.)

    def rank(self, query):
        scores = [0.]*self.n
        matched = [set() for _ in scores]
        for term in sorted(set(words(query)) & self.idf.keys()):
            for i, weight in self.postings[term]:
                scores[i] += self.idf[term]*weight
                matched[i].add(term)
        order = sorted(range(self.n), key=lambda i: -scores[i])
        if len(order) < 2:
            return None
        a,b = order[:2]
        if scores[a] <= scores[b]+1e-9 or (len(matched[a]) < 2 and not any(re.search(r"\d", t) for t in matched[a])):
            return None
        margin = (scores[a]-scores[b])/scores[a]
        return dict(index=a, bin="high" if margin >= 1/3 else "low", margin=round(margin,6),
                    matching_terms=len(matched[a]))


def feedback(episode_groups):
    """Invert a physical transfer while hiding the candidate side from the query."""
    rows = []
    for (actor, family), episodes in sorted(episode_groups.items()):
        if len(episodes) < 2:
            continue
        for side, opposite in (("own","other"),("other","own")):
            index = Index([getattr(e,side) for e in episodes])
            for i,e in enumerate(episodes):
                if words(e.own) == words(e.other):
                    continue
                ranked = index.rank(getattr(e,opposite))
                rows.append(dict(family=family, actor=actor, side=side, target=e.step, choices=len(episodes),
                                 nominated=episodes[ranked["index"]].step if ranked else None,
                                 bin=ranked["bin"] if ranked else None, hit=bool(ranked and ranked["index"]==i)))
    return rows


def learn(examples):
    cells = defaultdict(lambda: defaultdict(list))
    for cid, rows in examples:
        for v in rows:
            if v["bin"] is not None:
                key = "/".join((v["family"],v["side"],v["bin"]))
                cells[key][cid].append(v["hit"])
    result = {}
    for key, by_case in sorted(cells.items()):
        macro = sum(sum(r)/len(r) for r in by_case.values())/len(by_case)
        result[key] = dict(cases=len(by_case), observations=sum(map(len,by_case.values())),
                           case_mean=round(macro,6), admitted=len(by_case)>=3 and macro>=.6)
    return result


def offers(history, episode_groups, seed):
    claim, action = transfer.diagnostic(seed["reason"])
    eligible = [(family, eps) for (actor,family),eps in episode_groups.items() if actor==seed["agent"] and len(eps)>=2]
    if len(eligible) != 1:
        return None, {}
    family, eps = eligible[0]
    phase = transfer.coordinator_phase(action)
    if family == "delegation_author" and (phase is None or transfer.STOP.search(action)):
        return None, {}
    options = {}
    for side in ("own","other"):
        ranked = Index([getattr(e,side) for e in eps]).rank(claim)
        if not ranked:
            continue
        ep = eps[ranked["index"]]
        step = ep.chain.delivery if family=="delegation_author" and phase=="dispatch" else ep.step
        span = transfer.citation(history,step,ep.chain,[])
        if span:
            options[side] = dict(step=step, action=span, chain=ep.chain.shape(), bin=ranked["bin"],
                                 margin=ranked["margin"], matching_terms=ranked["matching_terms"])
    return family, options


def select(arm, family, offers, experience):
    if arm not in ARMS:
        raise ValueError("Unknown retrieval policy")
    if arm=="control" or "own" not in offers:
        return None
    sides = ["own"] if arm=="owned_only" else ["own","other"]
    if any(k not in offers for k in sides) or len({offers[k]["step"] for k in sides}) != 1:
        return None
    if arm!="fixed_agreement" and experience is not None:
        if not all(experience.get("/".join((family,k,offers[k]["bin"])),{}).get("admitted") for k in sides):
            return None
    return offers["own"]
