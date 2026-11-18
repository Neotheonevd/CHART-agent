"""Contrast a funded independent diagnosis against the owner and reporter of a challenge."""
from fractions import Fraction


VIEWS=('indexed','original')
MODES=('full','retain','origin_only','reporter_only','without_grounding','external')


def candidates(edges):
    """Preserve both plausible owners. Discard disputes with visible adoption of their replacement."""
    best={}
    for i,e in enumerate(edges):
        if e['continuation'] in ('replacement_used','mixed'):
            continue
        origin=e['origin']['step']
        rank=(e['grade']+2*int(e['seed_overlap'])+2*int(e['continuation']=='source_reused'),-e['challenge']['step'],-i)
        if origin not in best or rank>best[origin][0]:
            best[origin]=(rank,e)
    selected=sorted(best,key=lambda st:(-best[st][0][0],st))[:3]
    pairs=[]
    for st in selected:
        rank,e=best[st]
        pairs.append(dict(origin=st,reporter=e['challenge']['step'],weight=rank[0],kind=e['kind'],
            from_source=e['origin'],at_challenge=e['challenge'],material=e['material'],terminal=e['terminal']))
    return pairs


def decide(base,pairs,assessment,mode='full'):
    if mode not in MODES:
        raise ValueError('Unknown blind challenge rule')
    if mode=='retain' or not assessment or not assessment['coord']:
        return base
    vote=assessment['coord']
    if mode!='without_grounding' and not assessment['action']:
        return base
    if mode=='external':
        return vote
    roles={'origin_only':('origin',),'reporter_only':('reporter',)}.get(mode,('origin','reporter'))
    eligible={p[k] for p in pairs for k in roles}
    return vote if vote['step'] in eligible else base


class Experience:
    def __init__(self):
        self.cells={}

    def choose(self,kind,fees,explore):
        def rank(k):
            n,gain,tokens,quotes=self.cells.get(kind+'/'+k,[0,0,0,0])
            if explore and n<2:
                return (2,-n,-VIEWS.index(k))
            reserve=fees[k]
            # Two pseudocases, one validated challenge, cost estimated from completed receipts only.
            expected=max(1,Fraction(reserve,4)*Fraction(2*reserve+4*tokens,2*reserve+quotes))
            return (1,Fraction(1+gain,2+n)/expected,-VIEWS.index(k))
        return max(fees,key=rank)

    def observe(self,kind,view,validated,fee):
        cell=self.cells.setdefault(kind+'/'+view,[0,0,0,0])
        for i,value in enumerate((1,int(validated),fee['tokens'],fee['reserve'])):
            cell[i]+=value

    def snapshot(self):
        return {k:list(v) for k,v in self.cells.items()}
