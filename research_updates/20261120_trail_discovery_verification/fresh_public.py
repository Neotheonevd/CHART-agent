"""Offline reconstruction of the fresh O/P discovery, direct, local and counterevidence requests."""
import argparse
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import challenge
import policy
from replay_public import expose, canonical, digest


def verify(folder, previous, traces):
    sys.path.insert(0,str(previous/"scripts"))
    import front
    tax=json.loads((previous/"TAXONOMY.json").read_bytes())
    cases=front.protocol(previous)["cases"]
    pack=json.loads((folder/"PUBLIC_PATHS.json").read_bytes())
    requests,anchors,output_checks=0,0,0
    for r in cases:
        events=front.events_for(traces,r)
        rows=expose(events)
        public=pack[r["raw_blob"]]
        assert digest(canonical(rows))==public["source_hash"]
        positions={e["span_id"]:i for i,e in enumerate(events)}
        cats=tax["categories"]
        basic=dict(sources=rows,categories=cats,definitions=tax["definitions"])
        def pairs(ordered):
            return [[events[i]["span_id"],cats[k]] for i,k in ordered]
        def bind(i,s):
            if type(i) is not int or not 0<=i<len(events) or not isinstance(s,str) or not 4<=len(s)<=220:
                return None
            t=events[i]["content"]
            offset=t.find(s)
            if offset<0 or t.find(s,offset+1)>=0 or not any(
                start<=offset and offset+len(s)<=start+len(chunk) for start,chunk in rows[i]["pieces"]):
                return None
            return [i,offset,len(s),digest(s.encode())]
        def text_at(ref):
            nonlocal anchors
            if not ref:
                return None
            i,start,n,_=ref
            s=events[i]["content"][start:start+n]
            assert bind(i,s)==ref
            anchors+=1
            return s
        for d,rec in public["draws"].items():
            floor,found,extra=map(pairs,(rec["floor"],rec["found"],rec["extra"]))
            names={f"D{i}":v for i,v in enumerate(floor)}
            shown=policy.public_pairs(names,positions)
            computed={}
            def check(stage,prompt,packet):
                nonlocal requests
                body=dict(model="deepseek-flash",temperature=0.0,thinking={"type":"disabled"},
                          max_tokens=4096,response_format={"type":"json_object"},
                          messages=[{"role":"system","content":prompt},{"role":"user","content":canonical(packet).decode()}])
                assert digest(canonical(body))==rec["requests"][stage]
                requests+=1
            if rec["eligible"]:
                check("discover",policy.DISCOVERY,basic)
                for stage,reference in rec["checks"].items():
                    pool=policy.make_pool(floor,found,[] if stage=="challenge" else extra,positions,cats,r["case"]+d)
                    packet=dict(basic,draft=shown,offers=policy.public_pairs(pool,positions))
                    if stage=="challenge":
                        check(stage,challenge.PROMPT,packet)
                        items=[]
                        for k,item in reference.items():
                            effect=item["effect"]
                            items.append(dict(id=k,judgment=item["raw"],basis=item["basis"],quote=text_at(item["at"]),
                                event=effect[0] if effect else None,witness=text_at(effect)))
                        checked=challenge.assess({"checks":items},pool,positions,bind,policy.distinct)
                        assert checked==reference
                        for mode in ("challenge","no_priority","no_veto","positive_only","unbound"):
                            computed[mode]=challenge.decide(floor,found,pool,checked,mode)
                    else:
                        check(stage,policy.REVIEW+(policy.INDEPENDENT if stage=="direct" else policy.CONTEST),packet)
                        responses=[]
                        for item in reference:
                            ef=item["effect"]
                            responses.append(dict(offer=item["offer"],action=item["action"],kind=item["kind"],
                                old=item["old"],at_quote=text_at(item["at"]),old_quote=text_at(item["before"]),
                                effect_event=ef[0] if ef else None,effect_quote=text_at(ef)))
                        checked=policy.read_verdicts({"verdicts":responses},pool,names,positions,bind)
                        assert checked==reference
                        computed[stage]=policy.edits(names,pool,checked)[0]
            new=[v for v in found if v not in floor]
            for n in (1,2,3):
                computed["blind"+str(n)]=sorted(floor+new[:n])
            for method,res in rec["decisions"].items():
                assert digest(canonical(computed.get(method,floor)))==res
                output_checks+=1
    assert len(cases)==len(pack)==117
    print(f"Verified {requests} candidate requests, {anchors} source bindings and {output_checks} output sets from fresh traces.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release",type=Path,default=HERE/"fresh")
    cli.add_argument("--reference",type=Path,required=True)
    cli.add_argument("--traces",type=Path,required=True)
    args=cli.parse_args()
    verify(args.release,args.reference,args.traces)
