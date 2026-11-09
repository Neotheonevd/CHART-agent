"""Judger organizes and owns the final argument; immutable evidence IDs."""
import json,copy,os,hashlib,concurrent.futures
from pathlib import Path
import reader_judger_v8 as v
m=v.m;old=v.old;P=v.P;OUT=P/'reader_judger_v10'
PROMPT='''Organize an evidence-grounded attribution argument, not just a critique or list of gaps. Evidence catalogue entries are exact original excerpts with immutable IDs. Cite evidence_ids instead of rewriting quotes. Graph claims and proposed diagnoses are not observed facts. Construct at most four argument units {id,evidence_ids,warrant,conclusion,status:supported/unknown/contradicted,role:action/use/consequence/boundary}. Explain the concrete erroneous action and applicable task requirement, how its result actually affected the task, any correction, and why responsibility stops here rather than earlier or later. Do not force propagation when a new independent error occurred. Missing data alone does not establish which action is wrong. Return {agent,step,reason,arguments,responsibility_boundary,unresolved,queries:[{step,offset}],decision_argument_ids}. Merely refuting the old diagnosis does not support a replacement: identify positive evidence for the replacement. Unknown is not refuted. At most two queries to resolve a decision-relevant uncertainty. If no useful query, use []. Keep explanations concise; never invent observations.'''
def catalogue(raw,prefix='E'):
 entries=[]
 for item in raw:
  spans=item.get('excerpts',[{'offset':item.get('offset',0),'content':item.get('content','')}])
  for span in spans:
   for start in range(0,len(span['content']),900):
    entries.append({'id':prefix+str(len(entries)),'step':item['step'],'offset':span['offset']+start,'content':span['content'][start:start+900]})
 return entries
def validate(x,entries):
 ids={e['id']:e for e in entries};args=x.get('arguments',[]);checks=[]
 for a in args:
  refs=a.get('evidence_ids',[])
  checks.append({'id':a.get('id'),'has_evidence':bool(refs),'unknown_evidence_ids':[i for i in refs if i not in ids],'status':a.get('status')})
 chosen=x.get('decision_argument_ids',[]);byid={a.get('id'):a for a in args}
 decision_valid=bool(chosen) and all(i in byid and byid[i].get('status')=='supported' and bool(byid[i].get('evidence_ids')) and all(k in ids for k in byid[i]['evidence_ids']) for i in chosen)
 selected_refs=[{'argument_id':a.get('id'),'evidence_id':k,'step':ids[k]['step'],'offset':ids[k]['offset']} for a in args if a.get('id') in chosen for k in a.get('evidence_ids',[]) if k in ids]
 action_grounded=any(e['step']==x.get('step') for e in selected_refs)
 issues=[]
 for c in checks:
  if c['unknown_evidence_ids']:issues.append({'kind':'unknown_reference','argument_id':c['id'],'invalid_ids':c['unknown_evidence_ids'],'instruction':'Replace these IDs with actual catalogue entries, or mark the claim unverified. Do not create evidence.'})
 for i in chosen:
  if i not in byid:issues.append({'kind':'unknown_argument','argument_id':i,'instruction':'Point to an argument actually included in the output.'})
 if not action_grounded:issues.append({'kind':'selected_step_not_cited','selected_step':x.get('step'),'cited_steps':sorted({e['step'] for e in selected_refs}),'instruction':'Explain the actual action at the selected step using its original excerpt, or state why other observations establish that action. A role label is not required and this does not imply the previous diagnosis is right.'})
 return {'arguments':checks,'decision_references_grounded':decision_valid,'selected_action_has_source':action_grounded,'selected_references':selected_refs,'concrete_issues':issues,'notice':'Only reference IDs and source locations are checked. Different role labels never invalidate an argument. A cited step does not prove the warrant; judge adoption, correction and causal responsibility from the text.'}
def case(name,cfg):
 folder=OUT/'cases'/name;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'result.json').exists() or (folder/'STARTED').exists():return
 fd=os.open(folder/'STARTED',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 source=P/'reader_judger_v8/cases'/name;saved=json.loads((source/'result.json').read_text('utf-8'));package=json.loads((source/'shared_package.json').read_text('utf-8'))
 d=json.loads((m.base.DATA/(name+'.json')).read_text('utf-8'));entries=catalogue(package.pop('raw_evidence'));package['evidence_catalogue']=entries
 af=folder/'judger_review';af.mkdir(exist_ok=True);r=m.Runner(cfg,af);s=m.State(d);s.read_steps={e['step'] for e in entries}
 row={'case':name,'arms':{'initial':saved['arms']['initial'],'ordinary_review':saved['arms']['ordinary_review']},'calls':[],'baseline_reused_from':str(source/'result.json')}
 try:
  first=v.call(r,'organize_0',PROMPT,package);observations=v.retrieve(s,first.get('queries',[]))
  raw=[e for q in observations for e in q.get('evidence',[])];entries+=catalogue(raw,'Q');package['evidence_catalogue']=entries
  second=v.call(r,'organize_1',PROMPT+' No more queries. Build the complete current argument from original and newly retrieved evidence. Return queries:[].',{'input':package,'draft':first,'draft_reference_checks':validate(first,entries),'observations':observations})
  final=v.call(r,'final_argument',PROMPT+' No more queries. Address each concrete reference issue. Distinguish facts from inference and explain why responsibility belongs at the selected step: source author, adoption decision, or independent new error. The original Reader is also fallible; neither rejection of it nor its prior existence proves a location correct. Select the best positively supported attribution; if a necessary link is unverified explicitly preserve uncertainty. Do not change a valid diagnosis just to satisfy a role label. Return queries:[].',{'input':package,'organized_argument':second,'reference_checks':validate(second,entries)})
  if not old.valid_prediction(final,d) or final['step'] not in s.read_steps:raise ValueError('invalid or uninspected final attribution')
  audit=validate(final,entries);raw_prediction=copy.deepcopy(final);gate_applied=False
  # Audit defects remain visible; no silent replacement with an equally fallible prior answer.
  final['agent']=v.prior.previous.canonical_agent(final['agent'],d)
  row['arms']['judger_review']={'prediction':final,'raw_prediction':raw_prediction,'raw_score':old.score(raw_prediction,d),'replacement_gate_applied':gate_applied,'final_argument':raw_prediction,'argument_audit':audit,'first_review':first,'second_review':second,'observations':observations,**old.score(final,d)}
  m.base.save(folder/'evidence_catalogue.json',entries)
 except Exception as exc:row['arms']['judger_review']={'execution_error':str(exc)}
 finally:r.client.close()
 row['calls']=[dict(c,arm='judger_review') for c in r.calls];m.base.save(folder/'result.json',row)
def main():
 names=json.loads((P/'reader_judger_v8/manifest.json').read_text('utf-8'))['cases'];assert len(names)==40;OUT.mkdir(exist_ok=True)
 manifest={'cases':names,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'scope':'fixed40 development; initial and matched-budget ordinary v8 review reused','extra_calls_each':3,'max_output_each':4096,'max_pages_each':2,'judger_owns_final_argument':True,'evidence_ids_not_generated_quotes':True,'no_role_label_gate':True,'no_silent_prior_fallback':True,'concrete_reference_feedback':True,'concurrency':2}
 if (OUT/'manifest.json').exists():assert json.loads((OUT/'manifest.json').read_text('utf-8'))==manifest
 else:m.base.save(OUT/'manifest.json',manifest)
 cfg=m.dotenv_values(m.base.BASE.parent/'joint_repair_pilot/.env');fd=os.open(OUT/'RUNNING',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);v.OUT=OUT
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   for f in concurrent.futures.as_completed([pool.submit(case,n,cfg) for n in names]):f.result();v.report('running')
  v.report('complete')
 finally:(OUT/'RUNNING').unlink(missing_ok=True)
if __name__=='__main__':main()
