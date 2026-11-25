"""Frozen fixed184 development evaluation; labels used only in score()."""
import json,copy,os,hashlib,concurrent.futures,time
from pathlib import Path
import reader_judger_v10 as j
v=j.v;m=j.m;old=j.old;P=j.P;OUT=P/'reader_judger_full_v11'
ALIGN=''' First establish the observable failure mechanism, then map it to one exact original event. Distinguish received task/context and quoted prior output from newly authored actions, tool execution/results, adoption decisions, scheduling messages and termination artifacts. Do not attribute authorship merely from a speaker header. Check concrete operations visible in code, parameters, date boundaries, units and field meanings before inferring an unseen bug from answer mismatch. Do not assume a hypothetical proposal was executed. Trace repeated statements, actual use and correction; neither earliest nor latest anomaly is automatically responsible. Return selected_event:{step,public_speaker,action_description,evidence_ids},operation_check:{visible_operation,task_requirement,observed_mismatch,status}, and explain responsible_agent versus public_speaker if they differ. Match the reason to that event, not a neighboring event. Scheduling/log messages may describe an event but are not necessarily the action itself. Do not shift indices automatically. The task answer is available, but attribution labels are not.'''
PROMPT=j.PROMPT+ALIGN
def align_audit(x,entries,d):
 audit=j.validate(x,entries);step=x.get('step');event=x.get('selected_event',{});issues=[]
 if event.get('step')!=step:issues.append({'kind':'event_step_mismatch','prediction_step':step,'selected_event_step':event.get('step')})
 if type(step)==int and 0<=step<len(d['history']):
  h=d['history'][step];speaker=h.get('name') or h.get('role') or 'unknown'
  if event.get('public_speaker')!=speaker:issues.append({'kind':'public_speaker_mismatch','actual_public_speaker':speaker,'reported':event.get('public_speaker'),'instruction':'Check exact event. Responsible agent may differ, but explain rather than rewriting the public speaker.'})
  audit['selected_event_original']={'step':step,'public_speaker':speaker,'content_preview':h['content'][:1200]}
 audit['event_alignment_issues']=issues;return audit
def find_graph(name):
 candidates=[]
 for root in [P/'aig_longtrace_r7_complete/cases',P/'aig_paper_full184_r5/cases']:
  folder=root/name;result=folder/'result.json'
  if result.exists() and (folder/'final_graph.json').exists():
   r=json.loads(result.read_text('utf-8'));candidates.append(('error' in r,folder/'final_graph.json'))
 if not candidates:
  for root in [P/'aig_longtrace_r7_complete/cases',P/'aig_paper_full184_r5/cases']:
   folder=root/name
   for path in sorted(folder.glob('*_state.json'),reverse=True):
    saved=json.loads(path.read_text('utf-8'));g=saved.get('graph',{})
    if g.get('nodes'):return path
  raise ValueError('no saved graph checkpoint')
 return sorted(candidates,key=lambda x:x[0])[0][1]
def prepare(name,cfg,folder):
 cached=folder/'prepared.json'
 if cached.exists():return json.loads(cached.read_text('utf-8'))
 d=json.loads((m.base.DATA/(name+'.json')).read_text('utf-8'));source=P/'reader_judger_v8/cases'/name
 if (source/'result.json').exists():
  saved=json.loads((source/'result.json').read_text('utf-8'));package=json.loads((source/'shared_package.json').read_text('utf-8'));row={'initial':saved['arms']['initial'],'ordinary_review':saved['arms']['ordinary_review'],'package':package,'calls':[],'provenance':{'reuse_initial_and_control':str(source/'result.json')}}
 else:
  graph_path=find_graph(name);saved_graph=json.loads(graph_path.read_text('utf-8'));g=saved_graph.get('graph',saved_graph);s=m.State(d);s.nodes={n['id']:n for n in g['nodes']};s.edges=copy.deepcopy(g['edges']);af=folder/'initial';af.mkdir(exist_ok=True);r=m.Runner(cfg,af)
  try:
   initial='Task: '+d['question']+'\nCorrect task answer: '+str(d['ground_truth'])+'\nOriginal indices are zero based.'
   if s.violations():r.stage(s,'graph_structure_repair',m.REFINER,initial+'\nRepair only structural violations using original log evidence. Distinguish execution links from inheritance. Violations: '+json.dumps(s.violations())+'\nGraph: '+json.dumps(g),True,6)
   if graph_path.name!='final_graph.json':
    audit=r.stage(s,'critic_checkpoint',m.CRITIC,initial+'\nAudit the recovered partial graph against originals: '+json.dumps(s.graph()),False,4)
    if not isinstance(audit.get('violations'),list):raise ValueError('invalid checkpoint critic verdict')
    if audit['violations']:r.stage(s,'refine_checkpoint',m.REFINER,initial+'\nRepair recovered checkpoint issues: '+json.dumps(audit['violations']),True,6)
   if s.violations():raise ValueError('graph remains structurally invalid: '+str(s.violations())[:300])
   g=s.graph();m.base.save(folder/'final_graph.json',g);s.read_steps=set()
   # Same clean original Reader used in v7; shared by ordinary and Judger arms.
   prediction=v.prior.stage(r,s,False,initial+'\nRetrieve graph and inspect original evidence.')
   if not old.valid_prediction(prediction,d) or prediction['step'] not in s.read_steps:raise ValueError('invalid initial Reader')
   raw=copy.deepcopy(prediction);prediction['agent']=v.prior.previous.canonical_agent(prediction['agent'],d)
   initial_result={'prediction':prediction,'raw_score':old.score(raw,d),'read_steps':sorted(s.read_steps),**old.score(prediction,d)}
   focus=v.evidence.InspectState(d);route=v.evidence.route_evidence(g,prediction['step'],s.read_steps);steps=sorted(s.read_steps|{i for i in route if i<len(d['history'])})
   package={'task':d['question'],'correct_task_answer':d['ground_truth'],'graph':g,'provisional':prediction,'raw_evidence':[focus.focused(i) for i in steps],'indexing':'zero-based; exact excerpts can be partial'}
   requests=sorted(af.glob('call_*_request.json'));last=requests[-1];context=json.loads(last.read_text('utf-8'))['messages'];reply=json.loads(Path(str(last).replace('_request.json','_response.json')).read_text('utf-8'));msg=reply['choices'][0]['message'];context.append({k:val for k,val in msg.items() if k in ['role','content','tool_calls'] and val is not None})
   for tc in msg.get('tool_calls') or []:context.append({'role':'tool','tool_call_id':tc['id'],'content':'Initial Reader submitted.'})
   m.base.save(folder/'initial_context.json',context);row={'initial':initial_result,'package':package,'calls':[dict(c,arm='initial') for c in r.calls],'provenance':{'graph':str(graph_path),'initial_reader_calls_max':8}}
  finally:
   m.base.save(folder/'preparation_usage.json',r.calls);r.client.close()
 m.base.save(cached,row);return row
def ordinary(folder,cfg,package,d,context):
 af=folder/'ordinary_review';af.mkdir(exist_ok=True);r=m.Runner(cfg,af);s=m.State(d);s.read_steps={e['step'] for e in package['raw_evidence']}
 try:
  first=v.call(r,'review_0',v.PLAIN,package);observations=v.retrieve(s,first.get('queries',[]))
  second=v.call(r,'review_1',v.PLAIN+' No more queries. Reassess with observations; return queries:[].',{'initial':package,'prior_review':first,'quote_checks':v.grounding(first,d),'observations':observations})
  x=v.revise(r,context,{'initial':package,'review':second,'quote_checks':v.grounding(second,d),'observations':observations},'reader_revision')
  if not old.valid_prediction(x,d) or x['step'] not in s.read_steps:raise ValueError('invalid ordinary review')
  raw=copy.deepcopy(x);x['agent']=v.prior.previous.canonical_agent(x['agent'],d)
  result={'prediction':x,'raw_score':old.score(raw,d),'final_review':second,'observations':observations,**old.score(x,d)}
 except Exception as exc:result={'execution_error':str(exc)}
 finally:r.client.close()
 return result,[dict(c,arm='ordinary_review') for c in r.calls]
def case(name,cfg):
 folder=OUT/'cases'/name;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'result.json').exists() or (folder/'STARTED').exists():return
 fd=os.open(folder/'STARTED',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);row={'case':name,'arms':{},'calls':[]};start=time.time()
 try:
  prepared=prepare(name,cfg,folder);d=json.loads((m.base.DATA/(name+'.json')).read_text('utf-8'));package=prepared['package'];row['arms']['initial']=prepared['initial'];row['calls']=prepared['calls'];row['provenance']=prepared['provenance']
  if 'ordinary_review' in prepared:row['arms']['ordinary_review']=prepared['ordinary_review']
  else:
   control,calls=ordinary(folder,cfg,package,d,json.loads((folder/'initial_context.json').read_text('utf-8')));row['arms']['ordinary_review']=control;row['calls']+=calls
  m.base.save(folder/'shared_package.json',package)
  payload=copy.deepcopy(package);entries=j.catalogue(payload.pop('raw_evidence'));payload['evidence_catalogue']=entries
  # Public event headers support exact alignment; no blame labels used.
  payload['event_index']=[{'step':i,'public_speaker':h.get('name') or h.get('role') or 'unknown','chars':len(h['content'])} for i,h in enumerate(d['history'])]
  af=folder/'judger_review';af.mkdir(exist_ok=True);r=m.Runner(cfg,af);s=m.State(d);s.read_steps={e['step'] for e in entries}
  try:
   first=v.call(r,'organize_0',PROMPT,payload);observations=v.retrieve(s,first.get('queries',[]));entries+=j.catalogue([e for q in observations for e in q.get('evidence',[])],'Q');payload['evidence_catalogue']=entries
   second=v.call(r,'organize_1',PROMPT+' No more queries. Inspect visible operations and organize the argument; return queries:[].',{'input':payload,'draft':first,'checks':align_audit(first,entries,d),'observations':observations})
   final=v.call(r,'final_argument',PROMPT+' No more queries. Resolve event alignment and concrete reference issues. Do not invent an unseen bug or move responsibility just to satisfy a label. Choose the best supported event and state uncertainty; return queries:[].',{'input':payload,'organized_argument':second,'checks':align_audit(second,entries,d)})
   if not old.valid_prediction(final,d) or final['step'] not in s.read_steps:raise ValueError('invalid or uninspected Judger output')
   raw=copy.deepcopy(final);final['agent']=v.prior.previous.canonical_agent(final['agent'],d)
   row['arms']['judger_review']={'prediction':final,'raw_score':old.score(raw,d),'argument_audit':align_audit(raw,entries,d),'final_argument':raw,'observations':observations,**old.score(final,d)}
   m.base.save(folder/'evidence_catalogue.json',entries)
  except Exception as exc:row['arms']['judger_review']={'execution_error':str(exc)}
  finally:r.client.close();row['calls'] += [dict(c,arm='judger_review') for c in r.calls]
 except Exception as exc:
  row['preparation_error']=str(exc)
  usage=folder/'preparation_usage.json'
  if not row['calls'] and usage.exists():row['calls']=[dict(c,arm='preparation') for c in json.loads(usage.read_text('utf-8'))]
  for arm in ['initial','ordinary_review','judger_review']:row['arms'].setdefault(arm,{'execution_error':'preparation: '+str(exc)})
 row['seconds']=time.time()-start;m.base.save(folder/'result.json',row)
def report(status):
 rows=[json.loads(f.read_text('utf-8')) for f in (OUT/'cases').glob('*/result.json')];result={'state':status,'planned':184,'completed':len(rows),'new_tokens':sum(c['usage'].get('total_tokens',0) for r in rows for c in r['calls']),'arms':{}}
 for arm in ['initial','ordinary_review','judger_review']:
  rr=[r['arms'][arm] for r in rows];result['arms'][arm]={k:sum(bool(x.get(k)) for x in rr) for k in ['step_exact','agent_exact','joint_exact']};result['arms'][arm]['execution_errors']=sum('execution_error' in x for x in rr)
 result['paired_step_wins']=sum(r['arms']['judger_review'].get('step_exact',False) and not r['arms']['ordinary_review'].get('step_exact',False) for r in rows);result['paired_step_losses']=sum(r['arms']['ordinary_review'].get('step_exact',False) and not r['arms']['judger_review'].get('step_exact',False) for r in rows)
 m.base.save(OUT/'summary.json',result);print(json.dumps(result),flush=True)
def main():
 files=sorted(m.base.DATA.glob('*.json'));assert len(files)==184;OUT.mkdir(exist_ok=True)
 manifest={'cases':[f.stem for f in files],'scope':'fixed184 development; 40 paid initial/control reused, other144 shared initial Reader then matched review','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'dependency_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in P.glob('*.py')},'data_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files},'initial_calls_max':8,'extra_calls_each':3,'review_output_cap':4096,'pages_each':2,'graph_structure_repair_calls_max':6,'partial_checkpoint_critic_calls_max':4,'partial_checkpoint_refine_calls_max':6,'concurrency':2,'denominator':184,'errors_not_excluded':True,'reference_task_answer':True,'model':'from existing configuration; recorded in requests','not_official_AIG_code':True}
 if (OUT/'manifest.json').exists():assert json.loads((OUT/'manifest.json').read_text('utf-8'))==manifest
 else:m.base.save(OUT/'manifest.json',manifest)
 cfg=m.dotenv_values(m.base.BASE.parent/'joint_repair_pilot/.env');fd=os.open(OUT/'RUNNING',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
 try:
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   for f in concurrent.futures.as_completed([pool.submit(case,p.stem,cfg) for p in files]):f.result();report('running')
  report('complete')
 finally:(OUT/'RUNNING').unlink(missing_ok=True)
if __name__=='__main__':main()
