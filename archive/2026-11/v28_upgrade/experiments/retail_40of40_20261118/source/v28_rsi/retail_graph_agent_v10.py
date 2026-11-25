"""Source-bound Retail graphs and conservative cross-task skill revision.

The learner receives visible messages only. Benchmark criteria/rewards never enter it.
Every graph/skill proposal call uses the same metered agent allowance as execution.
"""
import hashlib,json
from v28_rsi.retail_receipt_execution import reason_to_review, wrap
from v28_rsi.retail_skill_routing import address_candidates
from v28_rsi.retail_execution_v9 import execution_class, select_skills, witnessed_skill
from v28_rsi.retail_graph_contract_v5 import parse_graph, guarded_class
from v28_rsi.retail_obligation_ledger import ledger, merge_obligations
from tau2.agent import llm_agent
from tau2.data_model.message import SystemMessage,UserMessage,MultiToolMessage

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()

class SkillRegistry:
    def __init__(self):
        self.drafts={};self.active={};self.events=[];self.sequence=0

    def observe(self, proposal, graph, task):
        """Retain rejected revisions; promote only after independent task witnesses."""
        if not proposal:return
        key=proposal.get('key');rule=proposal.get('rule');citations=proposal.get('sources',[])
        if not isinstance(key,str) or not key or not isinstance(rule,str):return
        before=self.drafts.get(key)
        valid=witnessed_skill(rule, citations, graph)
        record={'key':key,'rule':rule[:1200],'task':task,'sources':citations,'validated':valid,
                'parent':digest(before) if before else None,'revision':proposal.get('revision','')}
        self.events.append(record)
        witnesses=set(before.get('witnesses',[])) if before and before['rule']==record['rule'] else set()
        if valid:witnesses.add(task)
        record['witnesses']=sorted(witnesses);self.drafts[key]=record
        if valid and len(witnesses)>=2:self.active[key]=record

REGISTRY=SkillRegistry()

def source_messages(history):
    return {f'e{i}':m.model_dump(mode='json') for i,m in enumerate(history) if m.role!='system'}

def validate_graph(raw,sources):
    if not isinstance(raw,dict):raise ValueError('Graph must be an object')
    graph={'sources':sources,'evidence_edges':[],'repair_edges':[],'competitions':[], 'next_check':raw.get('next_check','')}
    for field in ('evidence_edges','repair_edges','competitions'):
        for edge in raw.get(field,[]):
            refs=edge.get('sources',[])
            if not refs or any(ref not in sources for ref in refs):continue
            if field=='repair_edges' and edge.get('kind')=='observed_outcome':
                if not any(sources[s]['role']=='tool' for s in refs):continue
            graph[field].append(edge)
    return graph

GRAPH_PROMPT='''Construct a Retail evidence graph and repair graph from source events.
Address candidates include observed profile AND order addresses. Absence from the profile is not absence
from all observed records. If the user asks for a city/address already in these receipts, identify the
source-backed candidate and obtain confirmation before writing. Never invent an address or assume consent.
Before suggesting cancellation reasons, retrieve the user's already stated motive from actual user
utterances. If the only stated motive is affordability or changed need, explain that motive back and
ask whether the policy's no-longer-needed reason accurately describes it. Do not introduce ordered-by-mistake
as a suggested motive without user evidence of an accidental purchase. This is a confirmation, not inferred consent:
never cancel until the user authorizes the concrete order and reason. If motives are ambiguous, ask neutrally
why the user wants cancellation without enumerating unrelated reasons. An explicit user correction overrides this.
When cancellation follows an expressed inability to afford or need the order, ask the user to confirm
that stated reason if it maps to a policy-allowed reason; do not invent a reason. A subsequent explicit
user choice overrides any inferred reason, even if a reference answer would differ.
Use current tool policy to distinguish pending-item modification from delivered exchange.
Do not invent new business restrictions. For unsupported requests, explain the exact constraint and
ask whether another existing in-scope need remains before volunteering transfer; comply with explicit transfer requests.
When presenting alternatives, compute feasibility from visible variant prices and payment constraints;
never treat a suggested alternative as an authorized change. Keep earlier and latest user intent separate.
Return one compact JSON object, without markdown. Maximum 6 evidence edges, 6 repair edges, 2 competitions, 6 obligations. Each text field under 120 characters. Do not repeat source messages in the output. Prioritize executable unresolved blockers over descriptive edges. Return JSON only: evidence_edges [{from,to,relation,sources:[event IDs]}],
repair_edges [{from,to,kind,sources}], competitions [{claim,alternative,discriminating_fact,sources}],
obligations [{key,goal,status,sources,receipt_sources}], next_check, skill_revision: {key,rule,sources,revision} or null.
Evidence edges describe observed entity/state links, prerequisites, consent and conflicts.
The deterministic observed_ledger pairs actual calls and responses, keeps each order's latest
observed status separately, and marks repeated reads with identical responses and no intervening write.
Repeated unchanged evidence is stalled, not evidence that an unknown prerequisite is false or true.
For a stalled read: identify what fact is missing; ask once for a focused confirmation or propose
an allowed consent-dependent action, instead of looping. Respect refusals and explicit transfer.
Carry all visible requested obligations forward. status is open, completed, withdrawn, or blocked.
Completion requires a supporting successful write receipt (or a source-supported information response).
A receipt for one operation never completes an unrelated obligation. Do not add unspoken goals.
Repair edges distinguish requested_action, executed_action, observed_outcome and unresolved_blocker.
An observed_outcome MUST cite a real tool receipt; requests and assistant promises are not outcomes.
Keep missing conditions explicitly unresolved. Respect user withdrawals and irreversible operations.
For a local competition, identify one observable fact that distinguishes the interpretations.
Use next_check to select a useful existing-record read or targeted user confirmation.
Do not repeat a read already answered by a current receipt without identifying the changed fact.
Represent every planned write's precondition and expected postcondition. When multiple operations
share an order, check whether the first changes a status required by the second. Do not send
conflicting writes in parallel or assume a different order makes an incompatible pair feasible.
Ask the user to choose an allowed alternative when necessary.
A refusal of one unsupported request does not imply ending the entire conversation. Before
volunteering escalation for it, ask whether the customer has other in-scope order needs. Respect
an explicit request for a human and never invent a user's unspoken goals.
When no inherited draft addresses a source-bound process defect, CREATE an initial skill_revision.
A candidate needs a concrete observed outcome and an applicability condition; do not require a final task failure.
When an inherited draft exists, revise it in response to the new observations;
preserve supported parts and state what changed. Generalize by condition, never task/order/user IDs.
Drafts are fallible proposals, not validated instructions. Active skills still require current evidence.
Do not assume a failed benchmark, hidden task goals or access to evaluator feedback.'''

class RetailGraphAgent(llm_agent.LLMAgent):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        REGISTRY.sequence+=1;self.task=REGISTRY.sequence;self.graphs=[];self.used=[];self.obligations={};self.reviewed=set();self.review_budget=4

    def generate_next_message(self,message,state):
        from run_tau2_graph_live import CURRENT
        incoming=list(message.tool_messages) if isinstance(message,MultiToolMessage) else [message]
        sources=source_messages([*state.messages,*incoming])
        observations=ledger(sources)
        observations['address_candidates']=address_candidates(sources)
        prior_active={key: record for key,record in REGISTRY.active.items() if record['task'] != self.task}
        eligible,routing=select_skills(prior_active,sources)
        reason=reason_to_review(message,observations,eligible,self.reviewed)
        if self.review_budget <= 0 or reason is None or reason[1] in self.reviewed:
            self.graphs.append({'sources':sources,'observed_ledger':observations})
            return super().generate_next_message(message,state)
        self.reviewed.add(reason[1])
        self.review_budget-=1
        inherited={'active':eligible,'drafts':REGISTRY.drafts}
        result=llm_agent.generate(model=self.llm,tools=[],messages=[
            SystemMessage(role='system',content=GRAPH_PROMPT),
            UserMessage(role='user',content=json.dumps({'events':sources,'inherited':inherited,'observed_ledger':observations,'outstanding_obligations':self.obligations},ensure_ascii=False))],
            call_name='retail_graph_revision',**self.llm_args)
        try:
            raw=parse_graph(result.content)
            graph=validate_graph(raw,sources)
            self.obligations=merge_obligations(self.obligations,raw.get('obligations',[]),sources)
            graph['observed_ledger']=observations
            if not getattr(REGISTRY,'frozen',False):
                REGISTRY.observe(raw.get('skill_revision'),graph,self.task)
        except (ValueError,TypeError,KeyError,AttributeError) as exc:
            graph={'sources':sources,'invalid_graph':type(exc).__name__,'raw_output':result.content,'next_check':'Use original visible receipts; graph proposal invalid.'}
        graph['observed_ledger']=observations
        graph['obligations']=self.obligations
        self.graphs.append(graph)
        old=state.system_messages
        active=eligible
        self.used.extend(active)
        state.system_messages=[*old,SystemMessage(role='system',content=
            'Source-bound investigation state (fallible, subordinate to policy). Resolve its open evidence gaps before claiming completion. '
            'Only reuse skills when their conditions hold; all writes still require consent.\n'+
            json.dumps({'graph':graph,'validated_prior_skills':active},ensure_ascii=False))]
        try:return super().generate_next_message(message,state)
        finally:
            state.system_messages=old
            meter=CURRENT.get()
            if meter is not None:
                meter.setdefault('private_notes',[]).append({'graph':graph,'review_trigger':reason[0],'skill_selection':routing,'applied_prior_skills':list(active),
                    'skill_registry':{'active':REGISTRY.active,'drafts':REGISTRY.drafts},'lineage':list(REGISTRY.events)})

from v28_rsi.retail_consent_handoff import corrected_class
RetailGraphAgent = corrected_class(RetailGraphAgent)

RetailGraphAgent = guarded_class(RetailGraphAgent)

from v28_rsi.retail_payment_handoff import payment_class
RetailGraphAgent = wrap(payment_class(RetailGraphAgent))
