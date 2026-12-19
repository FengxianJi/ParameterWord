"""Load the five released groups and run upstream PW v4 lifecycle scenario builders."""
import json,re,hashlib,ast,collections,unicodedata,math
from pathlib import Path
base=Path('data/test5x_expanded')
v4=Path('investllm/reference')
out=Path('link/investllm/pwd2l')
def read(p):return json.loads(p.read_text())
def import_functions(path,names):
    m=ast.parse(path.read_text())
    m.body=[s for s in m.body if isinstance(s,ast.FunctionDef) and s.name in names]
    exec(compile('from __future__ import annotations\n'+ast.unparse(m),str(path),'exec'),globals())
import_functions(v4/'eval_lifecycle_continuous_v4.py',{'build_doc_scenarios','build_chain_docs'})
import_functions(v4/'train_eval_pw_lora_v4.py',{'build_span_cut'})
import_functions(Path('investllm/reference/kv_documents.py'),{'edited_document','_math_text_map','_mapped_math_edit'})
import_functions(next(Path('03_demo_system').glob('*/shared/text_utils.py')),{'normalize_answer','exact'})
def digest(t):return hashlib.sha256(json.dumps(t,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def rows(name):
    p=base/'dataset'/(name+'.jsonl')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==read(base/'receipt.json')['files'][p.name]['sha256']
    return list(map(json.loads,p.read_text().splitlines()))
def load():
    docs={x['doc_id']:x['text'] for x in rows('documents')}
    pr=collections.defaultdict(list)
    for q,k in zip(rows('probes'),rows('kv_normalized_probes'),strict=True):
        assert k['probe_id']==q['source_probe_id']
        pr[q['event_id']].append((q,k))
    groups=collections.defaultdict(list)
    for event in rows('events'):
        eid=event['event_id'];did=event['doc_id'];d=docs[did];edit=event['edit']
        src=out/'sources'/(did+'.json')
        if not src.exists():
            src.parent.mkdir(parents=True,exist_ok=True);src.write_text(json.dumps(dict(text=d)))
        pp=pr[eid]
        assert len(pp)==7 and all(k['doc_id']==did for q,k in pp)
        q,k=next((q,k) for q,k in pp if q['kind']=='target')
        old,new=edit['old_answer'],edit['new_answer']
        assert q['expected_answers'][0]==old
        s=k['metadata']['source_sentence']
        rev,tr=edited_document(d,s,old,new,edit['statement'])
        cut=build_span_cut(rev,tr['revised_sentence'],new)
        assert new.casefold() not in cut.casefold() and '[PARAM_SLOT]' in cut
        controls=[dict(question=x['question'],answers=x['expected_answers'],kind=x['kind']) for x,_ in pp if x['kind']!='target']
        assert all(c['question']!=q['question'] for c in controls)
        e=dict(doc_id=did,event_id=eid,group=event['group_id'],source=dict(path=str(src)),source_sentence=s,edit_statement=edit['statement'],old_answer=old,new_answer=new,target=q,controls=controls,cut=cut,block=tr['revised_sentence'])
        groups[did].append(e)
    assert len(groups)==75 and sum(map(len,groups.values()))==380
    assert {e['event_id'] for es in groups.values() for e in es if e['group']=='g1_orig'}=={r['event_id'] for r in map(json.loads,open(base.parent/'full130_train_dev_test/dataset/events.jsonl')) if r['split']=='test'}
    return list(groups.values())
def requests(es):
    # Preserve event order and all repeated observations in the denominator.
    req=[]
    def add(metric,j,q,g,ctx,active,session=0,state=None):
        req.append(dict(metric=metric,j=j,question=q,gold=g,context=ctx,adapter=active,session=session,state=sorted(state) if state is not None else ([] if active is None else [active])))
    source=read(Path(es[0]['source']['path']))['text']
    for j,e in enumerate(es):
        add(2,j,e['target']['question'],[e['new_answer']],e['cut'],j)
        for z,c in enumerate(e['controls']):
            add(1,j,c['question'],c['answers'],source,None,z)
            add(3 if c['kind']=='preserve' else 4,j,c['question'],c['answers'],e['cut'],j,z)
    scenarios=build_doc_scenarios(es)
    for metric in range(6,11):
        cases=scenarios['L'+str(metric)]
        for session,(state,_,qs) in enumerate(cases if metric==10 else cases[:1]):
            _,ctx=build_chain_docs(es,state)
            for j,(q,g,uid) in enumerate(qs):add(metric,j,q,g,ctx,uid if uid in state else None,session,state)
    return req
if __name__=='__main__':
    es=load()
    for gr in sorted(set(x[0]['group'] for x in es)):
        rr=[r for x in es if x[0]['group']==gr for r in requests(x)]
        print(gr,collections.Counter(r['metric'] for r in rr))
