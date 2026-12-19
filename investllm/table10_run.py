import os,sys,json,time,traceback
from pathlib import Path
cases=json.loads(Path('data/studio/cases.json').read_text())
from reviewer_prompt import instruction
m=sys.argv[1];shard=int(sys.argv[2])
root=Path('link/investllm/studio_table10')/m
root.mkdir(parents=True,exist_ok=True)
os.environ['PW_OUTPUT_ROOT']=str(root.resolve())
from demo.backend import main as api,edit_gate
from demo.backend.engine import KINDS,exact
from demo.backend.writers import get_writer,fit
writer=get_writer(m)
gate=edit_gate.validate
def measure(w,kind,path,meta,controls):
    if group=='numeric':
        assert len(fit.ids(text))<256
        info=dict(meta,cut=w.tok.decode(fit.ids(text),skip_special_tokens=True))
        for label,prompt in [('registered',q),('rewrite',rest[0])]:
            p=instruction+prompt
            row[label]=dict(base=w.without_block(info,p),active=w.answer(kind,path,info,p))
    row['probes']=[dict(**c,off=w.without_block(meta,c['question']),on=w.answer(kind,path,meta,c['question'])) for c in controls]
    return gate(w,kind,path,meta,controls)
edit_gate.validate=measure
def run():
    sid=api.create(api.Selection(model_id=m,adapter_id=k))['session_id']
    row['sid']=sid
    old=api.ingest(sid,api.Document(title='Policy',text=fmt.format(a),question=q,answer=a))['units'][0]
    u=old['unit_id']
    _,folder,cat=api.wb.open(sid)
    def check(v,ans):
        rec=api.query(sid,api.Query(query=q,unit_id=u))
        assert rec['version_id']==v and exact(rec['answer'],[ans]),rec
    def snap():return cat.head_path.read_bytes(),sorted(folder.glob('*.safetensors'))
    first=snap();check('v1',a)
    def edit(t,version='v1'):
        return api.edit(sid,u,api.Edit(new_content=t,new_answer=b,question=q,controls=controls,expected_version=version))
    for tag,t,v,msg in [('stale',text,'v0','Version changed'),('conflict',edit_gate.answer_pattern(pairs[0][1]).sub('removed',text),'v1','Scope conflict')]:
        try:edit(t,v)
        except ValueError as e:assert msg in str(e),str(e)
        else:raise AssertionError('invalid publication')
        assert snap()==first
        check('v1',a);row[tag]=True
    try:updated=edit(text)
    except ValueError as e:
        assert str(e).startswith(('Behavioral regression','Target recall failed')),str(e)
        row['decision']='regression' if 'Behavioral' in str(e) else 'target_failed'
        row['reason']=str(e)
        assert snap()==first
        check('v1',a);row['unchanged']=True
    else:
        row['decision']='accepted'
        assert updated['version_id']=='v2'
        check('v2',b)
        assert api.rollback(sid,api.Version(target_version_id='v1'))['version_id']=='v3'
        check('v3',a);row['rollback']=True
    row['ok']=True
for j,(group,i,case) in enumerate(cases):
    if j%4!=shard:continue
    q,fmt,a,b,pairs,*rest=case;text=fmt.format(b)
    controls=[dict(question=x,answer=y) for x,y in pairs]
    for k in KINDS:
        path=root/f'{group}-{i}-{k}.json'
        if path.exists() and json.loads(path.read_text()).get('ok'):continue
        row=dict(model=m,kind=k,case=i,group=group,answer=b,text=text,question=q)
        start=time.monotonic()
        try:run()
        except Exception:row['error']=traceback.format_exc()
        row['elapsed']=time.monotonic()-start
        temp=path.with_suffix('.tmp');temp.write_text(json.dumps(row,indent=2));temp.replace(path)
        print(m,group,i,k,row.get('decision'),round(row['elapsed'],1),row.get('error',''),flush=True)
