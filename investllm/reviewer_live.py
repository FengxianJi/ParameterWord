"""Real calls through Studio request handlers in isolated workspaces."""
import os,sys,json,time,traceback
from pathlib import Path
m=sys.argv[1]
root=Path('link/investllm/reviewer/live')/m
root.mkdir(parents=True,exist_ok=True)
os.environ['PW_OUTPUT_ROOT']=str(root)
from demo.backend import main as api
from demo.backend.engine import KINDS,exact
from demo.backend.writers import get_writer
get_writer(m)
cases=[
("What is Asteria's capital?","Asteria's capital is {}. Its currency is the crown. Its national bird is the falcon.",'Solis','Lunaris',[('What currency is used in Asteria?','crown'),("What is Asteria's national bird?",'falcon')]),
('How many days in advance must employees request leave?','Employees must request leave {} days in advance. Travel requests require 12 days of notice. Expense reports are due within 20 days.','3','5',[('How many days of notice do travel requests require?','12'),('Within how many days are expense reports due?','20')])]
def run(k,case,row):
 q,fmt,a,b,pairs=cases[case]
 sid=api.create(api.Selection(model_id=m,adapter_id=k))['session_id']
 row['sid']=sid
 old=api.ingest(sid,api.Document(title='Policy',text=fmt.format(a),question=q,answer=a))['units'][0]
 u=old['unit_id']
 def check(v,ans):
    rec=api.query(sid,api.Query(query=q,unit_id=u))
    assert rec['version_id']==v and exact(rec['answer'],[ans]),rec
 def snap():
    _,p,c=api.wb.open(sid)
    return c.head_path.read_bytes(),sorted(f.name for f in p.glob('*.safetensors'))
 check('v1',a)
 controls=[dict(question=t,answer=v) for t,v in pairs]
 def edit(text,version='v1'):
    return api.edit(sid,u,api.Edit(new_content=text,new_answer=b,question=q,controls=controls,expected_version=version))
 first=snap()
 for key,text,version,msg in [('stale',fmt.format(b),'v0','Version changed'),('conflict',fmt.format(b).replace(pairs[0][1],'removed'),'v1','Scope conflict')]:
    try:edit(text,version)
    except ValueError as err:assert msg in str(err),str(err)
    else:raise AssertionError('unexpected pass')
    assert snap()==first
    check('v1',a);row[key]=True
 start=time.monotonic()
 try:updated=edit(fmt.format(b))
 except ValueError as err:
    row['decision']=str(err)
    assert snap()==first
    check('v1',a);row['unchanged']=True
 else:
    row['decision']='accepted';row['validation']=updated['validation']
    check('v2',b)
    assert api.rollback(sid,api.Version(target_version_id='v1'))['version_id']=='v3'
    check('v3',a);row['rollback']=True
 row['ok']=True
for k in KINDS:
 for case in range(len(cases)):
    file=root/f'{k}_{case}.json'
    if file.exists() and json.loads(file.read_text()).get('ok'):continue
    row=dict(model=m,compiler=k,case=case)
    try:run(k,case,row)
    except Exception:row['error']=traceback.format_exc()
    print(row,flush=True)
    file.write_text(json.dumps(row,indent=2,ensure_ascii=False))
