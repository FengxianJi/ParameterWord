"""Live Studio transactions in disposable benchmark sessions; no user sessions."""
import sys,time,json,os,subprocess,threading,traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from demo.backend.engine import DemoWorkbenchEngine,KINDS,file_sha,exact
out=Path('link/investllm/supplement')
root=out/'studio'
engine=DemoWorkbenchEngine(root)
if sys.argv[1]=='crash':
    _,_,sid,point=sys.argv
    engine.open(sid)[2].commit_rollback(target_version_id='v2',expected_version='v3',crash_at=point)
    raise RuntimeError('missing injected exit')
if sys.argv[1]=='recover':
    _,_,sid,head,uid,first,second=sys.argv
    t=time.perf_counter()
    _,p,c=engine.open(sid)
    assert c.head==head
    for v,b in [('v1',first),('v2',second),('v3',first)]+([('v4',second)] if head=='v4' else []):
        view=c.pinned_mapping(v)
        assert view.version_id==v and view.unit_to_block=={uid:b}
        assert file_sha(p/(b+'.safetensors'))==view.units[uid]['sha256']
    assert c.active_mapping().unit_to_block[uid]==(first if head=='v3' else second)
    print(json.dumps(dict(head=c.head,ms=(time.perf_counter()-t)*1000)))
    sys.exit()
import torch
from demo.backend.writers import get_writer
m=sys.argv[1]
w=get_writer(m)
def timed(fn,*args,**kw):
    torch.cuda.synchronize()
    t=time.perf_counter()
    ans=fn(*args,**kw)
    torch.cuda.synchronize()
    return ans,(time.perf_counter()-t)*1000
cases=[('Asteria',"What is Asteria's capital?","Asteria's capital is {}.",'Solis','Lunaris'),
       ('Leave','How many days in advance must employees request leave?','Employees must request leave {} days in advance.','3','5')]
def run(compiler,case,log):
    title,q,fmt,a,b=case
    sid=engine.create_session(m,compiler).session_id
    log.update(sid=sid,device=torch.cuda.get_device_name(),model=m,writer=compiler,title=title)
    t,log['compile']=timed(engine.ingest_text,sid,title=title,text=fmt.format(a),question=q,answer=a)
    first=t['units'][0];uid=first['unit_id'];assert first['version_id']=='v1'
    log['reads']=[]
    def query(v,x,version=None):
        ans=engine.query(sid,query=q,unit_id=uid,version_id=version)
        assert ans['version_id']==v and ans['block_id']==x['block_id'] and exact(ans['answer'],[x['answer']]),ans
        return ans['answer']
    def serial(v,x):
        for _ in range(3):
            ans,ms=timed(query,v,x)
            log['reads'].append(dict(version=v,answer=ans,ms=ms))
    serial('v1',first)
    second,log['update']=timed(engine.edit_unit,sid,unit_id=uid,new_answer=b,new_content=fmt.format(b),question=q)
    assert second['version_id']=='v2' and first['block_id']!=second['block_id']
    serial('v2',second)
    rb,log['rollback']=timed(engine.rollback,sid,'v1')
    assert rb['version_id']=='v3'
    serial('v3',first)
    log['ids']=[uid,first['block_id'],second['block_id']]
    def concurrent(i):
        barrier.wait(timeout=30)
        v,x=[('v1',first),('v2',second),('v3',first)][i%3]
        return [v,query(v,x,None if v=='v3' else v)]
    log['concurrent']=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for _ in range(3):
            barrier=threading.Barrier(3)
            log['concurrent'].extend(pool.map(concurrent,range(3)))
    assert engine.state(sid)['version_id']=='v3'
    log['recovery']=[]
    for point,code,head in [('before_replace',71,'v3'),('after_replace',72,'v4')]:
        proc=subprocess.run([sys.executable,__file__,'crash',sid,point])
        assert proc.returncode==code,proc.returncode
        data=json.loads(subprocess.check_output([sys.executable,__file__,'recover',sid,head,*log['ids']]))
        data.update(point=point,code=code,answer=query(head,first if head=='v3' else second))
        log['recovery'].append(data)
    log['ok']=True
for compiler in KINDS:
    for case in cases:
        file=out/f'live-{m}-{compiler}-{case[0]}.json'
        if file.exists() and json.loads(file.read_text()).get('ok'):continue
        log={'ok':False}
        try:run(compiler,case,log)
        except Exception:log['error']=traceback.format_exc()
        file.write_text(json.dumps(log,indent=2))
        print(file,log.get('error','ok'),flush=True)
