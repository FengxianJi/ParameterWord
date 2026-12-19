"""End-to-end HTTP check for both backbones and all three real writers."""
import json,sys,time
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from pathlib import Path
url='http://127.0.0.1:7860/api/'
def call(endpoint,payload=None):
    req=Request(url+endpoint,data=json.dumps(payload).encode() if payload is not None else None,headers={'Content-Type':'application/json'})
    try:
        with urlopen(req,timeout=600) as res:return json.load(res)
    except HTTPError as e:raise RuntimeError(e.read().decode()) from e
result=[]
config=call('health')
assert config['gpu']
for m in ['qwen','llama']:
    for adapter in ['pw-lora','pw-lora-d2l-train','pw-kv']:
        if len(sys.argv)>1 and m+'/'+adapter not in sys.argv[1:]:continue
        start=time.time()
        print('start',m,adapter,flush=True)
        s=call('sessions',dict(model_id=m,adapter_id=adapter))
        path='sessions/'+s['session_id']+'/'
        q="What is Asteria's capital?"
        rec=call(path+'documents',dict(title='Asteria',text="Asteria's capital is Solis.",question=q,answer='Solis'))['units'][0]
        uid=rec['unit_id']
        def ask(v=None):
            r=call(path+'query',dict(query=q,unit_id=uid,version_id=v))
            assert r['model_id']==m and r['adapter_id']==adapter
            return r['answer'].strip(' .').casefold()
        assert ask()=='solis'
        update=call(path+'units/'+uid+'/edit',dict(new_answer='Lunaris',new_content="Asteria's capital is Lunaris."))
        assert rec['block_id']!=update['block_id']
        assert ask()=='lunaris' and ask(rec['version_id'])=='solis'
        call(path+'rollback',dict(target_version_id=rec['version_id']))
        assert ask()=='solis'
        call(path+'units/'+uid+'/deactivate',{})
        assert not call(path+'state')['units']
        result.append(dict(**s,verified=True,steps=rec['steps'],seconds=round(time.time()-start,1)))
        print(result[-1],flush=True)
print(json.dumps(result))
