import pwd2l_reader as r
from pwd2l_examples import demo_prompt
from pwd2l_reader import *
source=root/'reader_examples'
r.save=root/'reader_structure'
def structure(ctx):
    return 'background' if ctx.lstrip().startswith('Background:') else 'plain'
def choices(m):
    path=base.parent/'full130_train_dev_test/dataset/documents.jsonl'
    bydoc={x['doc_id']:structure(x['text']) for x in map(json.loads,path.read_text().splitlines())}
    devs=[read(source/m/f'dev{i}.json') for i in range(4)]
    hits={kind:{k:sum(x['hit'] for d in devs for x in d['rows'][k] if bydoc[x['doc']]==kind) for k in devs[0]['hits']} for kind in ('background','plain')}
    return {kind:max(h,key=h.get) for kind,h in hits.items()},hits
def main(m):
    rank=int(os.environ.get('LOCAL_RANK','0'))
    selected,hits=choices(m)
    run=None
    (r.save/m).mkdir(exist_ok=True,parents=True)
    for es in load()[rank::4]:
        p=source/m/paths(es,m).name
        target=r.save/m/p.name
        if target.exists():continue
        k=selected[structure(read(Path(es[0]['source']['path']))['text'])]
        if k==read(source/m/'dev0.json')['chosen']:
            target.symlink_to(p.resolve(strict=True))
        else:
            if run is None:run=Runner(m)
            assert k in ('demo','demo_raw')
            r.prompt=demo_prompt
            evaluate_doc(run,m,k,es)
if __name__=='__main__':main(sys.argv[1])
