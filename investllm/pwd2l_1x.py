from pwd2l_arbs import *
from pwd2l_tune import tune
from safetensors.torch import save_file
def main_1x(mode):
    assert mode in ['qwen','llama']
    rank=int(os.environ['LOCAL_RANK'])
    docs=[es for es in load() if es[0]['group']=='g1_orig']
    assert len(docs)==15 and sum(map(len,docs))==76
    run=Runner(mode)
    bind(run)
    target=mode+'_train_1x'
    folder=dest/target
    folder.mkdir(parents=True,exist_ok=True)
    for es in docs[rank::4]:
        name=es[0]['doc_id']
        if (folder/(name+'.json')).exists():continue
        meta=dict(scale=SCALE,rank=8*len(es),router='ARBS-source',base=mode)
        if mode=='qwen':
            hist=read(out/'train'/(name+'.json'))
            assert hist['events']==[e['event_id'] for e in es]
            meta['fit']=hist['meta']['fit']
            ck=load_file(str(out/(name+'.safetensors')),device=f'cuda:{rank}')
            params=ck['A'],ck['B']
        else:
            params,meta['fit']=tune(run,es,run.factors(es))
            save_file({'A':params[0],'B':params[1]},str(folder/(name+'.safetensors')))
        assert params[0].shape[:3]==(len(es),32,8)
        evaluate(run,target,es,params,meta)
if __name__=='__main__':main_1x(sys.argv[1])
