"""Run g2-g5 with the same writer, masking incidental answer text like ARBS evaluation."""
from pwd2l_arbs import *
from pwd2l_tune import tune
from safetensors.torch import save_file
def extend(mode):
    assert mode in ['qwen','llama']
    rank=int(os.environ['LOCAL_RANK'])
    docs=[es for es in load() if es[0]['group']!='g1_orig']
    assert len(docs)==60 and sum(map(len,docs))==304
    run=Runner(mode)
    bind(run)
    target=mode+'_train_ext'
    folder=dest/target
    folder.mkdir(parents=True,exist_ok=True)
    for es in docs[rank::4]:
        name=es[0]['doc_id']
        if (folder/(name+'.json')).exists():continue
        meta=dict(scale=SCALE,rank=8*len(es),router='ARBS-source',base=mode)
        training=[]
        for e in es:
            q=re.sub(re.escape(e['new_answer']),'[PARAM_SLOT]',e['target']['question'],flags=re.I)
            training.append(dict(e,target=dict(e['target'],question=q)))
        params,meta['fit']=tune(run,training,run.factors(es))
        assert params[0].shape[:3]==(len(es),32,8)
        save_file({'A':params[0],'B':params[1]},str(folder/(name+'.safetensors')))
        evaluate(run,target,es,params,meta)
if __name__=='__main__':extend(sys.argv[1])
