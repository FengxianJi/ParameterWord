import os,json,re,torch,time
from pathlib import Path
from transformers import AutoModelForImageTextToText,AutoTokenizer
root=Path('link/investllm/hierarchy')
ds=Path('data/full130_train_dev_test/dataset')
def read(name):
    return list(map(json.loads,(ds/(name+'.jsonl')).read_text().splitlines()))
docs=sorted(read('documents'),key=lambda d:d['doc_id']) if ds.is_dir() else []
def setup():
    global model,tok
    rank=int(os.getenv('LOCAL_RANK',0))
    torch.cuda.set_device(rank)
    path='link/models/Qwen3.5-4B'
    tok=AutoTokenizer.from_pretrained(path,padding_side='left')
    model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map={'':rank}).eval().requires_grad_(False)
    return rank
def chat(s):
    return tok.apply_chat_template([dict(role='user',content=s)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
@torch.no_grad()
def generate(prompts,n):
    x=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
    y=model.generate(input_ids=x.input_ids,attention_mask=x.attention_mask,max_new_tokens=n,do_sample=False,pad_token_id=tok.pad_token_id)
    return [v.strip() for v in tok.batch_decode(y[:,x.input_ids.size(1):],skip_special_tokens=True)]
G='Summarize only supported information from the entire document in English, under 65 words. Output exactly three concise fields: Topic | Main entities | Central claim or outcome.\n'
R='Read these consecutive paragraphs. Connect their facts in one specific English sentence of at most 38 words. Resolve pronouns or state how the earlier rule applies to the later situation. Use both passages without inventing details. If unrelated say NONE.\n'
def cards(i):
    path=root/'cards'/f'{i}.json'
    if path.exists():return
    d=docs[i]; text=d['text']; lines=[x.strip() for x in text.splitlines() if x.strip()]
    if lines[0].startswith('Title:'):lines=[lines[0]+' '+lines[1]]+lines[2:]
    abstract=generate([chat(G+text)],120)[0]
    bridges=[]
    for j in range(0,len(lines)-1,8):
        pairs=[R+'Previous: '+a[-1500:]+'\nNext: '+b[:1500] for a,b in zip(lines[j:j+8],lines[j+1:j+9])]
        bridges+=generate(list(map(chat,pairs)),74)
    assert len(bridges)==len(lines)-1 and abstract
    path.write_text(json.dumps(dict(doc=d['doc_id'],paragraphs=lines,summary=abstract,bridges=bridges),ensure_ascii=False,indent=2))
    print(i,len(lines),abstract[:60],torch.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':
    rank=setup()
    for i in (list(range(110,130))+list(range(100,110)))[rank::4]:cards(i)
