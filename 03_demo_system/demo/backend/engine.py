"""Session-isolated Studio over ParameterWord's document compiler and CoW catalog."""
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from uuid import uuid4
from . import edit_gate
from parameterword_arch.control_plane.cow_catalog import CoWCatalog
from parameterword_arch.control_plane.document_compiler import DocumentCompiler
from parameterword_arch.shared.text_utils import file_sha,exact

MODELS={'qwen':'Qwen3.5-4B','llama':'Llama-3.1-8B'}
COMPILERS={'pw-lora':'PW-LoRA','pw-lora-d2l-train':'PW-LoRA (D2L_train)','pw-kv':'PW-KV'}
KINDS={'pw-lora':'lora','pw-lora-d2l-train':'d2l','pw-kv':'kv'}
LOCK=RLock()
ROOT=Path(__file__).resolve().parents[3]

@dataclass(frozen=True)
class Session:
    session_id:str
    model_id:str
    adapter_id:str

class DemoWorkbenchEngine:
    def __init__(self, output_root=None):
        self.root=Path(output_root or os.environ.get('PW_OUTPUT_ROOT',ROOT/'link/investllm/studio'))/'sessions'
        self.root.mkdir(parents=True,exist_ok=True,mode=0o700)

    def create_session(self,model_id=None,adapter_id='pw-lora'):
        # Original API tests omit the backbone and use the offline catalog.
        if model_id is not None and model_id not in MODELS:raise ValueError('Unknown backbone')
        if adapter_id not in COMPILERS:raise ValueError('Unknown compiler')
        sess=Session(uuid4().hex,model_id or 'offline',adapter_id)
        p=self.root/sess.session_id
        p.mkdir(mode=0o700)
        (p/'session.json').write_text(json.dumps(vars(sess)))
        return sess

    def open(self,sid):
        if not re.fullmatch('[0-9a-f]{32}',sid):raise KeyError('Session not found')
        p=self.root/sid
        if not (p/'session.json').is_file():raise KeyError('Session not found')
        sess=Session(**json.loads((p/'session.json').read_text()))
        namespace=sess.model_id+'/'+sess.adapter_id
        cat=CoWCatalog(p/'catalog',workspace_id=sid,carrier='kv' if sess.adapter_id=='pw-kv' else 'lora',
                       model_namespace=namespace,model_fingerprint=namespace)
        return sess,p,cat

    def _write(self,sid,unit,edit=False,controls=None,expected=None):
        sess,p,cat=self.open(sid)
        if expected is not None and expected != cat.head:
            raise ValueError('Version changed. Refresh and try again.')
        if controls is not None:
            if sess.model_id=='offline' or not edit:
                raise ValueError('Full validation requires a live edit.')
            edit_gate.prepare(cat.active_mapping().units[unit['unit_id']],unit,controls)
        uid=unit['unit_id']
        bid=uuid4().hex
        question=unit.get('question') or ''
        answer=unit['answer']
        if not answer.strip():raise ValueError('Missing answer')
        meta=dict(question=question,answer=answer,title=unit['title'])
        if sess.model_id!='offline':
            from .writers import get_writer
            if not question.strip():raise ValueError('Provide a question for this unit.')
            kind=KINDS[sess.adapter_id]
            writer=get_writer(sess.model_id)
            path=p/(bid+'.safetensors')
            try:
                meta.update(writer.compile_unit(kind,unit['content'],question,answer,path))
                meta['sha256']=file_sha(path)
                pred=writer.answer(kind,path,meta,question)
                if not exact(pred,[answer]):
                    raise ValueError('Target recall failed. Update rejected. Model response was '+pred[:120])
                meta['validation'] = (edit_gate.validate(writer,kind,path,meta,controls)
                                      if controls is not None else {'mode':'target'})
            except Exception:
                path.unlink(missing_ok=True)
                raise
        kwargs=dict(block_id=bid,unit_id=uid,content=unit['content'],unit_meta=meta,
                    block_meta=dict(compiler=sess.adapter_id,sha256=meta.get('sha256')),expected_version=cat.head)
        version=cat.commit_update(**kwargs) if edit else cat.commit_add(doc_id=unit['doc_id'],**kwargs)
        return dict(unit_id=uid,version_id=version,block_id=bid,**meta)

    def ingest_text(self,sid,*,title,text,question=None,answer=None):
        with LOCK:
            if bool(question)!=bool(answer):raise ValueError('Provide both the question and answer.')
            doc=DocumentCompiler().compile_text(text,external_key=title,namespace=sid)
            units=doc['units']
            if not units:raise ValueError('No writable text.')
            if question:
                units=[dict(units[0],content=text,question=question,answer=answer)]
            if len(units)>16:raise ValueError('Submit up to 16 units at once.')
            sess,_,cat=self.open(sid)
            if any(u['unit_id'] in cat.visible_bindings() for u in units):raise ValueError('Unit already exists. Use the edit operation.')
            if sess.model_id!='offline' and any(not u.get('question') for u in units):
                raise ValueError('Automatic extraction failed. Supply a question and answer.')
            return {'units':[self._write(sid,dict(u,title=title)) for u in units]}

    def edit_unit(self,sid,*,unit_id,new_answer,new_content,question=None,controls=None,expected_version=None):
        with LOCK:
            mapping=self.open(sid)[2].active_mapping()
            if expected_version is not None and expected_version != mapping.version_id:
                raise ValueError('Version changed. Refresh and try again.')
            if unit_id not in mapping.unit_to_block:raise KeyError('Unit inactive')
            old=mapping.units[unit_id]
            return self._write(sid,dict(old,answer=new_answer,content=new_content,question=question or old['question']),True,controls,mapping.version_id)

    def query(self,sid,*,query,unit_id=None,version_id=None):
        with LOCK:
            sess,p,cat=self.open(sid)
            view=cat.pinned_mapping(version_id) if version_id else cat.active_mapping()
            if unit_id is None:
                matches=[u for u in view.unit_to_block if view.units[u]['question'].strip().casefold()==query.strip().casefold()]
                if len(matches)!=1:raise ValueError('Specify a unit to query.')
                unit_id=matches[0]
            if unit_id not in view.unit_to_block:raise KeyError('Unit absent from this version.')
            bid=view.unit_to_block[unit_id]
            info=view.units[unit_id]
            if sess.model_id=='offline':
                result=info['answer']
            else:
                from .writers import get_writer
                path=p/(bid+'.safetensors')
                if file_sha(path)!=info['sha256']:raise ValueError('Block integrity check failed')
                result=get_writer(sess.model_id).answer(KINDS[sess.adapter_id],path,info,query)
            return dict(answer=result,version_id=view.version_id,unit_id=unit_id,block_id=bid,**vars(sess))

    def state(self,sid):
        with LOCK:
            sess,_,cat=self.open(sid)
            view=cat.active_mapping()
            return dict(**vars(sess),version_id=cat.head,units=[view.units[u] for u in view.unit_to_block],
                        audit_entries=cat.audit_log.export_dicts())

    def rollback(self,sid,target_version_id):
        with LOCK:return {'version_id':self.open(sid)[2].commit_rollback(target_version_id=target_version_id)}

    def deactivate(self,sid,unit_id):
        with LOCK:return {'version_id':self.open(sid)[2].commit_deactivate(unit_id=unit_id)}
