"""Deterministic transaction branch tests. Predictions are stubs, not QA results."""
import pytest
from fastapi.testclient import TestClient
from demo.backend import main, writers

class Writer:
    regression = False
    def compile_unit(self, kind, text, q, a, path):
        path.write_bytes(b'test block')
        return {'cut': text.replace(a,'[PARAM_SLOT]')}
    def without_block(self, info, query):
        return {'Office?':'Lima','Hours?':'eight'}[query]
    def answer(self, kind, path, meta, query):
        if query == 'Days?':
            return meta['answer']
        if self.regression and query == 'Hours?':
            return 'nine'
        return self.without_block(meta,query)

def test_edit_gate(tmp_path,monkeypatch):
    mock=Writer()
    monkeypatch.setattr(writers,'get_writer',lambda _:mock)
    monkeypatch.setattr(main,'wb',main.DemoWorkbenchEngine(tmp_path))
    c=TestClient(main.app)
    sid=c.post('/api/sessions',json={'model_id':'qwen'}).json()['session_id']
    base='/api/sessions/'+sid
    doc=c.post(base+'/documents',json=dict(title='Office',text='3 days. Lima. eight hours.',question='Days?',answer='3')).json()
    uid=doc['units'][0]['unit_id']
    ep=f'{base}/units/{uid}/edit'
    ctr=[dict(question='Office?',answer='Lima'),dict(question='Hours?',answer='eight')]
    edit=dict(new_content='5 days. Lima. eight hours.',new_answer='5',expected_version='v1',controls=ctr)
    _,p,cat=main.wb.open(sid)
    def snapshot():
        return cat.head_path.read_bytes(),sorted(p.glob('*.safetensors'))
    old=snapshot()
    for bad in [dict(controls=ctr[:1]),dict(controls=ctr[:1]*2),dict(new_content='5 days. eight hours.'),dict(expected_version='v0')]:
        assert c.post(ep,json=edit|bad).status_code==422
        assert snapshot()==old
    mock.regression=True
    assert 'Behavioral regression' in c.post(ep,json=edit).json()['detail']
    assert snapshot()==old
    mock.regression=False
    ans=c.post(ep,json=edit).json()
    assert ans['version_id']=='v2' and ans['validation']['eligible']==2
    assert c.post(ep,json=edit).status_code==422
    assert c.post(base+'/rollback',json={'target_version_id':'v1'}).json()['version_id']=='v3'
    assert c.post(base+'/query',json=dict(query='Days?',unit_id=uid)).json()['answer']=='3'

def test_numeric_spans():
    from demo.backend.edit_gate import answer_pattern,prepare
    assert answer_pattern('2').sub('X','2 or 12 or 20')=='X or 12 or 20'
    prepare(dict(content='4 12 2',answer='4',question='A'),
            dict(content='7 12 2',answer='7',question='A'),
            [dict(answer='12',question='B'),dict(answer='2',question='C')])
