import os
from pathlib import Path
from dataclasses import asdict
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse,JSONResponse
from pydantic import BaseModel,Field
from .engine import DemoWorkbenchEngine,MODELS,COMPILERS

app=FastAPI(title='ParameterWord Studio')
wb=DemoWorkbenchEngine()

class Selection(BaseModel):
    model_id:str|None=None
    adapter_id:str='pw-lora'

class Document(BaseModel):
    title:str=Field(min_length=1,max_length=160)
    text:str=Field(min_length=1,max_length=12000)
    question:str|None=Field(None,max_length=512)
    answer:str|None=Field(None,max_length=256)

class Control(BaseModel):
    question:str=Field(min_length=1,max_length=512)
    answer:str=Field(min_length=1,max_length=256)

class Edit(BaseModel):
    expected_version:str|None=None
    controls:list[Control]|None=Field(None,min_length=2,max_length=2)
    new_content:str=Field(min_length=1,max_length=12000)
    new_answer:str=Field(min_length=1,max_length=256)
    question:str|None=Field(None,max_length=512)

class Query(BaseModel):
    query:str=Field(min_length=1,max_length=512)
    unit_id:str|None=None
    version_id:str|None=None

class Version(BaseModel):
    target_version_id:str

@app.exception_handler(KeyError)
@app.exception_handler(ValueError)
def invalid(request,exc):
    return JSONResponse({'detail':str(exc)},status_code=404 if isinstance(exc,KeyError) else 422)

@app.get('/')
def index():
    return FileResponse(Path(__file__).with_name('index.html'))

@app.get('/api/health')
def health():
    import torch
    return dict(status='ok',gpu=torch.cuda.is_available(),models=MODELS,compilers=COMPILERS)

@app.post('/api/sessions')
def create(req:Selection):
    return asdict(wb.create_session(**req.model_dump()))

@app.post('/api/sessions/{sid}/documents')
def ingest(sid:str,req:Document):
    return wb.ingest_text(sid,**req.model_dump())

@app.post('/api/sessions/{sid}/units/{uid}/edit')
def edit(sid:str,uid:str,req:Edit):
    return wb.edit_unit(sid,unit_id=uid,**req.model_dump())

@app.post('/api/sessions/{sid}/query')
def query(sid:str,req:Query):
    return wb.query(sid,**req.model_dump())

@app.post('/api/sessions/{sid}/rollback')
def rollback(sid:str,req:Version):
    return wb.rollback(sid,req.target_version_id)

@app.post('/api/sessions/{sid}/units/{uid}/deactivate')
def deactivate(sid:str,uid:str):
    return wb.deactivate(sid,uid)

@app.get('/api/sessions/{sid}/state')
def state(sid:str):
    return wb.state(sid)
