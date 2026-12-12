import time
from src.predict import RISK_THRESHOLD
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.predict import predict_one, predict_batch
from src.agent import run_agent
from src.memory import Memory
from src.data import read_orders
from src.text import classify_ticket

app = FastAPI(title='Swiggy Care Copilot API')
ORDERS_CACHE = read_orders('data/processed/orders_clean.csv')
SESSION_STORE: dict = {}

class PredictRequest(BaseModel):
    order_id: str

class TriageRequest(BaseModel):
    message: str

class AgentChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = 'default'

@app.get('/health')
def health_check():
    return {'status': 'healthy'}

@app.post('/predict-risk')
def predict_risk(req: PredictRequest):
    if not req.order_id or not req.order_id.strip():
        raise HTTPException(status_code=400, detail='Invalid order ID')
    df = ORDERS_CACHE
    match = df[df['order_id'] == req.order_id]
    if match.empty:
        raise HTTPException(status_code=404, detail='Order not found')
    prob = predict_one(match.iloc[0].to_dict())
    is_risky = bool(prob >= RISK_THRESHOLD)
    return {
        'order_id': req.order_id,
        'refund_probability': float(prob),
        'threshold': float(RISK_THRESHOLD),
        'is_risky': is_risky,
        'flag': is_risky
    }

@app.post('/triage')
def triage_ticket(req: TriageRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail='Message cannot be empty')
    cat, conf = classify_ticket(req.message)
    category_title = cat.replace('_', ' ').title()
    return {
        'message': req.message,
        'category': category_title,
        'confidence': float(conf)
    }

@app.post('/ask')
def agent_ask(req: AgentChatRequest):
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail='Message cannot be empty')
    session_id = req.session_id or 'default'
    if session_id not in SESSION_STORE:
        SESSION_STORE[session_id] = Memory()
    response = run_agent(req.message, SESSION_STORE[session_id])
    return {
        'session_id': session_id,
        'response': response,
        'answer': response.get('answer'),
        'trace': response.get('trace')
    }
