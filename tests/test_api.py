from fastapi.testclient import TestClient  
from src.api import app  
  
client = TestClient(app)  
  
def test_health():  
    response = client.get('/health')  
    assert response.status_code == 200  
    assert response.json() == {'status': 'healthy'}  
  
def test_predict_risk():  
    response = client.post('/predict-risk', json={'order_id': 'ORD000266'})  
    assert response.status_code == 200  
    data = response.json()  
    assert 'refund_probability' in data  
    assert 'is_risky' in data  
    resp_404 = client.post('/predict-risk', json={'order_id': 'ORD999999'})  
    assert resp_404.status_code == 404  
  
def test_triage():  
    response = client.post('/triage', json={'message': 'My order was very late and delayed.'})  
    assert response.status_code == 200  
    assert response.json()['category'] == 'Late Delivery'  
  
def test_ask():  
    response = client.post('/ask', json={'message': 'Hi, I am Karan from Pune.', 'session_id': 'test_session'})  
    assert response.status_code == 200  
    data = response.json()  
    assert 'response' in data  
    assert 'answer' in data['response']  
