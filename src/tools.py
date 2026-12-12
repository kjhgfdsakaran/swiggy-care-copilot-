import re
import pandas as pd
from src.predict import predict_one
from src.rag import retrieve

def get_order_details(order_id):
    """Validates order ID and retrieves order details from CSV."""
    if not re.match(r'^ORD\d{6}$', order_id):
        return {"error": "Invalid order ID format. Expected ORD followed by 6 digits."}
    
    df = pd.read_csv('data/processed/orders_clean.csv')
    order = df[df['order_id'] == order_id]
    
    if order.empty:
        return {"error": f"Order ID {order_id} not found."}
    
    row = order.iloc[0]
    delay = int(row['actual_delivery_min'] - row['promised_eta_min'])
    
    return {
        "order_id": order_id,
        "city": row['city'],
        "payment_mode": row['payment_mode'],
        "promised_eta_min": int(row['promised_eta_min']),
        "actual_delivery_min": int(row['actual_delivery_min']),
        "delay_min": delay,
        "order_value_inr": float(row['order_value_inr']),
        "membership_level": row['membership_level']
    }

def check_delay_compensation(order_id):
    """Calculates compensation based on delivery delay policy P01."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    
    delay = details['delay_min']
    if delay >= 60:
        comp = 100
    elif delay >= 30:
        comp = 50
    else:
        comp = 0
    
    return {
        "order_id": order_id,
        "delay_min": delay,
        "compensation_inr": comp,
        "policy_id": "P01"
    }

def predict_refund_risk(order_id):
    """Predicts refund risk probability for an order."""
    details = get_order_details(order_id)
    if "error" in details:
        return details
    
    df = pd.read_csv('data/processed/orders_clean.csv')
    row = df[df['order_id'] == order_id].iloc[0].to_dict()
    from src.predict import RISK_THRESHOLD
    prob = predict_one(row)
    
    return {
        "order_id": order_id,
        "risk_probability": prob,
        "threshold": RISK_THRESHOLD,
        "risk_flag": bool(prob >= RISK_THRESHOLD)
    }

def search_policy(query):
    """Searches for policy information."""
    results = retrieve(query, k=3)
    return [{"policy_id": res["policy_id"], "text": res["text"], "score": res["score"]} for res in results]
