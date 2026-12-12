import pytest
from src.tools import get_order_details, check_delay_compensation, predict_refund_risk, search_policy
from src.memory import Memory
from src.agent import run_agent

def test_tools():
  res = get_order_details("ORD000266")
  assert "error" not in res
  assert res["city"] == "Bengaluru"
  comp = check_delay_compensation("ORD000266")
  assert comp["compensation_inr"] == 100
  risk = predict_refund_risk("ORD000266")
  assert "risk_probability" in risk
  pol = search_policy("UPI refund timeline")
  assert len(pol) > 0

def test_memory():
  mem = Memory()
  mem.add_turn("user", "Hi I am Rahul from Mumbai with order ORD000123")
  assert mem.facts["customer_name"] == "Rahul"
  assert mem.facts["customer_city"] == "Mumbai"
  assert mem.facts["last_order_id"] == "ORD000123"
  assert len(mem.history_for_prompt()) == 1

def test_agent_validation():
  sess = Memory()
  res1 = run_agent("", sess)
  assert "Please provide" in res1["answer"]
  res2 = run_agent("Where is ORD00026?", sess)
  assert "Invalid order ID format" in res2["answer"]

def test_agent_order():
  sess = Memory()
  res = run_agent("ORD000266 was very late", sess)
  assert len(res["trace"]) >= 2
