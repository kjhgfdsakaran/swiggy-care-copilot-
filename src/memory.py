import re
import numpy as np
from src.text import encode_texts
from src.rag import cosine_sim

class Memory:
  MAX_CONTEXT_TOKENS=150
  def __init__(self):
    self.buffer=[]
    self.facts={'customer_name':None,'customer_city':None,'last_order_id':None}
    self.vector_memory=[]
    self.turn_count=0
  def add_turn(self,role,text):
    self.buffer.append({'role':role,'text':text})
    if role=='user':
      self.turn_count+=1
      self._extract_facts(text)
      emb=encode_texts([text])[0]
      self.vector_memory.append({'turn':self.turn_count,'text':text,'embedding':emb})
  def _extract_facts(self,text):
    m1=re.search(r"I am ([A-Z][a-z]+)|My name is ([A-Z][a-z]+)",text,re.I)
    if m1:self.facts['customer_name']=m1.group(1) or m1.group(2)
    m2=re.search(r"from ([A-Z][a-z]+)",text,re.I)
    if m2:self.facts['customer_city']=m2.group(1)
    m3=re.search(r"ORD\d{6}",text,re.I)
    if m3:self.facts['last_order_id']=m3.group(0).upper()
  def recall(self,query,k=2):
    if not self.vector_memory:return []
    q_emb=encode_texts([query])[0]
    scores=[]
    for item in self.vector_memory[:-1]:
      sim=cosine_sim(q_emb,item['embedding'])
      scores.append({'turn':item['turn'],'text':item['text'],'score':sim})
    scores.sort(key=lambda x:x['score'],reverse=True)
    return scores[:k]
  def history_for_prompt(self):
    res=[]
    words=0
    for t in reversed(self.buffer):
      w=len(t['text'].split())
      if words+w>self.MAX_CONTEXT_TOKENS:break
      res.insert(0,t)
      words+=w
    return res
