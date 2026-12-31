import os
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parent
MODEL = os.getenv('RAG_MODEL', 'qwen3.5:4b')
LLM_URL = os.getenv('OLLAMA_URL', 'http://127.0.0.1:11434')
app = FastAPI(title='หอหนังสือริมคลอง · RAG')

documents = []
for path in sorted((ROOT / 'docs').glob('*.md')):
    heading, body = path.read_text(encoding='utf-8-sig').split('\n', 1)
    documents.append({'id': path.stem, 'title': heading.lstrip('# '), 'body': body.strip()})
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4))
index = vectorizer.fit_transform([item['title'] + ' ' + item['body'] for item in documents])

class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)

@app.get('/', include_in_schema=False)
def home():
    return FileResponse(ROOT / 'index.html')

@app.get('/sources')
def sources():
    return documents

@app.post('/ask')
def ask(request: Question):
    scores = (index @ vectorizer.transform([request.question]).T).toarray().ravel()
    selected = [documents[i] for i in scores.argsort()[::-1][:3] if scores[i] >= .055]
    if not selected:
        return {'answer': 'ไม่พบข้อมูลในเอกสารของหอหนังสือ', 'sources': [], 'model': MODEL}
    context = '\n\n'.join(f"[{n}] {doc['title']}\n{doc['body']}" for n, doc in enumerate(selected, 1))
    system = (
        'คุณเป็นผู้ช่วยหอหนังสือริมคลอง ตอบสั้นและเป็นภาษาไทย อ้างเฉพาะเนื้อหาจากเอกสารที่ให้ '
        'ใส่หมายเลขอ้างอิงเช่น [1] หลังข้อเท็จจริง หากไม่มีคำตอบในเอกสารให้ตอบว่าไม่พบข้อมูล ห้ามเดา'
    )
    try:
        response = httpx.post(f'{LLM_URL.rstrip("/")}/api/chat', json={
            'model': MODEL, 'stream': False, 'think': False,
            'options': {'temperature': 0, 'num_ctx': 2048, 'num_predict': 220},
            'messages': [
                {'role': 'system', 'content': system},
                {'role': 'user', 'content': f'เอกสารอ้างอิง:\n{context}\n\nคำถาม:\n{request.question}'}
            ],
        }, timeout=150)
        response.raise_for_status()
        answer = response.json()['message']['content'].strip()
        if not answer:
            raise ValueError('Empty LLM output')
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        raise HTTPException(503, detail='ติดต่อโมเดล Ollama ไม่สำเร็จ ตรวจว่าเซิร์ฟเวอร์และโมเดลพร้อม') from exc
    return {'answer': answer, 'sources': [{'title': doc['title'], 'id': doc['id']} for doc in selected], 'model': MODEL}
