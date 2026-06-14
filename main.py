"""
server.py — Backend FastAPI untuk Local LLM Chat
Jalankan: uvicorn server:app --host 0.0.0.0 --port 8000
"""

import os
import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List

# ── Konfigurasi ────────────────────────────────────────────────────────────
MODEL_PATH = "./output/finetuned_model/merged_model"  # ← sesuaikan path model kamu

app = FastAPI()




app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load Model ─────────────────────────────────────────────────────────────
print(f"Loading model dari: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
model.eval()
print("✓ Model siap!")

# ── Schema ─────────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str       # "user" atau "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: List[Message]
    max_new_tokens: int = 1024   # ← naikkan dari 512 ke 1024
    temperature: float = 0.7

# ── Endpoint ───────────────────────────────────────────────────────────────
@app.post("/chat")
def chat(req: ChatRequest):
    messages = [{"role": m.role, "content": m.content} for m in req.messages]

    # Tambah system prompt
    full_messages = [
        {
            "role": "system",
            "content": (
                "Kamu adalah asisten AI yang membantu. "
                "Jawab pertanyaan dengan jelas, akurat, dan berempati. "
                "Jika tidak mengetahui jawaban, katakan 'Saya tidak mengetahuinya'."
            )
        }
    ] + messages

    text = tokenizer.apply_chat_template(
        full_messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            top_p=0.9,
            do_sample=True,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.eos_token_id,
        )

    response = tokenizer.decode(
        output_ids[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True
    ).strip()

    return {"response": response}

@app.get("/health")
def health():
    return {"status": "ok"}

# Serve frontend
app.mount("/", StaticFiles(directory=".", html=True), name="static")
