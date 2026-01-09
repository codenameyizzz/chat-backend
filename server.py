import os
import threading
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM, TextIteratorStreamer

MODEL_PATH = os.environ.get("MODEL_PATH", r"C:\models\qwen2.5-1.5b-instruct")

app = FastAPI()

# CORS untuk frontend Next.js
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load tokenizer + model
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=True)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    device_map="auto",
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
)
model.eval()

# Pastikan ada pad_token_id (untuk beberapa model instruct, pad bisa diset ke eos)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id


class ChatReq(BaseModel):
    # [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}, ...]
    messages: List[Dict[str, str]]
    max_new_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.05
    # optional: override system prompt kalau mau
    system: Optional[str] = None


DEFAULT_SYSTEM_PROMPT = (
    "Kamu adalah asisten AI yang membantu. "
    "Selalu jawab dalam Bahasa Indonesia. "
    "Jawab jelas dan langsung. "
    "Jangan menulis label seperti 'User:' atau 'Assistant:'."
)


def build_prompt(messages: List[Dict[str, str]], system_prompt: str) -> str:
    """
    Pakai chat template bawaan tokenizer Qwen (instruct).
    add_generation_prompt=True => model tahu harus melanjutkan sebagai assistant.
    """
    msgs: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

    # rapikan role agar hanya system/user/assistant
    for m in messages:
        role = (m.get("role") or "").strip().lower()
        content = (m.get("content") or "").strip()

        if not content:
            continue  # buang pesan kosong (placeholder)

        if role not in ("system", "user", "assistant"):
            # fallback kalau role aneh
            role = "user"

        # kita tidak butuh system dari client; system sudah di-set di depan
        if role == "system":
            continue

        msgs.append({"role": role, "content": content})

    prompt = tokenizer.apply_chat_template(
        msgs,
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt


@app.post("/chat/stream")
def chat_stream(req: ChatReq):
    system_prompt = req.system.strip() if req.system else DEFAULT_SYSTEM_PROMPT
    prompt = build_prompt(req.messages, system_prompt)

    inputs = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True
    )

    gen_kwargs: Dict[str, Any] = dict(
        **inputs,
        max_new_tokens=req.max_new_tokens,
        do_sample=True,
        temperature=req.temperature,
        top_p=req.top_p,
        repetition_penalty=req.repetition_penalty,
        streamer=streamer,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    t = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    t.start()

    def iterator():
        for token_text in streamer:
            yield token_text

    return StreamingResponse(iterator(), media_type="text/plain; charset=utf-8")


# (Opsional) endpoint health check biar gampang debug
@app.get("/health")
def health():
    return {
        "ok": True,
        "model_path": MODEL_PATH,
        "device": str(next(model.parameters()).device),
        "dtype": str(next(model.parameters()).dtype),
    }
