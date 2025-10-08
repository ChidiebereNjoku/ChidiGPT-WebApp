# app.py
from flask import Flask, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os
import re
import logging

logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

# CONFIG: either set MODEL_PATH to a local merged model folder or HF_REPO to a Hugging Face repo id
MODEL_PATH = os.environ.get("MODEL_PATH", None)       # e.g. "C:/Users/chide/Desktop/merged_qwen_model"
HF_REPO = os.environ.get("HF_REPO", "chidexnj/Qwen-FinedTuned-1.8B")  # your HF repo id
HF_TOKEN = os.environ.get("HF_TOKEN", None)           # set if repo is private / rate-limit helps
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
logging.info(f"Device: {DEVICE}")

load_from = MODEL_PATH if MODEL_PATH else HF_REPO
logging.info(f"Loading model from: {load_from}")

tokenizer = AutoTokenizer.from_pretrained(load_from, trust_remote_code=True, use_fast=False, revision=None, **({"token": HF_TOKEN} if HF_TOKEN else {}))
model = AutoModelForCausalLM.from_pretrained(
    load_from,
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    device_map="auto" if DEVICE == "cuda" else None,
    trust_remote_code=True,
    **({"use_auth_token": HF_TOKEN} if HF_TOKEN else {})
)
model.eval()

# Very small sandbox context. For production, use session ids + DB.
context = ""

def generate_response(question: str, context: str) -> str:
    prompt = f"You are a helpful assistant.\n\nConversation history:\n{context}\n\nUser: {question}\nAssistant:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )
    decoded = tokenizer.decode(output[0], skip_special_tokens=True)
    # Remove the prompt part
    reply = decoded.replace(prompt, "").strip()
    # basic cleanup: remove markdown bold/italic patterns if you want
    reply = re.sub(r"\*{1,3}(.+?)\*{1,3}", r"\1", reply)
    return reply

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "device": DEVICE})

@app.route("/chat", methods=["POST"])
def chat():
    global context
    data = request.get_json(force=True)
    question = data.get("question", "")
    if not question:
        return jsonify({"response": ""})
    # Append to context
    context += f"\nUser: {question}"
    answer = generate_response(question, context)
    # Append assistant to context so conversation grows
    context += f"\nAssistant: {answer}"
    return jsonify({"response": answer})

if __name__ == "__main__":
    # For local testing. In Modal you'll use their web endpoint runner (below).
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
