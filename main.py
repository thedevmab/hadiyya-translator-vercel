from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import tempfile
import threading
from typing import Optional
import urllib.request

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel, Field
from sacremoses import MosesDetokenizer, MosesPunctNormalizer
import sentencepiece as spm

MODEL_ID = "mabitechs/Hadiya_English_languageModel"
TOKENIZER_DIR = Path(__file__).resolve().parent / "model_onnx"
CACHE_DIR = Path(os.getenv("ONNX_CACHE_DIR", str(Path(tempfile.gettempdir()) / "hadiyya_onnx_fp16")))
HF_BASE_URL = f"https://huggingface.co/{MODEL_ID}/resolve/main"

MODEL_PARTS = {
    "encoder_fp16.onnx": (
        ["encoder_fp16.onnx.part0", "encoder_fp16.onnx.part1", "encoder_fp16.onnx.part2"],
        104143694,
    ),
    "decoder_fp16.onnx": (
        [
            "decoder_fp16.onnx.part0",
            "decoder_fp16.onnx.part1",
            "decoder_fp16.onnx.part2",
            "decoder_fp16.onnx.part3",
        ],
        182676279,
    ),
}

EOS_TOKEN_ID = 0
UNK_TOKEN_ID = 1
PAD_TOKEN_ID = 64109
DECODER_START_TOKEN_ID = 64109
MAX_SOURCE_LENGTH = 128

_lock = threading.Lock()
_state = None


def _ensure_file(filename: str) -> Path:
    """Download and assemble a chunked ONNX file into CACHE_DIR once per container."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dest = CACHE_DIR / filename
    parts, expected_size = MODEL_PARTS[filename]
    if dest.exists() and dest.stat().st_size == expected_size:
        return dest

    tmp_path = CACHE_DIR / f".{filename}.part"
    with open(tmp_path, "wb") as out:
        for part_name in parts:
            url = f"{HF_BASE_URL}/{part_name}"
            req = urllib.request.Request(url, headers={"User-Agent": "hadiyya-translator-api/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)

    actual_size = tmp_path.stat().st_size
    if actual_size != expected_size:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded {filename} size mismatch: expected {expected_size}, got {actual_size}"
        )

    os.replace(tmp_path, dest)
    return dest


def _load_runtime():
    """Load FP16 ONNX encoder/decoder and SentencePiece/Moses tokenizer once."""
    global _state
    if _state is not None:
        return _state

    with _lock:
        if _state is not None:
            return _state

        with ThreadPoolExecutor(max_workers=2) as pool:
            enc_fut = pool.submit(_ensure_file, "encoder_fp16.onnx")
            dec_fut = pool.submit(_ensure_file, "decoder_fp16.onnx")
            enc_path = enc_fut.result()
            dec_path = dec_fut.result()

        with open(TOKENIZER_DIR / "vocab.json", encoding="utf-8") as f:
            vocab = json.load(f)
        id_to_tok = {int(v): k for k, v in vocab.items()}

        sp_src = spm.SentencePieceProcessor()
        sp_src.Load(str(TOKENIZER_DIR / "source.spm"))

        mpn = MosesPunctNormalizer(lang="en")
        mdetok = MosesDetokenizer(lang="mul")

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        enc_sess = ort.InferenceSession(
            str(enc_path),
            opts,
            providers=["CPUExecutionProvider"],
        )
        dec_sess = ort.InferenceSession(
            str(dec_path),
            opts,
            providers=["CPUExecutionProvider"],
        )

        _state = {
            "vocab": vocab,
            "id_to_tok": id_to_tok,
            "sp_src": sp_src,
            "mpn": mpn,
            "mdetok": mdetok,
            "enc_sess": enc_sess,
            "dec_sess": dec_sess,
        }
        return _state


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)
    return np.log(np.clip(probs, 1e-30, None))


def _encode(text: str, state: dict) -> list[int]:
    normalized = state["mpn"].normalize(text)
    pieces = state["sp_src"].EncodeAsPieces(normalized)
    vocab = state["vocab"]
    ids = [vocab.get(p, UNK_TOKEN_ID) for p in pieces][: MAX_SOURCE_LENGTH - 1]
    ids.append(EOS_TOKEN_ID)
    return ids


def _decode(token_ids: list[int], state: dict) -> str:
    id_to_tok = state["id_to_tok"]
    tokens = [
        id_to_tok.get(int(tok_id), "<unk>")
        for tok_id in token_ids
        if int(tok_id) not in (EOS_TOKEN_ID, PAD_TOKEN_ID)
    ]
    joined = "".join(tokens).replace("\u2581", " ").strip()
    return state["mdetok"].detokenize(joined.split())


def translate_english_to_hadiyyisa(
    english_text: str,
    max_new_tokens: int = 128,
    num_beams: int = 4,
) -> str:
    text = (english_text or "").strip()
    if not text:
        return ""

    state = _load_runtime()
    input_ids = np.array([_encode(text, state)], dtype=np.int64)
    attention_mask = np.ones_like(input_ids, dtype=np.int64)

    enc_hidden = state["enc_sess"].run(
        None,
        {"input_ids": input_ids, "attention_mask": attention_mask},
    )[0]

    beams = [([DECODER_START_TOKEN_ID], 0.0)]
    completed = []

    for _ in range(max_new_tokens):
        if not beams:
            break

        dec_inp = np.array([b[0] for b in beams], dtype=np.int64)
        enc_h = np.repeat(enc_hidden, len(beams), axis=0)
        enc_m = np.repeat(attention_mask, len(beams), axis=0)

        logits = state["dec_sess"].run(
            None,
            {
                "decoder_input_ids": dec_inp,
                "encoder_hidden_states": enc_h,
                "encoder_attention_mask": enc_m,
            },
        )[0]
        last_logits = logits[:, -1, :].copy()
        last_logits[:, PAD_TOKEN_ID] = -1e9
        next_lp = _log_softmax(last_logits)

        candidates = []
        for idx, (seq, score) in enumerate(beams):
            lp = next_lp[idx]
            top_k = np.argpartition(lp, -num_beams)[-num_beams:]
            for tok_id in top_k:
                tid = int(tok_id)
                new_seq = seq + [tid]
                new_score = score + float(lp[tid])
                if tid == EOS_TOKEN_ID:
                    completed.append((new_seq, new_score / max(1, len(new_seq) - 1)))
                else:
                    candidates.append((new_seq, new_score))

        candidates.sort(key=lambda item: item[1], reverse=True)
        beams = candidates[:num_beams]

        if len(completed) >= num_beams and beams:
            best_completed = max(c[1] for c in completed)
            best_active = max(b[1] / max(1, len(b[0])) for b in beams)
            if best_completed >= best_active:
                break

    best_seq = max(completed, key=lambda item: item[1])[0] if completed else beams[0][0]
    return _decode(best_seq, state)


app = FastAPI(title="English to Hadiyyisa Translation API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranslationRequest(BaseModel):
    text: Optional[str] = None
    english_text: Optional[str] = None
    max_new_tokens: int = Field(default=128, ge=1, le=256)
    num_beams: int = Field(default=4, ge=1, le=8)


@app.get("/", response_class=HTMLResponse)
def home():
    return """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>English to Hadiyyisa Translator</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 720px; margin: 48px auto; padding: 0 20px; background: #f8fafc; color: #0f172a; }
    .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 24px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05); }
    textarea { width: 100%; box-sizing: border-box; padding: 12px; font-size: 16px; border: 1px solid #cbd5e1; border-radius: 8px; resize: vertical; min-height: 110px; }
    button { margin-top: 12px; padding: 10px 20px; font-size: 16px; font-weight: 600; color: #fff; background: #2563eb; border: none; border-radius: 8px; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .output { margin-top: 18px; padding: 14px; background: #f1f5f9; border-radius: 8px; min-height: 48px; font-size: 17px; white-space: pre-wrap; }
    .status { margin-top: 8px; font-size: 13px; color: #475569; }
    code { background: #f1f5f9; padding: 2px 6px; border-radius: 4px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>English to Hadiyyisa Translator</h1>
    <p class="status">API endpoint: <code>POST /api/translate</code> · <a href="/docs">OpenAPI Docs</a></p>
    <textarea id="inputText" placeholder="Enter English text...">Hello, how are you?</textarea>
    <button id="translateBtn" onclick="translateText()">Translate</button>
    <div class="status" id="status"></div>
    <div class="output" id="output"></div>
  </div>
  <script>
    async function translateText() {
      const text = document.getElementById("inputText").value.trim();
      const btn = document.getElementById("translateBtn");
      const status = document.getElementById("status");
      const output = document.getElementById("output");
      if (!text) { status.textContent = "Please enter some English text."; return; }
      btn.disabled = true;
      status.textContent = "Translating...";
      output.textContent = "";
      try {
        const res = await fetch("/api/translate", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text })
        });
        const data = await res.json();
        if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
        output.textContent = data.translation;
        status.textContent = "Done";
      } catch (err) {
        status.textContent = "Error: " + err.message;
      } finally {
        btn.disabled = false;
      }
    }
  </script>
</body>
</html>"""


@app.get("/health")
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "engine": "onnxruntime-fp16",
        "model": MODEL_ID,
    }


@app.post("/translate")
@app.post("/api/translate")
def translate_api(payload: TranslationRequest):
    raw_text = payload.text if payload.text is not None else payload.english_text
    text = (raw_text or "").strip()
    if not text:
        raise HTTPException(
            status_code=400,
            detail="Please provide a non-empty 'text' (or 'english_text') field.",
        )

    translation = translate_english_to_hadiyyisa(
        text,
        max_new_tokens=payload.max_new_tokens,
        num_beams=payload.num_beams,
    )
    return {
        "english_text": text,
        "hadiyyisa_translation": translation,
        "translation": translation,
    }
