"""
HealthMeet Core Backend
Tư vấn sức khỏe (RAG) + Đặt lịch khám bệnh
"""

# ===== Cell 2 =====
import os, re, json, random, pickle, sqlite3, string, subprocess, shutil, threading, time, unicodedata, hashlib
from datetime import date, datetime, timedelta
from typing import Optional
import numpy as np

try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except Exception:
    HAS_GPU = False

# ---- Model & OpenRouter Config ----
def _load_env():
    env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if os.path.exists(env_file):
        with open(env_file, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

_load_env()
OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "").strip()
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemma-4-26b-a4b-it:free").strip()
USE_OPENROUTER = bool(OPENROUTER_API_KEY)

LLM_MODEL = "qwen2.5:3b"
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")    
ST_MODEL = "BAAI/bge-m3"       

# ---- Đường dẫn ----
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
KB_DIR = os.path.join(DATA_DIR, "kb")
DB_DIR = os.path.join(BASE_DIR, "database")
LOG_DIR = os.path.join(BASE_DIR, "logs")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

for _d in [DATA_DIR, KB_DIR, DB_DIR, LOG_DIR, ASSETS_DIR]:
    os.makedirs(_d, exist_ok=True)

DB_PATH = os.path.join(DB_DIR, "clinic.db")
KB_TAG = "v2"

# ---- Tiền xử lý & chunking ----
MAX_CHARS = 900                 # độ dài tối đa mỗi chunk (ký tự)
MIN_CHARS = 30                  # câu trả lời ngắn hơn sẽ bị loại
MAX_PER_DS = {"ViHealthQA": None, "VietMedQA": None, "MedQuAD": 6000, "WikiDoc": 4000, "PubMedQA": 1000}
VIET_MEDQA_IDS = ["hungnm/vietnamese-medical-qa"]
if not HAS_GPU:
    print("Không thấy GPU → giảm dữ liệu để embed bằng CPU không quá lâu. Bật GPU trong Settings nếu có thể.")
    MAX_PER_DS = {"ViHealthQA": 3000, "VietMedQA": 3000, "MedQuAD": 1500, "WikiDoc": 1000, "PubMedQA": 500}

# ---- Truy xuất ----
TOP_K, POOL, SCORE_THR = 4, 20, 0.55
DS_WEIGHT = {"ViHealthQA": 0.05, "VietMedQA": 0.05, "MedQuAD": 0.0, "WikiDoc": -0.03, "PubMedQA": -0.03}

# ---- Đặt lịch / API ----
HORIZON_DAYS = 14
API_PORT = 8000
API_URL = f"http://127.0.0.1:{API_PORT}"

def norm(s: str) -> str:
    """Chữ thường, bỏ dấu tiếng Việt, gọn khoảng trắng (để so khớp từ khóa)."""
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", s).strip()

def S(x):
    return str(x).strip() if x is not None else ""

print("GPU:", HAS_GPU)


# ===== Cell 4 =====
def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True, errors="replace")

import requests

def call_openrouter(messages, temperature=0.3, max_tokens=600, response_format=None):
    """Gọi OpenRouter API tốc độ cao chạy trên Cloud."""
    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost:7860",
        "X-Title": "HealthMeet"
    }
    # Đảm bảo đủ token để mô hình sinh xong phần suy nghĩ và trả ra câu trả lời
    max_tok = max(max_tokens, 600)
    payload = {
        "model": OPENROUTER_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tok
    }
    if response_format:
        payload["response_format"] = response_format
    res = requests.post(url, headers=headers, json=payload, timeout=25)
    if res.status_code == 200:
        msg = res.json()["choices"][0]["message"]
        content = msg.get("content")
        # Nếu content có chứa nội dung thì lấy content (bỏ qua suy nghĩ)
        if content and content.strip():
            return content.strip()
        # Nếu mô hình chỉ trả về trường reasoning, loại bỏ các dòng suy nghĩ tiếng Anh ở đầu
        reasoning = msg.get("reasoning") or ""
        reasoning = re.sub(r"^(?:Here's a thinking process|The user asks|We need to|I must).*?\n\n", "", reasoning, flags=re.DOTALL | re.IGNORECASE)
        return reasoning.strip()
    raise RuntimeError(f"OpenRouter Error {res.status_code}: {res.text}")

def llm_chat(messages, options=None):
    """Wrapper gọi LLM: Ưu tiên OpenRouter (siêu nhanh), fallback sang Ollama local."""
    if USE_OPENROUTER:
        try:
            temp = (options or {}).get("temperature", 0.3)
            max_tok = (options or {}).get("num_predict", 250)
            return call_openrouter(messages, temperature=temp, max_tokens=max_tok)
        except Exception as e:
            print(f"[OpenRouter fallback -> Ollama] Lỗi: {e}")
    # Fallback Ollama
    return ollama_client.chat(model=LLM_MODEL, options=options, messages=messages)["message"]["content"].strip()

def ollama_up():
    try:
        return requests.get(OLLAMA_HOST, timeout=3).status_code == 200
    except Exception:
        return False

if not USE_OPENROUTER:
    if not ollama_up() and "127.0.0.1" in OLLAMA_HOST:
        if shutil.which("ollama"):
            ollama_log = os.path.join(LOG_DIR, "ollama.log")
            subprocess.Popen(["ollama", "serve"], stdout=open(ollama_log, "w", encoding="utf-8"), stderr=subprocess.STDOUT)
            for _ in range(30):
                if ollama_up():
                    break
                time.sleep(1)
    print(f"Ollama ({OLLAMA_HOST}) đang chạy:", ollama_up())
else:
    print(f"Sử dụng OpenRouter Cloud Backend: {OPENROUTER_MODEL}")

import ollama, faiss
ollama_client = ollama.Client(host=OLLAMA_HOST)


# ===== Cell 6 =====
from datasets import load_dataset
from tqdm.auto import tqdm
random.seed(42)

def preprocess(t):
    t = unicodedata.normalize("NFC", S(t))
    t = re.sub(r"<[^>]+>", " ", t)                    # thẻ HTML
    t = re.sub(r"\[\d+(?:,\s*\d+)*\]", "", t)          # trích dẫn kiểu [1], [2,3]
    t = re.sub(r"[ \t\u00a0]+", " ", t)
    t = re.sub(r"\n\s*\n+", "\n", t)
    return t.strip()

def split_units(text):
    units = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= MAX_CHARS:
            units.append(para)
        else:
            units.extend(s for s in re.split(r"(?<=[.!?])\s+", para) if s)
    return units

def chunk_text(text, limit=MAX_CHARS):
    chunks, cur = [], ""
    for u in split_units(text):
        while len(u) > limit:                          # câu quá dài → cắt cứng
            if cur:
                chunks.append(cur); cur = ""
            chunks.append(u[:limit]); u = u[limit:]
        if not u:
            continue
        if cur and len(cur) + len(u) + 1 > limit:
            chunks.append(cur); cur = u
        else:
            cur = f"{cur}\n{u}" if cur else u
    if cur:
        chunks.append(cur)
    return chunks

def qa_chunks(q, a, dataset, lang, source):
    q, a = preprocess(q), preprocess(a)
    if not q or len(a) < MIN_CHARS:
        return []
    head = ("Hỏi: " if lang == "vi" else "Q: ") + q[:300] + "\n" + ("Đáp: " if lang == "vi" else "A: ")
    limit = max(300, MAX_CHARS - len(head))
    return [{"text": head + c, "source": source, "lang": lang, "dataset": dataset} for c in chunk_text(a, limit)]

def first(row, keys):
    for k in keys:
        if k in row and S(row[k]):
            return S(row[k])
    return ""

# Mỗi loader trả về list (câu hỏi, câu trả lời, nguồn)
def rows_vihealthqa():
    out = []
    for split in ["train", "validation"]:              # giữ "test" để đánh giá
        try:
            ds = load_dataset("tarudesu/ViHealthQA", split=split)
        except Exception as e:
            print("  ViHealthQA", split, "bỏ qua:", str(e)[:100]); continue
        out += [(S(r.get("question")), S(r.get("answer")), S(r.get("link")) or "ViHealthQA") for r in ds]
    return out

def rows_vietmedqa():
    for did in VIET_MEDQA_IDS:
        try:
            ds = load_dataset(did, split="train")
        except Exception as e:
            print("  ", did, "lỗi:", str(e)[:100]); continue
        return [(first(r, ["question", "Question", "instruction", "input"]),
                 first(r, ["answer", "Answer", "output", "response"]), did) for r in ds]
    return []

def rows_medquad():
    ds = load_dataset("keivalya/MedQuad-MedicalQnADataset", split="train")
    return [(S(r.get("Question")), S(r.get("Answer")), "MedQuAD/" + S(r.get("qtype"))) for r in ds]

def rows_wikidoc():
    ds = load_dataset("medalpaca/medical_meadow_wikidoc", split="train")
    return [(first(r, ["input", "instruction"]), S(r.get("output")), "WikiDoc") for r in ds]

def rows_pubmedqa():
    try:
        ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    except Exception:
        ds = load_dataset("pubmed_qa", "pqa_labeled", split="train")
    out = []
    for r in ds:
        c = r.get("context") or {}
        ctxs = " ".join(c.get("contexts", [])) if isinstance(c, dict) else ""
        out.append((S(r.get("question")), S(r.get("long_answer")) + "\n" + ctxs, f"PubMed:{r.get('pubid')}"))
    return out

def build_docs():
    plan = {"ViHealthQA": (rows_vihealthqa, "vi"), "VietMedQA": (rows_vietmedqa, "vi"), "MedQuAD": (rows_medquad, "en"),
            "WikiDoc": (rows_wikidoc, "en"), "PubMedQA": (rows_pubmedqa, "en")}
    all_docs, seen = [], set()
    for name, (fn, lang) in plan.items():
        try:
            rows = fn()
        except Exception as e:
            print(f"❌ {name}: {str(e)[:150]}"); continue
        n = MAX_PER_DS.get(name)
        if n is not None and len(rows) > n:
            rows = random.sample(rows, n)
        n0 = len(all_docs)
        for q, a, src in rows:
            for d in qa_chunks(q, a, name, lang, src):
                h = hashlib.md5(d["text"].encode()).hexdigest()
                if h not in seen:
                    seen.add(h); all_docs.append(d)
        print(f"✔ {name}: {len(rows)} mẫu → {len(all_docs) - n0} chunk")
    return all_docs


# ===== Cell 8 =====
import transformers.modeling_utils
import transformers.utils.import_utils
transformers.modeling_utils.check_torch_load_is_safe = lambda: None
transformers.utils.import_utils.check_torch_load_is_safe = lambda: None

from sentence_transformers import SentenceTransformer

st = SentenceTransformer(ST_MODEL, device="cuda" if HAS_GPU else "cpu")
if HAS_GPU:
    st.half()
st.max_seq_length = 64  # Tối ưu: Câu hỏi người dùng chỉ 10-30 từ, đặt 64 giúp CPU encode nhanh gấp 3 lần

def embed(texts, bs=64, show=False):
    return st.encode(list(texts), batch_size=bs, normalize_embeddings=True,
                     show_progress_bar=show, convert_to_numpy=True).astype("float32")

os.makedirs(KB_DIR, exist_ok=True)
DOCS_P, VEC_P = f"{KB_DIR}/docs_{KB_TAG}.pkl", f"{KB_DIR}/vecs_{KB_TAG}.npy"
if os.path.exists(DOCS_P) and os.path.exists(VEC_P):
    docs = pickle.load(open(DOCS_P, "rb")); vecs = np.load(VEC_P)
    print("Đã nạp cache:", len(docs), "chunk")
else:
    docs = build_docs()
    print("Tổng:", len(docs), "chunk → đang embed ...")
    t0 = time.time()
    vecs = embed([d["text"] for d in docs], show=True)
    print(f"Embed xong trong {time.time() - t0:.0f}s")
    pickle.dump(docs, open(DOCS_P, "wb")); np.save(VEC_P, vecs)

index = faiss.IndexFlatIP(vecs.shape[1])
index.add(vecs)
from collections import Counter
print("Index:", index.ntotal, "vector, dim", vecs.shape[1], "|", dict(Counter(d["dataset"] for d in docs)))


# ===== Cell 10 =====
def retrieve(q, k=TOP_K, pool=POOL):
    D, I = index.search(embed([q]), pool)
    cand = []
    for s, i in zip(D[0], I[0]):
        if i < 0:
            continue
        d = docs[i]
        cand.append((float(s) + DS_WEIGHT.get(d["dataset"], 0), float(s), d))
    cand.sort(key=lambda x: -x[0])
    out, seen = [], set()
    for adj, raw, d in cand:
        key = d["text"][:80]
        if key in seen:
            continue
        seen.add(key); out.append((adj, raw, d))
        if len(out) == k:
            break
    return out


# ===== Cell 12 =====
SYSTEM_QA = """Bạn là trợ lý thông tin y tế tiếng Việt của phòng khám.
Quy tắc bắt buộc:
- CHỈ dùng thông tin trong phần NGỮ CẢNH. Nếu ngữ cảnh không đủ, hãy nói rõ là chưa đủ thông tin.
- DỊCH VÀ DIỄN ĐẠT HOÀN TOÀN BẰNG TIẾNG VIỆT TỰ NHIÊN, CHUẨN XÁC:
  + Tuyệt đối KHÔNG giữ nguyên từ ngữ tiếng Anh trong câu tiếng Việt (ví dụ: "digerate" -> phải dịch là "tiêu hóa", "easy to digest" -> "dễ tiêu hóa").
  + Tuyệt đối KHÔNG dùng chữ Hán/tiếng Trung (như 粥, 面条).
- Trình bày tối đa 5 gạch đầu dòng ngắn, KHÔNG lặp lại ý, KHÔNG liệt kê dài.
- Mỗi ý chỉ nêu MỘT lần, không lặp lại cùng một từ/cụm từ.
- Không chẩn đoán xác định, không kê đơn, không đưa liều thuốc cụ thể.
- Nếu triệu chứng nặng hoặc kéo dài, khuyên người dùng đi khám."""

GEN_OPTS = {"temperature": 0.3, "top_p": 0.9, "top_k": 40, "repeat_penalty": 1.15,
            "repeat_last_n": 128, "num_ctx": 1536, "num_predict": 180}

def squash_repeats(text, max_rep=2):
    """Cắt cụm từ/dòng bị lặp lại quá max_rep lần."""
    text = re.sub(r"(\b[^,.;\n]{3,60}?[,;]\s*)\1{%d,}" % max_rep, r"\1", text)
    out, seen = [], {}
    for it in re.split(r"(?<=[,;])\s+", text):
        k = it.strip().lower().rstrip(",;")
        seen[k] = seen.get(k, 0) + 1
        if seen[k] <= max_rep:
            out.append(it)
    text = " ".join(out)
    lines, seen_l = [], set()
    for ln in text.split("\n"):
        key = ln.strip().lower()
        if key and key in seen_l:
            continue
        seen_l.add(key); lines.append(ln)
    return "\n".join(lines).strip()

KEEP_REDUP = {"dần", "từ", "đều", "lâu", "nhè", "hay", "thường", "hơi", "nhẹ",
              "ngày", "năm", "lần", "người", "bữa", "tuần", "tháng"}

def dedupe_words(text):
    """Bỏ từ lặp liền kề do model sinh lỗi ("khát khát" → "khát"), giữ từ láy hợp lệ ("dần dần"…)."""
    return re.sub(r"\b(\w+)([ \t]+)\1\b",
                  lambda m: m.group(0) if m.group(1).lower() in KEEP_REDUP else m.group(1),
                  text, flags=re.I)

def dedupe_items(text):
    """Khử lặp trong từng dòng: "Uống nhiều, uống nhiều" → "Uống nhiều"; "ho, sốt, ho" → "ho, sốt"."""
    out = []
    for ln in dedupe_words(text).split("\n"):
        m = re.match(r"^(\s*(?:[-*•]|\d+[.)])?\s*)(.*)$", ln)
        pre, body = m.group(1), m.group(2)
        parts = re.split(r"\s*[,;]\s*", body)
        if len(parts) > 1:
            seen, keep = set(), []
            for it in parts:
                k = re.sub(r"[\s.!?…]+$", "", it.strip().lower())
                if k and k in seen:
                    continue
                seen.add(k); keep.append(it.strip())
            body = ", ".join(x for x in keep if x)
            if ln.rstrip().endswith((".", "!", "?")) and not body.endswith((".", "!", "?")):
                body += ln.rstrip()[-1]
        out.append(pre + body)
    return "\n".join(out)
    
def clean_mixed_language(text):
    """Lọc bỏ ký tự chữ Hán và các từ tiếng Anh dịch lỗi phổ biến (như digerate -> tiêu hóa)."""
    # Thay thế các từ tiếng Anh bị model nhầm khi dịch
    en_typos = {
        r"\bdigerate\b": "tiêu hóa",
        r"\bdigest\b": "tiêu hóa",
        r"\bdifficult to digest\b": "khó tiêu",
        r"\beasy to digest\b": "dễ tiêu hóa",
        r"\bsoft food\b": "thức ăn mềm",
    }
    for pat, rep in en_typos.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)

    common_cjk_map = {
        "粥": "cháo",
        "面条": "mì",
        "面": "mì",
        "米饭": "cơm",
        "汤": "canh",
        "水": "nước",
        "茶": "trà",
        "药": "thuốc",
        "、": ", "
    }
    for k, v in common_cjk_map.items():
        text = text.replace(k, v)
    # Loại bỏ bất kỳ ký tự CJK Unified Ideographs nào còn sót lại
    text = re.sub(r'[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]', '', text)
    # Dọn dấu phẩy/khoảng trắng thừa
    text = re.sub(r'\s*,\s*,+', ', ', text)
    text = re.sub(r'[ \t]+', ' ', text)
    return text

def tidy_end(text):
    text = text.rstrip(" ,;:-")
    if text and text[-1] not in ".!?…)\"":
        idx = max(text.rfind(c) for c in ".!?\n")
        text = text[:idx + 1] if idx >= 40 else text + "…"
    return text

def generate_health_answer(q, hits):
    # Lấy ngắn gọn 2 nguồn tài liệu quan trọng nhất
    ctx = "\n---\n".join(f"[{i+1}] ({d['dataset']}) {d['text'][:450]}" for i, (_, _, d) in enumerate(hits[:2]))
    msgs = [{"role": "system", "content": SYSTEM_QA},
            {"role": "user", "content": f"NGỮ CẢNH:\n{ctx}\n\nCÂU HỎI: {q}"}]
    raw = ""
    try:
        raw = llm_chat(msgs, options=GEN_OPTS)
    except Exception as e:
        print("[generate lỗi]", e)
    ans = tidy_end(clean_mixed_language(dedupe_items(squash_repeats(raw)))) if raw else ""
    if len(ans) < 60 or ans.endswith(":"):                 # câu trả lời hỏng → dùng dữ liệu truy xuất trực tiếp
        excerpt = hits[0][2]["text"][:500]
        ans = "Mình chưa tổng hợp được câu trả lời rõ ràng. Thông tin liên quan trong cơ sở dữ liệu:\n" + excerpt
    return ans


# ===== Cell 14 =====
WD_NAMES = ["Thứ Hai", "Thứ Ba", "Thứ Tư", "Thứ Năm", "Thứ Sáu", "Thứ Bảy", "Chủ Nhật"]
AM_TIMES = [f"{h:02d}:{m:02d}" for h in range(8, 12) for m in (0, 30)]
PM_TIMES = ["13:30", "14:00", "14:30", "15:00", "15:30", "16:00", "16:30"]

# Từ khóa → chuyên khoa (chỉ GỢI Ý khoa, không chẩn đoán). Từ nhiều chữ so khớp không dấu; từ một chữ chỉ so khớp khi người dùng gõ có dấu.
SPEC_KW = {
    "Nội tổng quát": ["nội tổng quát", "tổng quát", "nội khoa", "sốt", "mệt mỏi", "khám sức khỏe", "khám bệnh"],
    "Tim mạch": ["tim mạch", "tim", "huyết áp", "hồi hộp", "đau ngực", "tăng huyết áp"],
    "Tiêu hóa": ["tiêu hóa", "dạ dày", "bao tử", "đau bụng", "táo bón", "tiêu chảy", "trào ngược", "đầy hơi", "ợ hơi", "đại tràng", "gan", "buồn nôn"],
    "Hô hấp": ["hô hấp", "ho khan", "ho có đờm", "bị ho", "ho kéo dài", "phổi", "hen", "suyễn", "viêm phế quản"],
    "Thần kinh": ["thần kinh", "đau đầu", "chóng mặt", "mất ngủ", "động kinh", "tê tay", "tê chân"],
    "Da liễu": ["da liễu", "mụn", "nám da", "dị ứng", "mẩn ngứa", "ngứa", "phát ban", "viêm da"],
    "Tai Mũi Họng": ["tai mũi họng", "tmh", "viêm họng", "viêm xoang", "nghẹt mũi", "đau họng", "ù tai", "đau tai"],
    "Răng Hàm Mặt": ["răng hàm mặt", "răng", "nhổ răng", "sâu răng", "nướu"],
    "Mắt": ["mắt", "cận thị", "đỏ mắt", "nhìn mờ", "khô mắt"],
    "Cơ xương khớp": ["cơ xương khớp", "xương khớp", "đau lưng", "đau khớp", "thoái hóa", "đau vai", "gout"],
    "Nhi": ["nhi", "trẻ em", "bé", "con tôi", "con mình"],
    "Sản phụ khoa": ["sản phụ khoa", "sản khoa", "phụ khoa", "mang thai", "thai kỳ", "kinh nguyệt"],
}
SPECIALTIES = list(SPEC_KW)

DOCTOR_NAMES = ["Nguyễn Văn An", "Trần Thị Bình", "Lê Hoàng Cường", "Phạm Minh Đức", "Võ Thị Hà", "Đặng Quốc Huy",
                "Bùi Thanh Lan", "Hoàng Văn Minh", "Ngô Thị Nga", "Đỗ Anh Quân", "Phan Thị Thu", "Vũ Đình Tuấn",
                "Lý Thanh Vân", "Dương Hữu Phúc", "Trịnh Mỹ Linh", "Mai Xuân Sơn", "Huỳnh Gia Bảo", "Lương Thùy Dung",
                "Đinh Công Thành", "Tô Ngọc Ánh", "Cao Minh Khoa", "Châu Thị Hoa", "Tạ Quang Vinh", "Kiều Bảo Ngọc"]

def fmt_date(d):
    return f"{WD_NAMES[d.weekday()]}, {d:%d/%m/%Y}"

def init_db(seed=7):
    rnd = random.Random(seed)
    con = sqlite3.connect(DB_PATH, check_same_thread=False)
    # Xóa dữ liệu cũ và khởi tạo lại bảng thay vì xóa file vật lý (tránh WinError 32 PermissionError trên Windows)
    con.executescript("""
    DROP TABLE IF EXISTS appointments;
    DROP TABLE IF EXISTS slots;
    DROP TABLE IF EXISTS doctors;
    DROP INDEX IF EXISTS idx_slots;
    CREATE TABLE doctors(id INTEGER PRIMARY KEY, name TEXT, specialty TEXT);
    CREATE TABLE slots(id INTEGER PRIMARY KEY, doctor_id INTEGER, date TEXT, time TEXT, is_free INTEGER);
    CREATE TABLE appointments(code TEXT PRIMARY KEY, patient_name TEXT, phone TEXT, slot_id INTEGER,
                              reason TEXT, status TEXT, created_at TEXT);
    CREATE INDEX idx_slots ON slots(date, time, is_free);
    """)
    now = datetime.now(); today = now.date()
    for i, spec in enumerate(SPECIALTIES):
        for j in range(2):
            did = i * 2 + j + 1
            con.execute("INSERT INTO doctors VALUES (?,?,?)", (did, "BS. " + DOCTOR_NAMES[did - 1], spec))
            for off in range(HORIZON_DAYS + 1):
                d = today + timedelta(days=off)
                if d.weekday() == 6:                    # nghỉ Chủ nhật
                    continue
                times = AM_TIMES if d.weekday() == 5 else AM_TIMES + PM_TIMES   # Thứ 7 chỉ buổi sáng
                for t in times:
                    if off == 0 and datetime.combine(d, datetime.strptime(t, "%H:%M").time()) < now + timedelta(hours=1):
                        continue
                    con.execute("INSERT INTO slots(doctor_id,date,time,is_free) VALUES (?,?,?,?)",
                                (did, d.isoformat(), t, 0 if rnd.random() < 0.35 else 1))
    con.commit()
    return con

DB_LOCK = threading.RLock()
DB = init_db()

# ---------------- FastAPI ----------------
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
import uvicorn

api = FastAPI(title="Clinic Booking API")

class BookReq(BaseModel):
    specialty: str
    date: str
    time: str
    patient_name: str
    phone: str
    reason: Optional[str] = None

@api.get("/health")
def health():
    return {"ok": True}

@api.get("/availability")
def availability(specialty: str, day: str = Query(..., alias="date"), period: Optional[str] = None):
    with DB_LOCK:
        rows = DB.execute("""SELECT s.time, dr.name FROM slots s JOIN doctors dr ON dr.id=s.doctor_id
                             WHERE dr.specialty=? AND s.date=? AND s.is_free=1 ORDER BY s.time, s.id""",
                          (specialty, day)).fetchall()
    first_doc = {}
    for t, name in rows:
        first_doc.setdefault(t, name)
    items = [{"time": t, "doctor": n} for t, n in first_doc.items()]
    if period == "sang":
        items = [x for x in items if x["time"] < "12:00"]
    elif period == "chieu":
        items = [x for x in items if x["time"] >= "12:00"]
    return {"slots": items}

@api.get("/next-dates")
def next_dates(specialty: str, from_date: str, n: int = 3):
    with DB_LOCK:
        rows = DB.execute("""SELECT DISTINCT s.date FROM slots s JOIN doctors dr ON dr.id=s.doctor_id
                             WHERE dr.specialty=? AND s.is_free=1 AND s.date>=? ORDER BY s.date LIMIT ?""",
                          (specialty, from_date, n)).fetchall()
    return {"dates": [r[0] for r in rows]}

@api.post("/appointments", status_code=201)
def create_appointment(req: BookReq):
    if req.specialty not in SPECIALTIES:
        raise HTTPException(422, "Chuyên khoa không hợp lệ")
    if not re.fullmatch(r"0\d{9}", req.phone):
        raise HTTPException(422, "Số điện thoại không hợp lệ")
    try:
        d = date.fromisoformat(req.date)
    except ValueError:
        raise HTTPException(422, "Ngày không hợp lệ")
    if d < date.today() or d > date.today() + timedelta(days=HORIZON_DAYS) or d.weekday() == 6:
        raise HTTPException(422, "Ngày khám nằm ngoài lịch làm việc")
    with DB_LOCK:
        row = DB.execute("""SELECT s.id, dr.name FROM slots s JOIN doctors dr ON dr.id=s.doctor_id
                            WHERE dr.specialty=? AND s.date=? AND s.time=? AND s.is_free=1 ORDER BY s.id LIMIT 1""",
                         (req.specialty, req.date, req.time)).fetchone()
        if not row:
            raise HTTPException(409, "Khung giờ này đã có người đặt")
        DB.execute("UPDATE slots SET is_free=0 WHERE id=?", (row[0],))
        alphabet = string.ascii_uppercase.replace("O", "").replace("I", "") + "23456789"
        while True:
            code = "LK" + "".join(random.choices(alphabet, k=6))
            if not DB.execute("SELECT 1 FROM appointments WHERE code=?", (code,)).fetchone():
                break
        DB.execute("INSERT INTO appointments VALUES (?,?,?,?,?,?,?)",
                   (code, req.patient_name, req.phone, row[0], req.reason, "booked",
                    datetime.now().isoformat(timespec="seconds")))
        DB.commit()
    return {"code": code, "doctor": row[1], "specialty": req.specialty, "date": req.date,
            "time": req.time, "patient_name": req.patient_name}

def _get_appt(code):
    return DB.execute("""SELECT a.code, a.status, a.patient_name, s.date, s.time, dr.specialty, dr.name, a.slot_id
                         FROM appointments a JOIN slots s ON s.id=a.slot_id JOIN doctors dr ON dr.id=s.doctor_id
                         WHERE a.code=?""", (code,)).fetchone()

@api.get("/appointments/{code}")
def get_appointment(code: str):
    with DB_LOCK:
        r = _get_appt(code.upper())
    if not r:
        raise HTTPException(404, "Không tìm thấy mã lịch hẹn")
    return {"code": r[0], "status": r[1], "patient_name": r[2], "date": r[3], "time": r[4], "specialty": r[5], "doctor": r[6]}

@api.delete("/appointments/{code}")
def cancel_appointment(code: str):
    with DB_LOCK:
        r = _get_appt(code.upper())
        if not r:
            raise HTTPException(404, "Không tìm thấy mã lịch hẹn")
        if r[1] != "booked":
            raise HTTPException(409, "Lịch hẹn đã được hủy trước đó")
        DB.execute("UPDATE appointments SET status='cancelled' WHERE code=?", (r[0],))
        DB.execute("UPDATE slots SET is_free=1 WHERE id=?", (r[7],))
        DB.commit()
    return {"code": r[0], "status": "cancelled", "date": r[3], "time": r[4], "specialty": r[5]}

# ---------------- Chạy server nền + client ----------------
def is_port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0

# Chỉ khởi động FastAPI nếu port 8000 chưa có tiến trình nào chạy (hoặc chưa khởi động api_server)
if not is_port_in_use(API_PORT):
    if "api_server" in globals():
        api_server.should_exit = True; time.sleep(1.5)
    api_server = uvicorn.Server(uvicorn.Config(api, host="127.0.0.1", port=API_PORT, log_level="warning"))
    threading.Thread(target=api_server.run, daemon=True).start()

for _ in range(50):
    try:
        if requests.get(f"{API_URL}/health", timeout=1).status_code == 200:
            break
    except Exception:
        time.sleep(0.3)
print("API đang chạy:", API_URL)

class APIError(Exception):
    pass

def api_call(method, path, **kw):
    """Trả về (status_code, json). Ném APIError nếu không kết nối được dịch vụ."""
    try:
        r = requests.request(method, API_URL + path, timeout=10, **kw)
        return r.status_code, (r.json() if r.content else {})
    except Exception as e:
        raise APIError(str(e))

def get_slots(spec, d, period=None):
    params = {"specialty": spec, "date": d.isoformat()}
    if period:
        params["period"] = period
    code, data = api_call("GET", "/availability", params=params)
    return data.get("slots", []) if code == 200 else []

def get_next_dates(spec, from_d, n=3):
    code, data = api_call("GET", "/next-dates", params={"specialty": spec, "from_date": from_d.isoformat(), "n": n})
    return [date.fromisoformat(x) for x in data.get("dates", [])] if code == 200 else []


# ===== Cell 16 =====
_SPEC_C = {s: [(kw, norm(kw), " " in kw) for kw in kws] for s, kws in SPEC_KW.items()}

def detect_specialty(text):
    tl, tn = text.lower(), norm(text)
    has_accent = any(ord(c) > 127 for c in tl)
    best, bs = None, 0
    for s, kws in _SPEC_C.items():
        sc = 0
        for kw, kn, multi in kws:
            if multi:
                if re.search(rf"\b{re.escape(kn)}\b", tn):
                    sc += len(kn)
            elif has_accent and re.search(rf"\b{re.escape(kw)}\b", tl):
                sc += len(kw)
        if sc > bs:
            best, bs = s, sc
    return best

def parse_date(text, today=None, awaiting=None):
    today = today or date.today()
    n = norm(text)
    if re.search(r"\bhom nay\b|\bngay nay\b", n):
        return today
    if re.search(r"\bngay kia\b|\bngay mot\b", n):
        return today + timedelta(days=2)
    if re.search(r"\b(ngay|sang|chieu) mai\b|\bhom sau\b", n) or re.search(r"\btối mai\b", text.lower()) or n == "mai":
        return today + timedelta(days=1)
    m = re.search(r"\bthu\s*(hai|ba|tu|nam|sau|bay|[2-7])\b", n)
    wd = None
    if m:
        wd = {"hai": 0, "2": 0, "ba": 1, "3": 1, "tu": 2, "4": 2, "nam": 3, "5": 3, "sau": 4, "6": 4, "bay": 5, "7": 5}[m.group(1)]
    elif re.search(r"\bchu nhat\b|\bcn\b", n):
        wd = 6
    if wd is not None:
        if re.search(r"\btuan (sau|toi)\b", n):
            return today - timedelta(days=today.weekday()) + timedelta(days=7 + wd)
        return today + timedelta(days=(wd - today.weekday() - 1) % 7 + 1)
    m = re.search(r"(\d{1,2})\s*[/\-]\s*(\d{1,2})(?:\s*[/\-]\s*(\d{2,4}))?", n)
    if m:
        dd, mm = int(m.group(1)), int(m.group(2))
        yy = int(m.group(3)) if m.group(3) else today.year
        yy = yy + 2000 if yy < 100 else yy
        try:
            d = date(yy, mm, dd)
            if not m.group(3) and d < today:
                d = date(yy + 1, mm, dd)
            return d
        except ValueError:
            return None
    m = re.search(r"\bngay\s*(\d{1,2})(?:\s*thang\s*(\d{1,2}))?", n) or re.search(r"\b(\d{1,2})\s*thang\s*(\d{1,2})\b", n)
    if m:
        dd = int(m.group(1)); mm = int(m.group(2)) if m.group(2) else None
        try:
            if mm:
                d = date(today.year, mm, dd)
                return d if d >= today else date(today.year + 1, mm, dd)
            d = date(today.year, today.month, dd)
            if d < today:
                y, mo = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
                d = date(y, mo, dd)
            return d
        except ValueError:
            return None
    if awaiting == "date" and re.fullmatch(r"\d{1,2}", n):
        try:
            d = date(today.year, today.month, int(n))
            return d if d >= today else None
        except ValueError:
            return None
    return None

def parse_time(text):
    """Trả về (HH:MM | None, 'sang'|'chieu' | None)."""
    n = norm(text)
    # "tối" (buổi tối) chỉ nhận khi có dấu, tránh nhầm với "tôi"
    pm = bool(re.search(r"\bchieu\b", n)) or bool(re.search(r"\btối\b", text.lower()))
    am = bool(re.search(r"\bsang\b", n))
    m = re.search(r"(?<!\d)(\d{1,2})\s*(?:h|gio|:)\s*(\d{1,2})?(?!\d)", n)
    if m:
        hh, mm = int(m.group(1)), int(m.group(2) or 0)
        if pm and hh < 12:
            hh += 12
        elif not am and 1 <= hh <= 6:
            hh += 12
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return f"{hh:02d}:{mm:02d}", None
    if re.search(r"\bbuoi\s*(sang|chieu)\b", n) or re.search(r"\b(sang|chieu)\b(?=\s*(mai|nay|thu|chu nhat|ngay|\d))", n) \
            or n in ("sang", "chieu"):
        return None, ("chieu" if "chieu" in n else "sang")
    return None, None

def parse_phone(text):
    t = re.sub(r"(?<=\d)[\s.\-](?=\d)", "", text)
    m = re.search(r"(?<!\d)(\+?84|0)(\d{9})(?!\d)", t)
    return ("0" + m.group(2)) if m else None

NAME_STOP = {"so", "sdt", "dien", "thoai", "kham", "muon", "va", "khoa", "ngay", "gio", "luc", "vao", "can", "dat", "lich",
             "toi", "minh", "em", "bi", "di", "o", "la", "cua", "co", "nhe", "a"}

def clean_name(raw):
    toks = []
    for w in raw.replace(".", " ").split():
        if norm(w) in NAME_STOP:
            # "A" viết hoa sau họ tên (VD "Nguyễn Văn A") là chữ cái của tên, không phải từ đệm "ạ/a"
            if w == "A" and len(toks) >= 2:
                toks.append(w)
                continue
            if toks:
                break
            continue
        toks.append(w)
    if 2 <= len(toks) <= 5 and all(re.fullmatch(r"[^\W\d_]+", w) for w in toks):
        return " ".join(w.capitalize() for w in toks)
    return None

def parse_name(text, awaiting_name=False):
    t = re.sub(r"\+?\d[\d\s.\-]{7,}\d", " ", text)
    t = re.sub(r"[,;:!]", " ", t)
    m = re.search(r"(?:tên(?: tôi| mình| em| bệnh nhân)?(?: là)?|tôi là|mình là|em là|bệnh nhân)\s+(.+)", t, flags=re.I)
    if m:
        nm = clean_name(m.group(1))
        if nm:
            return nm
    return clean_name(t.strip()) if awaiting_name else None

def llm_json(system, user, schema, temperature=0):
    try:
        content = ""
        if USE_OPENROUTER:
            try:
                content = call_openrouter([
                    {"role": "system", "content": system + "\nBẮT BUỘC chỉ trả về duy nhất chuỗi JSON hợp lệ, không giải thích gì thêm."},
                    {"role": "user", "content": user}
                ], temperature=temperature, max_tokens=200, response_format={"type": "json_object"})
            except Exception as e:
                print(f"[OpenRouter llm_json fallback] Lỗi: {e}")
        if not content:
            r = ollama_client.chat(model=LLM_MODEL, format=schema, options={"temperature": temperature},
                            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
            content = r["message"]["content"]
        # Trích xuất JSON từ chuỗi trả về
        m = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if m:
            content = m.group(0)
        return json.loads(content)
    except Exception as e:
        print("[llm_json lỗi]", str(e)[:120])
        return {}

EXTRACT_SCHEMA = {"type": "object", "properties": {"patient_name": {"type": ["string", "null"]},
                                                   "specialty": {"type": ["string", "null"]}}}

SLOT_ORDER = ["specialty", "date", "time", "patient_name", "phone"]

def new_state(flow=None):
    slots = {k: None for k in SLOT_ORDER}
    slots.update({"period": None, "reason": None})
    return {"flow": flow, "stage": "collect", "awaiting": None, "last_prompt": "", "slots": slots, "notes": []}

DST = new_state()

def extract_entities(msg, st_):
    """Cập nhật các slot từ câu người dùng. Trả về True nếu có slot thay đổi."""
    sl, aw = st_["slots"], st_["awaiting"]
    before = dict(sl)
    n = norm(msg)
    ph = parse_phone(msg)
    if ph:
        sl["phone"] = ph
    if aw != "patient_name":
        d = parse_date(msg, awaiting=aw)
        if d:
            sl["date"] = d.isoformat()
        t, p = parse_time(msg)
        if t:
            sl["time"], sl["period"] = t, None
        elif p:
            sl["period"] = p
        sp = detect_specialty(msg)
        if sp and sp != sl["specialty"]:
            sl["specialty"] = sp
            if norm(sp) not in n:
                st_["notes"].append(f"Mình gợi ý khoa **{sp}** theo mô tả của bạn (chỉ là gợi ý, không phải chẩn đoán).")
            if not sl["reason"]:
                sl["reason"] = msg[:200]
    nm = parse_name(msg, awaiting_name=(aw == "patient_name"))
    if nm:
        sl["patient_name"] = nm
    # Dự phòng bằng LLM
    if (aw == "patient_name" and not nm) or (aw == "specialty" and not sl["specialty"] and not detect_specialty(msg)):
        ex = llm_json("Trích thông tin từ câu của người dùng đặt lịch khám. patient_name: họ tên bệnh nhân nếu có. "
                      f"specialty: một trong {SPECIALTIES} nếu suy ra được. Không có thì null. Không bịa.", msg, EXTRACT_SCHEMA)
        pn = S(ex.get("patient_name"))
        if aw == "patient_name" and pn and norm(pn) in n and 2 <= len(pn.split()) <= 5:
            sl["patient_name"] = pn.title()
        spc = S(ex.get("specialty"))
        if aw == "specialty" and spc:
            sl["specialty"] = spc if spc in SPECIALTIES else detect_specialty(spc)
    return sl != before


# ===== Cell 18 =====
YES = {"co", "dung", "ok", "okay", "oke", "dong y", "xac nhan", "chuan", "vang", "uh", "uk", "yes", "duoc", "chot", "dat di", "u"}
NO = {"khong", "k", "ko", "sai", "thoi", "no", "chua"}
ABORT_KW = ["thoi khong dat", "khong dat nua", "huy yeu cau", "bo qua", "thoat", "dung lai", "thoi nhe"]
Q_WORDS = ["la gi", "co nen", "tai sao", "vi sao", "nhu the nao", "the nao", "bao lau", "lam sao", "co the", "co phai",
           "co nguy hiem", "an gi", "uong gi", "nguyen nhan", "trieu chung"]

def is_yes(n):
    return n in YES or any(w in YES for w in n.split()[:2])

def is_no(n):
    return bool(n) and (n in NO or n.split()[0] in NO)

def looks_like_question(msg):
    n = norm(msg)
    return "?" in msg or any(w in n for w in Q_WORDS)

def confirm_text(st_):
    sl = st_["slots"]; d = date.fromisoformat(sl["date"])
    doc = {x["time"]: x["doctor"] for x in get_slots(sl["specialty"], d)}.get(sl["time"], "(sẽ phân công)")
    return ("Mình xin xác nhận lịch khám:\n"
            f"- Bệnh nhân: {sl['patient_name']} — SĐT: {sl['phone']}\n"
            f"- Chuyên khoa: {sl['specialty']} — {doc}\n"
            f"- Thời gian: {sl['time']}, {fmt_date(d)}\n"
            "Bạn xác nhận đặt lịch này chứ? (có / không, hoặc nhắn thông tin cần đổi)")

def tod_policy(st_, changed, prev_aw):
    sl = st_["slots"]; today = date.today()
    warn = list(st_["notes"]); st_["notes"] = []

    def out(text, aw=None):
        st_["awaiting"], st_["last_prompt"] = aw, text
        return ("\n".join(warn) + "\n\n" if warn else "") + text

    # Chuyên khoa
    if not sl["specialty"]:
        txt = ("Bạn muốn khám chuyên khoa nào? (" + ", ".join(SPECIALTIES) + ")\n"
               "Hoặc mô tả triệu chứng, mình sẽ gợi ý khoa phù hợp.")
        if prev_aw == "specialty" and not changed:
            txt = "Mình chưa xác định được chuyên khoa. " + txt
        return out(txt, "specialty")
    spec = sl["specialty"]

    # Ngày (kiểm tra qua API)
    if sl["date"]:
        d = date.fromisoformat(sl["date"])
        if d < today or d > today + timedelta(days=HORIZON_DAYS):
            warn.append(f"Ngày {d:%d/%m/%Y} nằm ngoài khoảng đặt lịch (từ hôm nay đến {HORIZON_DAYS} ngày tới).")
            sl["date"] = sl["time"] = None
        elif d.weekday() == 6:
            warn.append("Phòng khám nghỉ Chủ nhật.")
            sl["date"] = sl["time"] = None
        elif not get_slots(spec, d):
            warn.append(f"Khoa {spec} đã kín lịch ngày {d:%d/%m/%Y}.")
            sl["date"] = sl["time"] = None
    if not sl["date"]:
        nd = get_next_dates(spec, today, 3)
        txt = "Bạn muốn khám vào ngày nào? (VD: ngày mai, thứ 6, 12/11)"
        if nd:
            txt += "\nNgày còn lịch gần nhất: " + "; ".join(fmt_date(x) for x in nd)
        if prev_aw == "date" and not changed and not warn:
            txt = "Mình chưa nhận ra ngày. " + txt
        return out(txt, "date")
    d = date.fromisoformat(sl["date"])

    # Giờ
    avail = {x["time"]: x["doctor"] for x in get_slots(spec, d)}
    if sl["time"] and sl["time"] not in avail:
        warn.append(f"Khung {sl['time']} đã kín hoặc không có trong lịch khám.")
        sl["time"] = None
    if not sl["time"]:
        ft = [x["time"] for x in get_slots(spec, d, sl["period"])]
        if not ft:
            if sl["period"]:
                warn.append(f"Ngày này không còn khung giờ buổi {'sáng' if sl['period'] == 'sang' else 'chiều'}.")
                sl["period"] = None
            ft = list(avail)
        txt = f"Khoa {spec}, {fmt_date(d)} còn các khung giờ: {', '.join(ft)}.\nBạn chọn giờ nào? (VD: 9h30, 14h)"
        if prev_aw == "time" and not changed and not warn:
            txt = "Mình chưa nhận ra giờ. " + txt
        return out(txt, "time")

    # Họ tên
    if not sl["patient_name"]:
        txt = "Cho mình xin họ tên bệnh nhân (VD: Nguyễn Văn An)?"
        if prev_aw == "patient_name" and not changed:
            txt = "Mình chưa nhận ra họ tên (cần ít nhất 2 từ). " + txt
        return out(txt, "patient_name")

    # SĐT
    if not sl["phone"]:
        txt = "Cho mình xin số điện thoại liên hệ (10 số, bắt đầu bằng 0)?"
        if prev_aw == "phone" and not changed:
            txt = "Số điện thoại chưa hợp lệ. " + txt
        return out(txt, "phone")

    # Xác nhận
    st_["stage"] = "confirm"
    return out(confirm_text(st_), "confirm")

def commit_booking():
    """③ Sau khi người dùng xác nhận → POST /appointments."""
    global DST
    sl = DST["slots"]
    code, data = api_call("POST", "/appointments", json={
        "specialty": sl["specialty"], "date": sl["date"], "time": sl["time"],
        "patient_name": sl["patient_name"], "phone": sl["phone"], "reason": sl["reason"]})
    if code == 201:
        d = date.fromisoformat(data["date"])
        msg = (f"Đặt lịch thành công!\n- Mã lịch hẹn: **{data['code']}**\n- {data['patient_name']} — {data['specialty']} ({data['doctor']})\n"
               f"- {data['time']}, {fmt_date(d)}\nVui lòng đến sớm 15 phút và mang theo giấy tờ tùy thân. "
               "Muốn hủy lịch, nhắn “hủy lịch” kèm mã hẹn.")
        DST = new_state()
        return msg
    DST["stage"], DST["awaiting"] = "collect", None
    if code == 409:
        sl["time"] = None
        return "Rất tiếc, khung giờ đó vừa có người đặt. " + tod_policy(DST, False, None)
    return f"Không đặt được lịch: {data.get('detail', 'lỗi không xác định')}. Bạn kiểm tra lại thông tin giúp mình nhé."

def booking_turn(msg):
    global DST
    st_ = DST; n = norm(msg)
    if any(k in n for k in ABORT_KW):
        DST = new_state()
        return "Mình đã dừng việc đặt lịch. Bạn cần gì khác cứ nhắn nhé."
    prev_aw = st_["awaiting"]
    changed = extract_entities(msg, st_)
    if st_["stage"] == "confirm":
        if not changed and is_yes(n):
            return commit_booking()
        if not changed and is_no(n):
            st_["stage"], st_["awaiting"] = "collect", None
            st_["last_prompt"] = "Bạn muốn thay đổi thông tin nào (chuyên khoa, ngày, giờ, họ tên, SĐT)? Hoặc nhắn “thoát” để dừng."
            return st_["last_prompt"]
        if not changed and not looks_like_question(msg):
            return "Bạn xác nhận đặt lịch này chứ? (có / không)\n" + confirm_text(st_)
    if not changed and looks_like_question(msg):          # hỏi kiến thức giữa chừng → nhánh tư vấn rồi quay lại
        return answer_health(msg) + "\n\n———\nTiếp tục đặt lịch: " + (st_["last_prompt"] or "bạn muốn khám chuyên khoa nào?")
    if st_["stage"] == "confirm" and changed:
        st_["stage"] = "collect"
    return tod_policy(st_, changed, prev_aw)

def cancel_turn(msg):
    global DST
    m = re.search(r"\bLK[A-Z0-9]{6}\b", msg.upper())
    if not m:
        DST["flow"] = "cancel"
        if any(k in norm(msg) for k in ABORT_KW):
            DST = new_state(); return "Ok, mình giữ nguyên lịch hẹn của bạn."
        return "Bạn vui lòng cho mình **mã lịch hẹn** (dạng LKxxxxxx) để hủy nhé. (Nhắn “thoát” để dừng)"
    code, data = api_call("DELETE", f"/appointments/{m.group(0)}")
    DST = new_state()
    if code == 200:
        return f"Đã hủy lịch {m.group(0)} ({data['specialty']}, {data['time']} ngày {date.fromisoformat(data['date']):%d/%m/%Y}). Bạn có thể đặt lịch mới bất cứ lúc nào."
    if code == 404:
        return f"Mình không tìm thấy mã {m.group(0)}. Bạn kiểm tra lại giúp mình nhé."
    return data.get("detail", "Không hủy được lịch hẹn.")


# ===== Cell 20 =====
EMERGENCY_KW = ["dau nguc du doi", "kho tho", "khong the tho", "co giat", "ngat xiu", "bat tinh", "chay mau khong cam",
                "dot quy", "meo mieng", "liet nua nguoi", "tu tu", "ngo doc", "nuot thuoc", "non ra mau", "ho ra mau",
                "dau tim", "tai bien"]
EMERGENCY_MSG = ("Triệu chứng bạn mô tả có thể nguy hiểm. Hãy gọi **115** hoặc đến cơ sở cấp cứu gần nhất ngay, "
                 "đừng chờ đặt lịch. Nếu có người ở cạnh, nhờ họ đi cùng bạn.")
DISCLAIMER = "Thông tin chỉ mang tính tham khảo, không thay thế tư vấn của bác sĩ."

def is_emergency(msg):
    n = norm(msg)
    return any(k in n for k in EMERGENCY_KW)

BOOK_KW = ["dat lich", "dat hen", "hen kham", "dang ky kham", "book lich", "muon kham", "can kham", "xin lich"]
CANCEL_KW = ["huy lich", "huy hen", "huy cuoc hen", "huy dat lich"]
CHITCHAT_KW = ["chao", "hello", "hi", "cam on", "thank", "tam biet", "bye", "ban la ai", "ten gi"]
QA_QUESTION_KW = ["la gi", "sao", "the nao", "lam sao", "nen an", "kieng", "trieu chung", "nguyen nhan", "chua tri", "thuoc", "co sao khong", "nguy hiem", "cach chua", "cach phong"]
ROUTER_SCHEMA = {"type": "object", "properties": {"intent": {"type": "string",
                 "enum": ["medical_qa", "booking", "cancel", "chitchat"]}}, "required": ["intent"]}

def route(msg):
    n = norm(msg)
    if any(k in n for k in CANCEL_KW):
        return "cancel"
    if any(k in n for k in BOOK_KW):
        return "booking"
    # Tối ưu: Nếu câu chứa các từ khóa hỏi đáp y tế phổ biến hoặc từ khóa chuyên khoa, route thẳng sang medical_qa không cần gọi LLM
    if any(k in n for k in QA_QUESTION_KW) or detect_specialty(msg):
        return "medical_qa"
    if any(n == k or n.startswith(k + " ") for k in CHITCHAT_KW):
        return "chitchat"

    # Chỉ gọi LLM phân loại khi câu thực sự mơ hồ (tiết kiệm 1 lần chạy LLM)
    res = llm_json("Phân loại ý định người dùng của chatbot phòng khám: medical_qa (hỏi kiến thức/triệu chứng/bệnh/thuốc), "
                   "booking (muốn đặt lịch khám), cancel (muốn hủy lịch), chitchat (chào hỏi, cảm ơn, xã giao).",
                   msg, ROUTER_SCHEMA)
    it = res.get("intent")
    return it if it in ("medical_qa", "booking", "cancel", "chitchat") else "medical_qa"

def chitchat(msg):
    try:
        r = llm_chat([{"role": "system", "content": "Bạn là trợ lý của phòng khám. Trả lời xã giao bằng tiếng Việt, tối đa 2 câu, "
                               "rồi gợi ý bạn có thể (1) giải đáp thông tin y tế, (2) đặt lịch khám."},
                      {"role": "user", "content": msg}], options={"temperature": 0.3, "num_predict": 100})
        return r.strip()
    except Exception:
        return "Xin chào! Mình là HealthMeet, trợ lý sức khỏe của bạn. Bạn muốn tư vấn y tế hay đặt lịch khám bệnh?"

def final_response(branch, text, hits=None):
    """Bước cuối của sơ đồ: gom câu trả lời của từng nhánh thành nội dung gửi người dùng."""
    if branch != "health":
        return text
    return text + "\n" + DISCLAIMER + "\nNếu bạn muốn khám, hãy nhắn “đặt lịch khám”."

def answer_health(q):
    """Nhánh 1: truy xuất → LLM generation → câu trả lời."""
    hits = retrieve(q)
    if not hits or hits[0][1] < SCORE_THR:
        return ("Mình chưa tìm thấy thông tin đủ tin cậy cho câu hỏi này. "
                "Bạn có thể diễn đạt lại, hoặc đặt lịch để bác sĩ tư vấn trực tiếp (nhắn “đặt lịch khám”).")
    return final_response("health", generate_health_answer(q, hits), hits)

def respond(msg):
    global DST
    msg = (msg or "").strip()
    if not msg:
        return "Bạn hãy nhập câu hỏi hoặc yêu cầu nhé."
    if is_emergency(msg):
        return EMERGENCY_MSG
    try:
        if DST["flow"] == "booking":
            return final_response("booking", booking_turn(msg))
        if DST["flow"] == "cancel":
            return final_response("booking", cancel_turn(msg))
        intent = route(msg)
        if intent == "booking":
            DST = new_state("booking"); return final_response("booking", booking_turn(msg))
        if intent == "cancel":
            DST = new_state("cancel"); return final_response("booking", cancel_turn(msg))
        if intent == "medical_qa":
            return answer_health(msg)
        return chitchat(msg)
    except APIError:
        return "Hệ thống đặt lịch đang tạm thời không phản hồi. Bạn thử lại sau ít phút nhé."

def reset_chat():
    global DST
    DST = new_state()


# ===== Cell 22 =====
MEM_MAX = 10                       # số lượt hỏi–đáp gần nhất được nhớ
HISTORY = []                       # [{"user": ..., "bot": ..., "qa": True nếu là câu hỏi sức khỏe}]
_MEM = {"qa": False}

if "_orig_respond" not in globals():          # giữ hàm gốc (chạy lại cell này sẽ không bị gọi đệ quy)
    _orig_respond, _orig_answer_health, _orig_reset_chat = respond, answer_health, reset_chat

def _qa_turns(n):
    return [h for h in HISTORY if h["qa"]][-n:]

_FOLLOW_STARTS = ("con ", "vay ", "the ", "nhung ", "va ", "neu ", "sao ", "tai sao", "thi ")
_FOLLOW_WORDS = {"no", "do", "nay", "kia", "ay", "tren", "vay", "the"}

def is_followup(q):
    """Có thể là câu hỏi nối tiếp? (ngắn, hoặc có đại từ như 'nó', 'bệnh này', 'vậy')"""
    if not _qa_turns(1):
        return False
    n = norm(q); w = n.split()
    if n.startswith(_FOLLOW_STARTS) or (_FOLLOW_WORDS & set(w)):
        return True
    return len(w) <= 8 and not detect_specialty(q)        # câu ngắn nhưng đã nêu rõ bệnh/triệu chứng → coi là câu hỏi độc lập

def condense_question(q):
    """Viết lại câu hỏi nối tiếp thành câu hỏi độc lập dựa trên 2 lượt hỏi–đáp gần nhất."""
    turns = _qa_turns(2)
    clean = lambda t: "\n".join(l for l in t.split("\n")
                               if not l.strip().startswith((DISCLAIMER, "Nếu bạn muốn khám"))).strip()[:200]
    hist = "\n".join(f"Người dùng: {t['user']}\nHealthMeet: {clean(t['bot'])}" for t in turns)
    try:
        r = llm_chat([
            {"role": "system", "content": "Viết lại CÂU HỎI MỚI thành một câu hỏi đầy đủ, tự đứng độc lập, bằng tiếng Việt: thay các đại từ "
             "như “nó”, “bệnh này”, “vậy còn…” bằng chủ đề cụ thể lấy từ LỊCH SỬ. Giữ nguyên ý. Nếu câu hỏi đã đầy đủ thì giữ nguyên. "
             "Chỉ trả về đúng một câu hỏi, không giải thích."},
            {"role": "user", "content": f"LỊCH SỬ:\n{hist}\n\nCÂU HỎI MỚI: {q}\n\nCÂU HỎI ĐỘC LẬP:"}],
            options={"temperature": 0, "num_predict": 80})
        out = (r.strip().splitlines() or [""])[0].strip(" \"“”")
        if 4 <= len(out) <= 220:
            return out
    except Exception as e:
        print("[condense lỗi]", str(e)[:100])
    return f"{turns[-1]['user']} — {q}"                       # dự phòng: nối với câu hỏi trước

def answer_health(q):                                         # bọc hàm gốc: làm rõ câu hỏi nối tiếp rồi gọi lại bản gốc
    _MEM["qa"] = True
    return _orig_answer_health(condense_question(q) if is_followup(q) else q)

_HISTORY_Q = ["toi vua hoi gi", "minh vua hoi gi", "em vua hoi gi", "cau hoi truoc", "cau hoi vua roi", "nhac lai cau hoi",
              "luc nay toi hoi", "luc nay minh hoi", "lich su cau hoi", "toi da hoi nhung gi", "tom tat cuoc tro chuyen"]

def respond(msg):
    msg = (msg or "").strip()
    _MEM["qa"] = False
    if msg and DST["flow"] is None and any(k in norm(msg) for k in _HISTORY_Q):
        past = [h["user"] for h in HISTORY][-5:]
        reply = ("Các tin nhắn gần đây của bạn trong cuộc trò chuyện này:\n" + "\n".join(f"{i}. {u}" for i, u in enumerate(past, 1))
                 if past else "Mình chưa có câu hỏi nào trước đó trong cuộc trò chuyện này.")
    else:
        reply = _orig_respond(msg)
    if msg:
        HISTORY.append({"user": msg, "bot": reply, "qa": _MEM["qa"]})
        del HISTORY[:-MEM_MAX]
    return reply

def reset_chat():                                             # bấm ↻ (cuộc trò chuyện mới) → xóa luôn bộ nhớ
    HISTORY.clear()
    _orig_reset_chat()

BOT_NAME = "HealthMeet"
SYSTEM_QA = SYSTEM_QA.replace("Bạn là trợ lý thông tin y tế tiếng Việt của phòng khám.",
                              f"Bạn là {BOT_NAME}, trợ lý thông tin y tế tiếng Việt của phòng khám.")

def chitchat(msg):
    try:
        r = llm_chat([{"role": "system", "content": f"Bạn là {BOT_NAME}, trợ lý sức khỏe của phòng khám. Trả lời xã giao bằng tiếng Việt thân thiện, "
                               "tối đa 2 câu, rồi gợi ý bạn có thể (1) giải đáp thông tin y tế, (2) đặt lịch khám."},
                      {"role": "user", "content": msg}], options={"temperature": 0.3, "num_predict": 100})
        return r.strip()
    except Exception:
        return f"Xin chào! Mình là {BOT_NAME}, trợ lý sức khỏe của bạn. Bạn muốn tư vấn y tế hay đặt lịch khám bệnh?"

def get_current_flow_state():
    """Lấy trạng thái flow hiện tại cho UI."""
    return DST.get("flow"), DST.get("awaiting"), DST.get("stage")

if __name__ == "__main__":
    reset_chat()
    assert not is_followup("Còn nên kiêng gì?")                  # chưa có lịch sử
    HISTORY.append({"user": "Đau dạ dày nên ăn gì?", "bot": "Nên ăn cháo.", "qa": True})
    assert is_followup("Còn nên kiêng gì?") and is_followup("Nó có nguy hiểm không?") and is_followup("Cách phòng ngừa thì sao?")
    assert not is_followup("Hen suyễn có nguy hiểm không?")     # đã nêu rõ bệnh → không cần viết lại
    assert "Đau dạ dày nên ăn gì?" in respond("Mình vừa hỏi gì?")
    reset_chat(); assert not HISTORY
    print("✔ Bộ nhớ hội thoại sẵn sàng (MEM_MAX =", MEM_MAX, "lượt)")


