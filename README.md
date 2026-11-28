# HealthMeet — Trợ lý Y tế & Đặt lịch khám

Dự án được tách riêng biệt giữa **Backend Logic** và **Giao diện người dùng (Frontend)** từ notebook `chatv2 (2).ipynb`.

## 📁 Cấu trúc thư mục

```text
chatbot/
├── assets/                  # Tài nguyên tĩnh (avatar, icons)
├── data/                    # Dữ liệu nguồn & tri thức
│   ├── kb/                  # Embeddings & tài liệu đã index (docs_v2.pkl, vecs_v2.npy)
│   └── medquad.csv          # Dataset hỏi đáp y tế
├── database/                # Cơ sở dữ liệu SQLite (clinic.db)
├── eval/                    # Đánh giá & benchmark mô hình (eval_summary.json, answer_eval.csv, eval_overview.png)
├── logs/                    # File log vận hành (ollama.log,...)
├── notebooks/               # Jupyter Notebooks nghiên cứu & thử nghiệm (RAGchatbot.ipynb)
├── app.py                   # Giao diện Chatbot Gradio độc lập
├── core.py                  # Core backend (RAG, DST, SQLite, FastAPI)
├── requirements.txt         # Danh sách thư viện phụ thuộc
└── .env                     # Biến môi trường & cấu hình API
```

- `core.py`: Chứa toàn bộ core engine:
  - Pipeline RAG y tế (Tiền xử lý, Chunking, Nhúng vector BAAI/bge-m3, FAISS, Sinh câu trả lời Qwen 2.5 qua Ollama).
  - Hệ thống đặt lịch khám bệnh SQLite & REST API FastAPI.
  - Quản lý hội thoại nhiều lượt (Dialogue State Tracking - DST) và bộ nhớ ngữ cảnh hỏi-đáp.
  - Các hàm điều phối: `respond(msg)`, `reset_chat()`.
- `app.py`: Giao diện Chatbot Gradio độc lập:
  - Bố cục phong cách ứng dụng di động/web tinh tế, hiện đại.
  - Avatar, bong bóng chat đổi màu theo vai trò (User/Bot), typing indicator.
  - Hàng phím tắt nhanh (quick action chips) tự động đổi theo tiến trình hội thoại và đặt lịch.

---

## 🚀 Hướng dẫn chạy

### 1. Cài đặt các thư viện cần thiết
```bash
pip install -r requirements.txt
```

### 2. Khởi động Ollama và nạp model
Đảm bảo tiến trình Ollama đang chạy trên máy:
```bash
ollama serve
ollama pull qwen2.5:3b
```

### 3. Chạy ứng dụng giao diện
Chỉ cần chạy file `app.py`:
```bash
python app.py
```
Giao diện sẽ tự động mở trên trình duyệt tại địa chỉ `http://127.0.0.1:7860` (kèm đường dẫn link share Gradio nếu có kết nối internet).
