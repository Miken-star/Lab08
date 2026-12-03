# ✈️ MyTravelHelper — AI Travel NLP Assistant

Ứng dụng trợ lý phân tích dữ liệu du lịch bằng AI chạy **100% cục bộ trên CPU** với các mô hình **Hugging Face Transformers miễn phí** và giao diện web **Streamlit** (không sử dụng API trả phí). Dự án được tối ưu bộ nhớ (`< 2.7 GB RAM`) để dễ dàng triển khai lên **Streamlit Community Cloud**.

> **Live Demo (Streamlit Community Cloud):** `[DÁN LINK STREAMLIT CLOUD TẠI ĐÂY]`

---

## ✨ Tính năng chính

Giao diện web (`app.py`) gồm **4 tab** đáp ứng đầy đủ nhiệm vụ cơ bản và nâng cao, tích hợp sẵn các nút **Sample Text** ở từng tab để kiểm thử nhanh:

1. **😊 Sentiment Analysis (Cơ bản):**
   - Phân loại cảm xúc tổng quan (`POSITIVE` / `NEGATIVE`) kèm độ tin cậy và thanh tiến trình.
   - Phân tích cảm xúc chi tiết theo từng câu trong đánh giá du lịch.
2. **🔍 Aspect-Based Sentiment Analysis — ABSA (Nâng cao):**
   - Tự động tách đánh giá thành các câu/mệnh đề tương phản.
   - Dùng Zero-Shot Classification gán khía cạnh (`price`, `service`, `rooms`, `food` — có thể tùy chỉnh thêm) và chấm cảm xúc cho từng khía cạnh.
   - Tổng hợp trực quan bằng thẻ trạng thái từng khía cạnh, biểu đồ cực tính (`-1.0` đến `+1.0`) và bảng phân rã từng câu.
3. **🧭 Intent Classification & NER Extraction (Nâng cao):**
   - Phân loại ý định người dùng (`book hotel`, `find restaurant`, `ask for directions`, `flight inquiry`, `complaint`) kèm biểu đồ phân bố xác suất.
   - Trích xuất thực thể có tên (`LOC`, `ORG`, `PER`, `MISC`) bằng `dslim/bert-base-NER` (`aggregation_strategy="simple"`), tự động gộp mảnh WordPiece liền kề và **highlight thực thể trực tiếp bằng thẻ màu**.
4. **🏷️ Multi-Label Topic Detection (Nâng cao):**
   - Dùng Zero-Shot Classification với `multi_label=True` để phát hiện nhiều chủ đề du lịch cùng lúc (`accommodation`, `transportation`, `local cuisine`, `sightseeing`, `budget`, `safety`).
   - Hỗ trợ thanh trượt điều chỉnh ngưỡng lọc ở sidebar và vẽ biểu đồ thanh ngang điểm số.

---

## 🧠 Các mô hình Hugging Face sử dụng

Toàn bộ pipeline đều được nạp một lần duy nhất và lưu đệm bằng `@st.cache_resource` trong `nlp_engine.py` với `device=-1` (CPU):

| Mô hình | Nhiệm vụ | Ngôn ngữ | Dung lượng trọng số | Lý do lựa chọn |
|---|---|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Sentiment Analysis & ABSA Polarity | Tiếng Anh (`en`) | ~268 MB (`safetensors`) | Nhẹ, tốc độ suy luận CPU nhanh (~60% nhanh hơn BERT-base), độ chính xác cao trên SST-2 (~91.1%). |
| `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` | Zero-Shot Classification (dùng chung cho ABSA, Intent, Topic) | Tiếng Anh (`en`) | ~568 MB (`safetensors`) | Nhẹ hơn nhiều so với `bart-large-mnli` (~1.63 GB) và `distilbart-mnli-12-1` (~890 MB `.bin`), dùng chung cho 3 tác vụ giúp tiết kiệm RAM tối đa. |
| `dslim/bert-base-NER` | Named Entity Recognition (`LOC`, `ORG`, `PER`, `MISC`) | Tiếng Anh (`en`) | ~433 MB (`safetensors`) | Mô hình NER chuẩn tinh chỉnh trên CoNLL-2003 (F1 ~92.6%), nhận diện tốt địa danh, khách sạn, hãng bay, tên người. |

> **Tổng dung lượng trọng số:** ~1.27 GB — vận hành ổn định trong giới hạn RAM `< 2.7 GB` của Streamlit Community Cloud.

---

## 🏗️ Kiến trúc tổng thể

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)<br/>4 Tabs + Sample Buttons"] --> Prep["Preprocessing (nlp_engine.py)<br/>clean_text / split_sentences"]
    Prep --> S["Sentiment Pipeline<br/>DistilBERT-SST-2"]
    Prep --> Z["Zero-Shot Pipeline<br/>DeBERTa-v3-small NLI"]
    Prep --> N["NER Pipeline<br/>dslim/bert-base-NER"]
    S --> Agg["Aggregation & Formatting"]
    Z --> Agg
    N --> Agg
    Agg --> Out["Metrics, Highlighted HTML, Tables & Charts"]
```

---

## 📁 Cấu trúc thư mục

```text
LabWeek08/
├── app.py                  # Giao diện web Streamlit (4 tabs + Sample Text)
├── nlp_engine.py           # Module xử lý AI tách biệt (@st.cache_resource)
├── MyTravelHelper.ipynb    # Notebook báo cáo chi tiết (đã chạy lưu đủ output)
├── requirements.txt        # Thư viện tối ưu CPU cho Streamlit Cloud
├── .gitignore              # Loại trừ .venv/, __pycache__/ và cache mô hình HF
└── README.md               # Tài liệu hướng dẫn sử dụng & triển khai
```

---

## ⚙️ Cài đặt & Chạy cục bộ

### 1. Tạo và kích hoạt môi trường ảo
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Cài đặt thư viện (PyTorch bản CPU)
```bash
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install jupyter
```

### 3. Khởi chạy ứng dụng Streamlit
```bash
streamlit run app.py
```
Truy cập ứng dụng tại `http://localhost:8501`. Lần chạy đầu tiên sẽ tự động tải trọng số mô hình vào thư mục cache hệ thống của Hugging Face (`~/.cache/huggingface/hub`); các lần tương tác sau chạy tức thì nhờ `@st.cache_resource`.

### 4. Mở báo cáo Jupyter Notebook
```bash
jupyter notebook MyTravelHelper.ipynb
```

---

## ☁️ Triển khai lên Streamlit Community Cloud

1. Kiểm tra `git status` để chắc chắn không commit `.venv/`, `__pycache__/` hay bất kỳ thư mục cache mô hình nào (đã cấu hình trong `.gitignore`).
2. Đẩy mã nguồn lên GitHub:
   ```bash
   git init
   git add app.py nlp_engine.py MyTravelHelper.ipynb requirements.txt .gitignore README.md
   git commit -m "Add MyTravelHelper AI Travel Assistant"
   git branch -M main
   git remote add origin https://github.com/<your-username>/MyTravelHelper.git
   git push -u origin main
   ```
3. Truy cập [Streamlit Community Cloud](https://share.streamlit.io/) -> chọn **New app** -> chọn repository, nhánh `main` và file chính `app.py` -> nhấn **Deploy!**.
4. Sau khi triển khai thành công, cập nhật đường dẫn ứng dụng vào mục **Live Demo** ở đầu file này và Mục 7 của `MyTravelHelper.ipynb`.
