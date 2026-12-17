# ✈️ MyTravelHelper — Multilingual AI Travel Assistant (Lab 08 → Lab 09)

Ứng dụng trợ lý phân tích dữ liệu du lịch **đa ngôn ngữ (Tiếng Việt & Tiếng Anh)** sử dụng các mô hình **Hugging Face Transformers miễn phí chạy cục bộ trên CPU**, kết hợp dịch vụ dịch máy miễn phí **Google Translate (`googletrans 4.0.2`)** và giao diện web **Streamlit** (hoàn toàn không dùng API trả phí). Dự án được tối ưu bộ nhớ (`< 2.7 GB RAM`) để triển khai mượt mà lên **Streamlit Community Cloud**.

> **Live Demo (Streamlit Community Cloud):** `[DÁN LINK STREAMLIT CLOUD TẠI ĐÂY]`

---

## ✨ Tính năng chính (Lab 09 Multilingual Upgrade)

Giao diện web (`app.py`) gồm **4 tab** hỗ trợ đầy đủ **Tiếng Việt & Tiếng Anh**, tích hợp sẵn các nút **Sample Text** ở mỗi tab để kiểm thử nhanh:

1. **😊 Sentiment & ABSA (Phân tích cảm xúc & khía cạnh):**
   - Hỗ trợ nhập đánh giá du lịch bằng **Tiếng Việt hoặc Tiếng Anh**; tự động nhận diện ngôn ngữ và hiển thị bản dịch tiếng Anh đối chiếu nếu đầu vào là tiếng Việt.
   - Đánh giá cảm xúc tổng thể (`POSITIVE` / `NEGATIVE` + độ tin cậy) đồng thời tách câu/mệnh đề để phân tích cảm xúc theo từng khía cạnh (`price`, `service`, `rooms`, `food` — có thể tùy chỉnh thêm).
   - Trực quan hóa bằng thẻ trạng thái từng khía cạnh, biểu đồ cực tính (`-1.0` đến `+1.0`) và bảng phân rã từng câu.
2. **🧭 Intent & NER (Phân loại ý định & trích xuất thực thể):**
   - Hỗ trợ nhập yêu cầu du lịch tiếng Việt/Anh kèm hộp đối chiếu bản dịch tiếng Anh.
   - Phân loại ý định người dùng (`book hotel`, `find restaurant`, `ask for directions`, `flight inquiry`, `complaint`) với biểu đồ phân bố xác suất.
   - Trích xuất thực thể có tên (`LOC`, `ORG`, `PER`, `MISC`) bằng `dslim/bert-base-NER` (`aggregation_strategy="simple"`), tự động gộp mảnh WordPiece liền kề và **highlight thực thể trực tiếp bằng thẻ màu**.
3. **🏷️ Topic Detection (Phát hiện chủ đề đa nhãn):**
   - Hỗ trợ nhập review hoặc bài viết du lịch bằng tiếng Việt/Anh kèm hiển thị bản dịch.
   - Dùng Zero-Shot Classification với `multi_label=True` để phát hiện nhiều chủ đề du lịch cùng lúc (`accommodation`, `transportation`, `local cuisine`, `sightseeing`, `budget`, `safety`), kèm thanh trượt ngưỡng lọc ở sidebar và biểu đồ thanh ngang điểm số.
4. **🌐 Text Translator (MỚI — Dịch đoạn văn Anh ↔ Việt):**
   - Dịch nhanh đoạn văn du lịch hai chiều giữa **Tiếng Việt** và **Tiếng Anh** qua module độc lập `translator.py`.
   - Tích hợp nút **⇄ Swap Languages** sử dụng `st.session_state` (`on_click` callback) để đảo chiều dịch mượt mà (`VI → EN` ↔ `EN → VI`) và tự động chuyển bản dịch hiện có sang ô nguồn để dịch ngược tức thì.

---

## 🧠 Mô hình AI & Dịch vụ dịch thuật sử dụng

Toàn bộ pipeline Hugging Face được nạp một lần duy nhất và lưu đệm bằng `@st.cache_resource` trong `nlp_engine.py` với `device=-1` (CPU):

| Thành phần / Mô hình | Nhiệm vụ | Ngôn ngữ | Dung lượng trọng số | Lý do lựa chọn |
|---|---|---|---|---|
| `googletrans==4.0.2` (`translator.py`) | Nhận diện ngôn ngữ & dịch thuật `VI ↔ EN` | Đa ngôn ngữ (`vi`, `en`, ...) | Không tải trọng số cục bộ | Dịch vụ miễn phí, tách thành module độc lập (Adapter Pattern) bọc `asyncio` an toàn + `try/except` & fallback client tránh HTTP 429. |
| `distilbert-base-uncased-finetuned-sst-2-english` | Sentiment Analysis & ABSA Polarity | Tiếng Anh (`en`) | ~268 MB (`safetensors`) | Nhẹ, tốc độ suy luận CPU nhanh (~60% nhanh hơn BERT-base), độ chính xác cao trên SST-2 (~91.1%). |
| `MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c` | Zero-Shot Classification (dùng chung cho ABSA, Intent, Topic) | Tiếng Anh (`en`) | ~568 MB (`safetensors`) | Nhẹ hơn nhiều so với `bart-large-mnli` (~1.63 GB) và `distilbart-mnli-12-1` (~890 MB `.bin`), dùng chung cho 3 tác vụ giúp tiết kiệm RAM tối đa. |
| `dslim/bert-base-NER` | Named Entity Recognition (`LOC`, `ORG`, `PER`, `MISC`) | Tiếng Anh (`en`) | ~433 MB (`safetensors`) | Mô hình NER chuẩn tinh chỉnh trên CoNLL-2003 (F1 ~92.6%), nhận diện tốt địa danh, khách sạn, hãng bay, tên người. |

> **Tổng dung lượng trọng số cục bộ:** ~1.27 GB — vận hành ổn định trong giới hạn RAM `< 2.7 GB` của Streamlit Community Cloud.

---

## 🏗️ Kiến trúc tổng thể

```mermaid
flowchart LR
    UI["Streamlit UI (app.py)<br/>4 Tabs (VI/EN) + Swap Button"] -->|Tabs 1-3: VI/EN Input| NLP["NLP Engine (nlp_engine.py)<br/>prepare_english_input()"]
    UI -->|Tab 4: Direct VI ↔ EN| TR["Translation Adapter (translator.py)<br/>detect_language / translate_text"]
    NLP <-->|Auto Detect & VI → EN| TR
    TR <--> GT["Free Google Translate<br/>(googletrans 4.0.2)"]
    NLP --> S["Sentiment Pipeline<br/>DistilBERT-SST-2"]
    NLP --> Z["Zero-Shot Pipeline<br/>DeBERTa-v3-small NLI"]
    NLP --> N["NER Pipeline<br/>dslim/bert-base-NER"]
    S --> Out["Visual Output (app.py)<br/>Translation Box, Cards, NER Badges & Charts"]
    Z --> Out
    N --> Out
```

> **Thiết kế tách biệt `translator.py`:** Cả `nlp_engine.py` và `app.py` chỉ gọi hai hàm đồng bộ `detect_language(text)` và `translate_text(text, src, dest)` mà không phụ thuộc trực tiếp vào `googletrans`. Nhờ đó có thể dễ dàng thay thế sang Google Cloud Translation API, DeepL, Azure Translator hoặc mô hình dịch cục bộ mà không ảnh hưởng các phần còn lại.

---

## 📁 Cấu trúc thư mục

```text
LabWeek08/
├── app.py                       # Giao diện web Streamlit (4 tabs đa ngôn ngữ + Swap Translator)
├── nlp_engine.py                # Module xử lý AI tách biệt (@st.cache_resource + tiền xử lý dịch)
├── translator.py                # Module dịch thuật độc lập bọc googletrans 4.0.2 (asyncio + try/except)
├── test_translator.py           # Bộ kiểm thử đơn vị (unittest) cho translator.py
├── MyTravelHelper.ipynb         # Notebook báo cáo Lab 08 (đã chạy lưu đủ output)
├── MyTravelHelper_Lab09.ipynb   # Notebook báo cáo Lab 09 nâng cấp đa ngôn ngữ (đã chạy lưu đủ output)
├── requirements.txt             # Thư viện tối ưu CPU + googletrans==4.0.2 cho Streamlit Cloud
└── README.md                    # Tài liệu hướng dẫn sử dụng, kiểm thử & triển khai
```

---

## ⚙️ Cài đặt, Kiểm thử & Chạy cục bộ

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

### 2. Cài đặt thư viện (PyTorch bản CPU + `googletrans 4.0.2`)
```bash
pip install --upgrade pip
pip install -r requirements.txt
pip install ipykernel nbconvert nbformat
```

### 3. Chạy kiểm thử đơn vị cho module dịch thuật
```bash
python -m unittest test_translator.py -v
```
Bộ test xác minh nhận diện ngôn ngữ (`vi`, `en`), dịch `VI → EN` & `EN → VI` (đảm bảo khác chuỗi gốc và không rỗng), xử lý chuỗi rỗng và mô phỏng lỗi mạng.

### 4. Khởi chạy ứng dụng Streamlit
```bash
python -m streamlit run app.py
```
Truy cập ứng dụng tại `http://localhost:8501`. Lần chạy đầu tiên sẽ tự động tải trọng số mô hình vào thư mục cache hệ thống của Hugging Face (`~/.cache/huggingface/hub`); các lần tương tác sau chạy tức thì nhờ `@st.cache_resource`.

### 5. Xem báo cáo Jupyter Notebook
- Báo cáo Lab 08: `MyTravelHelper.ipynb`
- Báo cáo Lab 09 (đa ngôn ngữ): `MyTravelHelper_Lab09.ipynb`

---

## 🔒 Lưu ý bảo mật (khi nâng cấp sang Cloud Translation API)

Dự án hiện dùng dịch vụ `googletrans` miễn phí (không cần API key). Nếu trong môi trường thực tế bạn thay `translator.py` bằng dịch vụ trả phí như **Google Cloud Translation API**, hãy:
- Đọc khóa bí mật từ biến môi trường (`GOOGLE_APPLICATION_CREDENTIALS`, `TRANSLATE_API_KEY`) hoặc file `.env` / `.streamlit/secrets.toml`.
- Đảm bảo loại trừ `.env`, `*.json` chứa credentials, `.venv/`, `__pycache__/` và thư mục cache mô hình trong `.gitignore`.
- **Tuyệt đối không commit hay nộp API key / file JSON lên GitHub.**

---

## ☁️ Triển khai lên Streamlit Community Cloud

1. Kiểm tra `git status` để chắc chắn không commit `.venv/`, `__pycache__/` hay bất kỳ thư mục cache mô hình nào.
2. Đẩy mã nguồn lên GitHub:
   ```bash
   git add app.py nlp_engine.py translator.py test_translator.py MyTravelHelper.ipynb MyTravelHelper_Lab09.ipynb requirements.txt README.md
   git commit -m "Upgrade MyTravelHelper to Lab 09 with Vietnamese multilingual support"
   git push origin main
   ```
3. Truy cập [Streamlit Community Cloud](https://share.streamlit.io/) -> chọn **New app** -> chọn repository, nhánh `main` và file chính `app.py` -> nhấn **Deploy!**.
4. Cập nhật link ứng dụng sau khi deploy vào mục **Live Demo** ở đầu file này.
