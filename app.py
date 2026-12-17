"""
MyTravelHelper — Streamlit Web Application
==========================================
An interactive, multilingual (Vietnamese & English) AI Travel Assistant powered
by free local CPU Hugging Face Transformers pipelines, Google Translate
(`googletrans` 4.x), Firebase Auth / Firestore, and VNPAY Sandbox payments.
"""

from __future__ import annotations

import html
import os
from typing import Any

from dotenv import load_dotenv
import pandas as pd
import requests
import streamlit as st

from firebase_service import FirebaseAuthError, firebase_sign_in, firebase_sign_up
from nlp_engine import (
    DEFAULT_ASPECT_LABELS,
    DEFAULT_INTENT_LABELS,
    DEFAULT_TOPIC_LABELS,
    ENTITY_COLORS,
    NER_MODEL_ID,
    SAMPLE_TEXTS,
    SENTIMENT_MODEL_ID,
    ZERO_SHOT_MODEL_ID,
    analyze_absa,
    analyze_intent_and_entities,
    detect_topics,
)
from translator import translate_text

load_dotenv()

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MyTravelHelper — Multilingual AI Travel Assistant",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for banners, translation boxes, cards, and pills
st.markdown(
    """
    <style>
    .hero-banner {
        padding: 1.25rem 1.5rem;
        border-radius: 12px;
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #0284C7 100%);
        color: #FFFFFF;
        margin-bottom: 1rem;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.98rem;
        color: #E0F2FE;
    }
    .translation-box {
        padding: 12px 16px;
        border-radius: 10px;
        border-left: 4px solid #0284C7;
        background-color: #F0F9FF;
        color: #0C4A6E;
        margin: 0.75rem 0 1rem 0;
        font-size: 0.96rem;
        line-height: 1.55;
    }
    .aspect-card {
        padding: 14px 16px;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        background-color: #FFFFFF;
        color: #0F172A;
        margin-bottom: 0.5rem;
    }
    .topic-pill {
        display: inline-block;
        padding: 5px 12px;
        margin: 4px 6px 4px 0;
        border-radius: 999px;
        background-color: #DBEAFE;
        border: 1px solid #3B82F6;
        color: #1E3A8A;
        font-weight: 600;
        font-size: 0.9rem;
    }
    .lang-pill {
        padding: 10px 14px;
        border-radius: 10px;
        border: 1px solid #CBD5E1;
        background-color: #F8FAFC;
        color: #0F172A;
        text-align: center;
        font-weight: 700;
        font-size: 1.0rem;
    }
    .translated-output-card {
        padding: 16px 18px;
        border-radius: 10px;
        border: 1px solid #BAE6FD;
        background-color: #F0F9FF;
        color: #0F172A;
        min-height: 170px;
        font-size: 1.02rem;
        line-height: 1.65;
        white-space: pre-wrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

LANG_DISPLAY: dict[str, str] = {
    "vi": "🇻🇳 Vietnamese (vi)",
    "en": "🇬🇧 English (en)",
    "unknown": "🌐 Unknown",
}

DEFAULT_BACKEND_URL = "http://localhost:8000"
BACKEND_TIMEOUT_SECONDS = 15.0

SAMPLE_TRAVEL_PACKAGES: dict[str, dict[str, Any]] = {
    "🏖️ Tour Đà Nẵng 3N2Đ (3,500,000 ₫)": {
        "service_name": "Tour Đà Nẵng 3N2Đ",
        "amount": 3_500_000,
        "order_info": "Thanh toán Tour Đà Nẵng 3N2Đ MyTravelHelper",
    },
    "🏨 Đặt phòng Khách sạn Hội An 2 đêm (1,850,000 ₫)": {
        "service_name": "Đặt phòng Khách sạn",
        "amount": 1_850_000,
        "order_info": "Đặt phòng Khách sạn Hội An 2 đêm MyTravelHelper",
    },
    "✨ Gói Trợ lý AI nâng cao (199,000 ₫)": {
        "service_name": "Gói Trợ lý AI nâng cao",
        "amount": 199_000,
        "order_info": "Nâng cấp Gói Trợ lý AI nâng cao MyTravelHelper Pro",
    },
    "✏️ Tùy chỉnh số tiền & mô tả": {
        "service_name": "",
        "amount": 100_000,
        "order_info": "Thanh toán dịch vụ du lịch MyTravelHelper",
    },
}

ORDER_STATUS_BADGES: dict[str, str] = {
    "pending": "⏳ pending",
    "paid": "✅ paid",
    "failed": "❌ failed",
    "canceled": "🚫 canceled",
}


def get_app_config(key: str, default: str = "") -> str:
    """
    Read runtime configuration from `st.secrets` (if configured) with safe
    fallback to `os.getenv` (populated from `.env` via `load_dotenv()`).
    """
    try:
        if key in st.secrets:
            secret_value = str(st.secrets[key]).strip()
            if secret_value:
                return secret_value
    except Exception:
        pass
    return os.getenv(key, default).strip() or default


BACKEND_URL: str = get_app_config("BACKEND_URL", DEFAULT_BACKEND_URL).rstrip("/")
FIREBASE_WEB_API_KEY: str = get_app_config("FIREBASE_WEB_API_KEY", "")


def _init_auth_session_state() -> None:
    """Ensure Firebase Auth and payment keys exist in `st.session_state`."""
    st.session_state.setdefault("user_email", None)
    st.session_state.setdefault("user_uid", None)
    st.session_state.setdefault("id_token", None)
    st.session_state.setdefault("latest_order", None)


def _clear_auth_session() -> None:
    """Clear Firebase authentication and user-scoped payment session state."""
    st.session_state["user_email"] = None
    st.session_state["user_uid"] = None
    st.session_state["id_token"] = None
    st.session_state["latest_order"] = None


def _on_travel_package_change() -> None:
    """Synchronize payment fields when user picks a preset travel package."""
    pkg_key = st.session_state.get("selected_travel_package", "")
    pkg = SAMPLE_TRAVEL_PACKAGES.get(pkg_key)
    if pkg:
        st.session_state["payment_amount"] = int(pkg["amount"])
        st.session_state["payment_service_name"] = str(pkg["service_name"])
        st.session_state["payment_order_info"] = str(pkg["order_info"])


def _format_order_status(raw_status: Any) -> str:
    status_key = str(raw_status or "").strip().lower()
    return ORDER_STATUS_BADGES.get(status_key, status_key or "unknown")


def _format_timestamp(raw_ts: Any) -> str:
    if not raw_ts:
        return "—"
    text = str(raw_ts).strip()
    return text.replace("T", " ")[:19]


def _render_vnpay_return_result(query_params: dict[str, str]) -> None:
    """
    Verify VNPAY Return URL query parameters against `GET /api/vnpay/return`
    and display transaction feedback without mutating Firestore.
    """
    st.markdown("### 📩 Kết quả trả về từ VNPAY Sandbox (Return URL)")
    try:
        response = requests.get(
            f"{BACKEND_URL}/api/vnpay/return",
            params=query_params,
            timeout=BACKEND_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        result = response.json()
    except requests.RequestException as exc:
        st.error(
            f"Không thể kết nối backend (`{BACKEND_URL}/api/vnpay/return`) "
            f"để xác thực chữ ký VNPAY: {exc}"
        )
    else:
        is_valid = bool(result.get("is_valid"))
        is_success = bool(result.get("is_success"))
        response_code = str(result.get("response_code") or "")
        message = str(result.get("message") or "")
        txn_ref = str(result.get("txn_ref") or query_params.get("vnp_TxnRef", ""))
        amount_vnd = int(result.get("amount") or 0)
        transaction_no = str(result.get("transaction_no") or "")
        bank_code = str(result.get("bank_code") or "")

        if not is_valid:
            st.error(
                f"🚨 **Sai chữ ký (Invalid Signature)!** Dữ liệu trả về cho đơn `{txn_ref}` "
                f"không hợp lệ hoặc đã bị chỉnh sửa. ({message})"
            )
        elif is_success:
            st.success(
                f"✅ **Thanh toán thành công (Mã `00`)!** Đơn hàng `{txn_ref}` — "
                f"Số tiền **{amount_vnd:,} ₫**."
            )
        elif response_code == "51":
            st.error(
                f"❌ **Không đủ số dư (Mã `51`)** cho đơn `{txn_ref}` — {message}"
            )
        elif response_code == "24":
            st.warning(
                f"🚫 **Khách hàng hủy giao dịch (Mã `24`)** cho đơn `{txn_ref}` — {message}"
            )
        else:
            st.error(
                f"❌ **Giao dịch không thành công (Mã `{response_code or 'N/A'}`)** "
                f"cho đơn `{txn_ref}` — {message}"
            )

        res_col1, res_col2, res_col3, res_col4 = st.columns(4)
        res_col1.metric("Mã đơn (TxnRef)", txn_ref or "—")
        res_col2.metric("Số tiền", f"{amount_vnd:,} ₫")
        res_col3.metric("Mã phản hồi", response_code or "—")
        res_col4.metric("Mã GD VNPAY", transaction_no or bank_code or "—")

        st.info(
            "ℹ️ **Lưu ý quan trọng:** Kết quả từ Return URL chỉ dùng để hiển thị ngay cho người dùng "
            "và **không cập nhật cơ sở dữ liệu**. Trạng thái chính thức của đơn hàng trên Firestore "
            "chỉ được xác nhận và cập nhật bởi **VNPAY IPN (`/api/vnpay/ipn`)**."
        )

    if st.button(
        "🧹 Xóa tham số kết quả / Giao dịch mới",
        key="btn_clear_vnpay_return",
    ):
        st.query_params.clear()
        st.session_state["latest_order"] = None
        st.rerun()


_init_auth_session_state()


# ---------------------------------------------------------------------------
# Helper Functions & Session-State Callbacks
# ---------------------------------------------------------------------------
def _set_state_value(state_key: str, value: str, clear_key: str | None = None) -> None:
    """Safely update a session_state key before widget instantiation."""
    st.session_state[state_key] = value
    if clear_key is not None:
        st.session_state[clear_key] = ""


def render_sample_buttons(
    tab_key: str,
    state_key: str,
    samples: dict[str, str],
    clear_key: str | None = None,
) -> None:
    """Render quick-fill Sample Text buttons backed by `on_click` callbacks."""
    st.caption("Quick Test — Sample Text (Vietnamese & English):")
    cols = st.columns(len(samples))
    for idx, (label, text) in enumerate(samples.items()):
        cols[idx].button(
            f"📝 {label}",
            key=f"{tab_key}_sample_{idx}",
            use_container_width=True,
            on_click=_set_state_value,
            args=(state_key, text, clear_key),
        )


def sentiment_badge(label: str) -> str:
    """Return an emoji-decorated label for sentiment display."""
    upper = label.upper()
    if upper == "POSITIVE":
        return "🟢 POSITIVE"
    if upper == "NEGATIVE":
        return "🔴 NEGATIVE"
    return "⚪ NOT MENTIONED"


def render_translation_banner(result: dict) -> None:
    """Display detected language and translated English text when translation occurred."""
    detected = result.get("detected_lang", "unknown")
    lang_label = LANG_DISPLAY.get(detected, f"🌐 {detected.upper()}")

    if result.get("translation_error"):
        st.warning(
            f"⚠️ Detected language: **{lang_label}**, but automatic translation failed "
            f"(`{result['translation_error']}`). Analyzed original text instead."
        )
        return

    if result.get("was_translated") and result.get("translated_text"):
        escaped_translation = html.escape(result["translated_text"])
        st.markdown(
            f"""
            <div class="translation-box">
                <div><b>🌐 Auto-Translation Preprocessing:</b> {lang_label} ➡️ 🇬🇧 English (en)</div>
                <div style="margin-top:6px;"><b>Translated English Text:</b> {escaped_translation}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Detected Language: **{lang_label}** (processed directly without translation)")


def swap_translation_direction() -> None:
    """
    Swap translation direction between English -> Vietnamese and Vietnamese -> English
    smoothly using `st.session_state`, moving any existing translated output into the
    input box so users can immediately translate back.
    """
    current = st.session_state.get("translator_direction", "vi_to_en")
    new_direction = "en_to_vi" if current == "vi_to_en" else "vi_to_en"
    st.session_state["translator_direction"] = new_direction

    previous_output = st.session_state.get("translator_output", "").strip()
    if previous_output:
        st.session_state["translator_input"] = previous_output
        st.session_state["translator_output"] = ""
    else:
        st.session_state["translator_input"] = next(
            iter(SAMPLE_TEXTS["translator"][new_direction].values())
        )
        st.session_state["translator_output"] = ""
    st.session_state["translator_meta"] = None


# ---------------------------------------------------------------------------
# Sidebar — Firebase Authentication, Architecture & Model Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("✈️ MyTravelHelper")
    st.caption("Multilingual (VI / EN) Free Local HF NLP + Google Translate + VNPAY")

    st.divider()
    st.subheader("🔐 Tài khoản (Firebase Auth)")
    if st.session_state.get("id_token"):
        st.success(f"Đã đăng nhập:\n\n**{st.session_state.get('user_email', '')}**")
        st.caption(f"UID: `{st.session_state.get('user_uid', '')}`")
        if st.button("🚪 Đăng xuất (Sign Out)", key="btn_sign_out", use_container_width=True):
            _clear_auth_session()
            st.rerun()
    else:
        auth_mode = st.radio(
            "Chọn thao tác:",
            options=["Đăng nhập (Sign In)", "Đăng ký (Sign Up)"],
            horizontal=True,
            key="auth_mode_radio",
        )
        is_sign_up = auth_mode.startswith("Đăng ký")

        with st.form("firebase_auth_form", clear_on_submit=False):
            auth_email = st.text_input(
                "Email",
                placeholder="traveler@example.com",
                key="auth_email_input",
            )
            auth_password = st.text_input(
                "Mật khẩu",
                type="password",
                placeholder="Nhập mật khẩu (tối thiểu 6 ký tự)",
                key="auth_password_input",
            )
            submit_label = "📝 Đăng ký (Sign Up)" if is_sign_up else "🔑 Đăng nhập (Sign In)"
            auth_submitted = st.form_submit_button(
                submit_label,
                type="primary",
                use_container_width=True,
            )

        if auth_submitted:
            clean_email = auth_email.strip()
            if not clean_email or not auth_password:
                st.warning("Vui lòng nhập đầy đủ Email và Mật khẩu.")
            elif is_sign_up and len(auth_password) < 6:
                st.warning("Mật khẩu đăng ký phải có ít nhất 6 ký tự.")
            else:
                try:
                    with st.spinner("Đang xác thực với Firebase..."):
                        if is_sign_up:
                            auth_res = firebase_sign_up(
                                clean_email,
                                auth_password,
                                api_key=FIREBASE_WEB_API_KEY or None,
                            )
                        else:
                            auth_res = firebase_sign_in(
                                clean_email,
                                auth_password,
                                api_key=FIREBASE_WEB_API_KEY or None,
                            )
                    st.session_state["user_email"] = auth_res["email"]
                    st.session_state["user_uid"] = auth_res["localId"]
                    st.session_state["id_token"] = auth_res["idToken"]
                    st.rerun()
                except (FirebaseAuthError, ValueError) as exc:
                    st.error(f"Xác thực thất bại: {exc}")

    st.divider()
    st.subheader("Active Local Models & Services")
    st.markdown(
        f"""
        - **Translation (Free):**
          `googletrans 4.x` (`translator.py`)
        - **Sentiment Analysis:**
          `{SENTIMENT_MODEL_ID}`
        - **Zero-Shot (ABSA / Intent / Topic):**
          `{ZERO_SHOT_MODEL_ID}`
        - **Named Entity Recognition (NER):**
          `{NER_MODEL_ID}`
        """
    )

    st.divider()
    st.subheader("Analysis Settings")
    absa_min_score = st.slider(
        "ABSA Min Aspect Confidence",
        min_value=0.10,
        max_value=0.80,
        value=0.25,
        step=0.05,
        help="Sentences whose highest aspect probability is below this value are labeled 'other'.",
    )
    topic_threshold = st.slider(
        "Topic Detection Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Topics scoring at or above this threshold are highlighted as detected.",
    )

    st.divider()
    st.info(
        "Vietnamese inputs are automatically translated to English via `translator.py` "
        "before running local CPU Hugging Face models cached with `@st.cache_resource`."
    )


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>✈️ MyTravelHelper — Multilingual AI Travel Assistant</h1>
        <p>Nhập tiếng Việt hoặc tiếng Anh để phân tích cảm xúc & khía cạnh (ABSA), nhận diện ý định & thực thể (NER), phát hiện chủ đề đa nhãn, dịch thuật Anh ↔ Việt miễn phí và thanh toán dịch vụ qua VNPAY Sandbox.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Detect VNPAY Sandbox Return URL query parameters on redirect
_vnpay_query_params: dict[str, str] = st.query_params.to_dict()
_has_vnpay_return: bool = (
    "vnp_TxnRef" in _vnpay_query_params and "vnp_SecureHash" in _vnpay_query_params
)
if _has_vnpay_return:
    st.info(
        f"🔔 Đã nhận kết quả trả về từ VNPAY Sandbox cho đơn hàng "
        f"**`{_vnpay_query_params.get('vnp_TxnRef', '')}`**. "
        "Vui lòng chuyển sang tab **💳 Thanh toán (VNPAY Sandbox)** để xem kết quả xác thực chi tiết."
    )


# ---------------------------------------------------------------------------
# Initialize Session State Defaults
# ---------------------------------------------------------------------------
st.session_state.setdefault("absa_input", next(iter(SAMPLE_TEXTS["absa"].values())))
st.session_state.setdefault("intent_input", next(iter(SAMPLE_TEXTS["intent_ner"].values())))
st.session_state.setdefault("topic_input", next(iter(SAMPLE_TEXTS["topics"].values())))
st.session_state.setdefault("translator_direction", "vi_to_en")
st.session_state.setdefault(
    "translator_input",
    next(iter(SAMPLE_TEXTS["translator"]["vi_to_en"].values())),
)
st.session_state.setdefault("translator_output", "")
st.session_state.setdefault("translator_meta", None)

_default_pkg_label = next(iter(SAMPLE_TRAVEL_PACKAGES.keys()))
_default_pkg = SAMPLE_TRAVEL_PACKAGES[_default_pkg_label]
st.session_state.setdefault("selected_travel_package", _default_pkg_label)
st.session_state.setdefault("payment_amount", int(_default_pkg["amount"]))
st.session_state.setdefault("payment_service_name", str(_default_pkg["service_name"]))
st.session_state.setdefault("payment_order_info", str(_default_pkg["order_info"]))


# ---------------------------------------------------------------------------
# Main Tabs (4 NLP/Translator Tabs + VNPAY Sandbox Payment Tab)
# ---------------------------------------------------------------------------
tab_absa, tab_intent, tab_topics, tab_translator, tab_payment = st.tabs(
    [
        "😊 Sentiment & ABSA",
        "🧭 Intent & NER",
        "🏷️ Topic Detection",
        "🌐 Text Translator",
        "💳 Thanh toán (VNPAY Sandbox)",
    ]
)

# ===========================================================================
# TAB 1: Sentiment Analysis & Aspect-Based Sentiment Analysis (VI / EN)
# ===========================================================================
with tab_absa:
    st.subheader("Overall Sentiment & Aspect-Based Sentiment Analysis (ABSA)")
    st.write(
        "Nhập đánh giá du lịch bằng **tiếng Việt hoặc tiếng Anh**. Hệ thống tự động nhận diện ngôn ngữ, "
        "dịch sang tiếng Anh (nếu là tiếng Việt), chấm cảm xúc tổng thể và phân tích chi tiết theo từng "
        "khía cạnh (`price`, `service`, `rooms`, `food`)."
    )

    render_sample_buttons("tab1", "absa_input", SAMPLE_TEXTS["absa"])

    selected_aspects = st.multiselect(
        "Aspects to evaluate:",
        options=["price", "service", "rooms", "food", "location", "cleanliness", "wifi"],
        default=DEFAULT_ASPECT_LABELS,
    )

    absa_text = st.text_area(
        "Enter a hotel or restaurant review (Vietnamese or English):",
        key="absa_input",
        height=145,
        placeholder="Ví dụ: Phòng rất sạch sẽ và rộng rãi, nhưng giá phòng hơi cao và đồ ăn sáng nguội...",
    )

    if st.button("Analyze Sentiment & ABSA", key="btn_absa", type="primary"):
        if not absa_text.strip():
            st.warning("Please enter a travel review first.")
        elif not selected_aspects:
            st.warning("Please select at least one aspect.")
        else:
            with st.spinner("Detecting language, translating (if needed), and running ABSA..."):
                absa_res = analyze_absa(
                    absa_text,
                    aspect_labels=selected_aspects,
                    min_aspect_score=absa_min_score,
                )

            render_translation_banner(absa_res)

            # Overall Sentiment Section
            overall = absa_res["overall_sentiment"]
            col_metric, col_bar = st.columns([1, 2])
            with col_metric:
                st.metric(
                    label="Overall Review Sentiment",
                    value=sentiment_badge(overall["label"]),
                    delta=f"Confidence: {overall['score']:.1%}",
                )
            with col_bar:
                st.write("**Overall Confidence Meter**")
                st.progress(overall["score"], text=f"{overall['label']} ({overall['score']:.2%})")

            # Visual Aspect Summary Cards
            st.markdown("#### Aspect Summary Dashboard")
            summary = absa_res["aspect_summary"]
            card_cols = st.columns(len(summary))
            for idx, item in enumerate(summary):
                dom = item["dominant_sentiment"]
                border_color = (
                    "#22C55E" if dom == "POSITIVE" else "#EF4444" if dom == "NEGATIVE" else "#94A3B8"
                )
                conf_display = f"{item['avg_confidence']:.1%}" if item["mentions"] > 0 else "—"
                card_cols[idx].markdown(
                    f"""
                    <div class="aspect-card" style="border-top: 4px solid {border_color};">
                        <div style="font-size:0.85rem;color:#64748B;text-transform:uppercase;font-weight:700;">
                            {item['aspect']}
                        </div>
                        <div style="font-size:1.05rem;font-weight:700;margin:6px 0;">
                            {sentiment_badge(dom)}
                        </div>
                        <div style="font-size:0.85rem;color:#334155;">
                            Confidence: <b>{conf_display}</b><br/>
                            Mentions: <b>{item['mentions']}</b>
                            (👍 {item['positive_count']} / 👎 {item['negative_count']})
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            # Visual Chart of Signed Aspect Sentiment Scores (-1.0 to +1.0)
            mentioned = [s for s in summary if s["mentions"] > 0]
            if mentioned:
                st.markdown("#### Aspect Sentiment Polarity Chart (-1.0 Negative to +1.0 Positive)")
                chart_df = pd.DataFrame(mentioned).set_index("aspect")[["signed_score"]]
                chart_df.columns = ["Signed Sentiment Score"]
                st.bar_chart(chart_df)

            # Detailed Sentence-Level Breakdown Table
            st.markdown("#### Sentence-by-Sentence Aspect & Sentiment Breakdown")
            df_sentences = pd.DataFrame(absa_res["sentence_results"])
            df_display = pd.DataFrame(
                {
                    "Sentence (Processed EN)": df_sentences["sentence"],
                    "Assigned Aspect": df_sentences["aspect"].str.upper(),
                    "Aspect Confidence": df_sentences["aspect_score"].map(lambda x: f"{x:.2%}"),
                    "Sentiment": df_sentences["sentiment"].map(sentiment_badge),
                    "Sentiment Confidence": df_sentences["sentiment_score"].map(lambda x: f"{x:.2%}"),
                }
            )
            st.dataframe(df_display, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 2: Intent Classification & Named Entity Recognition (VI / EN)
# ===========================================================================
with tab_intent:
    st.subheader("Traveler Intent Classification & Named Entity Extraction (NER)")
    st.write(
        "Hỗ trợ nhập yêu cầu du lịch bằng **tiếng Việt hoặc tiếng Anh**. Tự động dịch sang tiếng Anh "
        "(nếu cần), phân loại ý định (`book hotel`, `find restaurant`, `ask for directions`, "
        "`flight inquiry`, `complaint`) và trích xuất, highlight thực thể (`LOC`, `ORG`, `PER`, `MISC`)."
    )

    render_sample_buttons("tab2", "intent_input", SAMPLE_TEXTS["intent_ner"])

    custom_intents = st.multiselect(
        "Candidate Intents:",
        options=DEFAULT_INTENT_LABELS + ["cancel booking", "currency exchange", "visa inquiry"],
        default=DEFAULT_INTENT_LABELS,
    )

    intent_text = st.text_area(
        "Enter a traveler message or query (Vietnamese or English):",
        key="intent_input",
        height=120,
        placeholder="Ví dụ: Tôi muốn đặt phòng tại khách sạn InterContinental Đà Nẵng gần bán đảo Sơn Trà...",
    )

    if st.button("Classify Intent & Extract Entities", key="btn_intent", type="primary"):
        if not intent_text.strip():
            st.warning("Please enter a traveler message first.")
        elif not custom_intents:
            st.warning("Please select at least one candidate intent.")
        else:
            with st.spinner("Translating (if needed), classifying intent, and extracting entities..."):
                res = analyze_intent_and_entities(intent_text, intent_labels=custom_intents)

            render_translation_banner(res)

            top_col, chart_col = st.columns([1, 2])
            with top_col:
                st.metric(
                    label="Predicted Primary Intent",
                    value=res["top_intent"].upper(),
                    delta=f"Confidence: {res['top_intent_score']:.1%}",
                )
                st.markdown("**Entity Legend:**")
                legend_html = " ".join(
                    f"<span style='background:{cfg['bg']};border:1px solid {cfg['border']};"
                    f"color:{cfg['text']};padding:2px 8px;border-radius:6px;font-size:0.8rem;"
                    f"font-weight:600;margin-right:4px;display:inline-block;margin-bottom:4px;'>"
                    f"{code}: {cfg['label']}</span>"
                    for code, cfg in ENTITY_COLORS.items()
                )
                st.markdown(legend_html, unsafe_allow_html=True)

            with chart_col:
                st.markdown("**Intent Probability Distribution**")
                intent_df = pd.DataFrame(res["intent_scores"]).set_index("intent")
                intent_df.columns = ["Confidence"]
                st.bar_chart(intent_df, horizontal=True)

            st.markdown("#### Highlighted Entities in Processed Query")
            st.markdown(res["highlighted_html"], unsafe_allow_html=True)

            st.markdown("#### Extracted Entities Table")
            if res["entities"]:
                ent_df = pd.DataFrame(res["entities"])
                ent_df["Confidence"] = ent_df["score"].map(lambda s: f"{s:.2%}")
                ent_df["Type"] = ent_df["entity_group"].map(
                    lambda g: f"{g} ({ENTITY_COLORS.get(g, {}).get('label', g)})"
                )
                st.dataframe(
                    ent_df[["word", "Type", "Confidence", "start", "end"]].rename(
                        columns={"word": "Entity", "start": "Start", "end": "End"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No named entities (LOC, ORG, PER, MISC) were detected in this query.")


# ===========================================================================
# TAB 3: Multi-Label Travel Topic Detection (VI / EN)
# ===========================================================================
with tab_topics:
    st.subheader("Multi-Label Travel Topic Detection")
    st.write(
        "Nhập review hoặc bài viết du lịch bằng **tiếng Việt hoặc tiếng Anh**. Hệ thống tự động dịch sang "
        "tiếng Anh (nếu cần) và phát hiện nhiều chủ đề cùng lúc với `multi_label=True`."
    )

    render_sample_buttons("tab3", "topic_input", SAMPLE_TEXTS["topics"])

    selected_topics = st.multiselect(
        "Candidate Travel Topics:",
        options=DEFAULT_TOPIC_LABELS + ["nightlife", "shopping", "weather", "family travel"],
        default=DEFAULT_TOPIC_LABELS,
    )

    topic_text = st.text_area(
        "Enter travel text, blog excerpt, or review (Vietnamese or English):",
        key="topic_input",
        height=140,
        placeholder="Ví dụ: Chúng tôi thuê homestay ở Hội An giá rẻ, đi tàu hỏa ra Đà Nẵng và ăn mì Quảng...",
    )

    if st.button("Detect Travel Topics", key="btn_topics", type="primary"):
        if not topic_text.strip():
            st.warning("Please enter travel text to analyze.")
        elif not selected_topics:
            st.warning("Please select at least one topic label.")
        else:
            with st.spinner("Translating (if needed) and detecting multi-label topics..."):
                res = detect_topics(
                    topic_text,
                    topic_labels=selected_topics,
                    threshold=topic_threshold,
                )

            render_translation_banner(res)

            st.markdown(f"#### Detected Topics (Score >= {topic_threshold:.0%})")
            if res["detected_topics"]:
                pills_html = "".join(
                    f"<span class='topic-pill'>🏷️ {item['topic'].title()} ({item['score']:.1%})</span>"
                    for item in res["detected_topics"]
                )
                st.markdown(pills_html, unsafe_allow_html=True)
            else:
                st.info(
                    f"No topics exceeded the threshold of {topic_threshold:.0%}. "
                    "Try lowering the threshold in the sidebar."
                )

            st.markdown("#### Topic Confidence Bar Chart")
            topic_df = pd.DataFrame(res["all_scores"])
            chart_data = topic_df.set_index("topic")[["score"]].rename(columns={"score": "Score"})
            st.bar_chart(chart_data, horizontal=True)

            st.markdown("#### Detailed Topic Scores")
            table_df = pd.DataFrame(
                {
                    "Topic": topic_df["topic"].str.title(),
                    "Score": topic_df["score"].map(lambda x: f"{x:.2%}"),
                    "Status": topic_df["detected"].map(
                        lambda d: "✅ Detected" if d else "➖ Below Threshold"
                    ),
                }
            )
            st.dataframe(table_df, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 4 (NEW): Bilingual Travel Text Translator (EN <-> VI with Swap)
# ===========================================================================
with tab_translator:
    st.subheader("🌐 Travel Text Translator (English ↔ Vietnamese)")
    st.write(
        "Dịch nhanh đoạn văn du lịch hai chiều giữa **Tiếng Việt** và **Tiếng Anh** bằng `translator.py` "
        "(`googletrans` 4.x miễn phí). Nhấn nút **⇄ Swap Languages** để đảo chiều dịch mượt mà."
    )

    direction = st.session_state["translator_direction"]
    if direction == "vi_to_en":
        src_code, dest_code = "vi", "en"
        src_label, dest_label = "🇻🇳 Vietnamese (Tiếng Việt)", "🇬🇧 English (Tiếng Anh)"
        placeholder_txt = "Nhập đoạn văn tiếng Việt cần dịch sang tiếng Anh..."
    else:
        src_code, dest_code = "en", "vi"
        src_label, dest_label = "🇬🇧 English (Tiếng Anh)", "🇻🇳 Vietnamese (Tiếng Việt)"
        placeholder_txt = "Enter an English travel paragraph to translate into Vietnamese..."

    # Direction header with mandatory Swap button using st.session_state callback
    dir_col1, swap_col, dir_col2 = st.columns([4, 2, 4])
    with dir_col1:
        st.markdown(f"<div class='lang-pill'>From: {src_label}</div>", unsafe_allow_html=True)
    with swap_col:
        st.button(
            "⇄ Swap Languages",
            key="btn_swap_languages",
            use_container_width=True,
            on_click=swap_translation_direction,
            help="Đảo chiều dịch giữa Tiếng Việt → Tiếng Anh và Tiếng Anh → Tiếng Việt",
        )
    with dir_col2:
        st.markdown(f"<div class='lang-pill'>To: {dest_label}</div>", unsafe_allow_html=True)

    st.markdown("")
    render_sample_buttons(
        f"tab4_{direction}",
        "translator_input",
        SAMPLE_TEXTS["translator"][direction],
        clear_key="translator_output",
    )

    in_col, out_col = st.columns(2)
    with in_col:
        source_paragraph = st.text_area(
            f"Source Text ({src_label}):",
            key="translator_input",
            height=190,
            placeholder=placeholder_txt,
        )
        translate_clicked = st.button(
            f"Translate ({src_code.upper()} ➡️ {dest_code.upper()})",
            key="btn_translate_text",
            type="primary",
            use_container_width=True,
        )

    if translate_clicked:
        if not source_paragraph.strip():
            st.warning("Please enter text to translate.")
        else:
            with st.spinner(f"Translating from {src_code.upper()} to {dest_code.upper()}..."):
                trans_result = translate_text(source_paragraph, src=src_code, dest=dest_code)

            if trans_result["success"]:
                st.session_state["translator_output"] = trans_result["translated_text"]
                st.session_state["translator_meta"] = trans_result
            else:
                st.error(
                    f"Translation failed due to a network or service error: "
                    f"{trans_result.get('error', 'Unknown error')}"
                )

    with out_col:
        st.markdown(f"**Translated Text ({dest_label}):**")
        translated_output = st.session_state.get("translator_output", "")
        if translated_output:
            st.markdown(
                f"<div class='translated-output-card'>{html.escape(translated_output)}</div>",
                unsafe_allow_html=True,
            )
            meta = st.session_state.get("translator_meta")
            if meta:
                word_count = len(translated_output.split())
                st.caption(
                    f"Source: `{meta['src_lang']}` ➡️ Target: `{meta['dest_lang']}` | "
                    f"Words: {word_count} | Characters: {len(translated_output)}"
                )
        else:
            st.markdown(
                "<div class='translated-output-card' style='color:#64748B;'>"
                "Bản dịch sẽ hiển thị tại đây sau khi bạn nhấn nút Translate..."
                "</div>",
                unsafe_allow_html=True,
            )


# ===========================================================================
# TAB 5: VNPAY Sandbox Payment & Cloud Firestore Order History
# ===========================================================================
with tab_payment:
    st.subheader("💳 Thanh toán dịch vụ du lịch (VNPAY Sandbox)")
    st.write(
        "Tạo đơn hàng du lịch MyTravelHelper được bảo vệ bằng **Firebase Auth**, "
        "thanh toán thử nghiệm qua cổng **VNPAY Sandbox API v2.1.0**, và theo dõi trạng thái "
        "đơn hàng đồng bộ từ **Cloud Firestore**."
    )

    # 1) Automatically verify VNPAY Return URL params if present
    if _has_vnpay_return:
        _render_vnpay_return_result(_vnpay_query_params)
        st.divider()

    # 2) Access Control: require Firebase ID token in session_state
    id_token = st.session_state.get("id_token")
    if not id_token:
        st.warning(
            "🔒 **Vui lòng đăng nhập để sử dụng tính năng thanh toán!**\n\n"
            "Hãy mở **Sidebar bên trái**, chọn **Đăng nhập (Sign In)** hoặc **Đăng ký (Sign Up)** "
            "bằng tài khoản Firebase để tạo đơn hàng VNPAY Sandbox và xem lịch sử đơn hàng của bạn."
        )
    else:
        auth_headers = {"Authorization": f"Bearer {id_token}"}

        # --- Section A: Create Order & Redirect to VNPAY Sandbox ---
        st.markdown("### 🛒 Tạo đơn hàng & Thanh toán qua VNPAY")
        st.caption(
            f"Tài khoản đang thanh toán: **{st.session_state.get('user_email', '')}** | "
            f"Backend API: `{BACKEND_URL}`"
        )

        st.selectbox(
            "Chọn nhanh gói dịch vụ du lịch mẫu hoặc tùy chỉnh:",
            options=list(SAMPLE_TRAVEL_PACKAGES.keys()),
            key="selected_travel_package",
            on_change=_on_travel_package_change,
        )

        pkg_col1, pkg_col2 = st.columns(2)
        with pkg_col1:
            order_amount = st.number_input(
                "Số tiền thanh toán (VND):",
                min_value=5_000,
                max_value=999_000_000,
                step=10_000,
                key="payment_amount",
                help="VNPAY Sandbox yêu cầu số tiền hợp lệ lớn hơn 0 VND (khuyến nghị từ 5,000 VND).",
            )
            order_service_name = st.text_input(
                "Tên dịch vụ (tùy chọn):",
                key="payment_service_name",
                placeholder="Ví dụ: Tour Đà Nẵng 3N2Đ",
            )
        with pkg_col2:
            order_description = st.text_input(
                "Nội dung / Mô tả đơn hàng:",
                key="payment_order_info",
                placeholder="Ví dụ: Thanh toán Tour Đà Nẵng 3N2Đ MyTravelHelper",
            )
            order_locale = st.selectbox(
                "Ngôn ngữ cổng thanh toán VNPAY:",
                options=["vn", "en"],
                index=0,
                key="payment_locale",
            )

        if st.button(
            "💳 Tạo đơn & Thanh toán qua VNPAY",
            key="btn_create_vnpay_order",
            type="primary",
        ):
            clean_info = order_description.strip()
            if int(order_amount) <= 0:
                st.warning("Số tiền thanh toán phải lớn hơn 0 VND.")
            elif not clean_info:
                st.warning("Vui lòng nhập nội dung / mô tả đơn hàng.")
            else:
                payload: dict[str, Any] = {
                    "amount": int(order_amount),
                    "order_info": clean_info,
                    "locale": order_locale,
                }
                if order_service_name.strip():
                    payload["service_name"] = order_service_name.strip()

                try:
                    with st.spinner("Đang tạo đơn hàng trên Firestore và ký URL VNPAY..."):
                        resp = requests.post(
                            f"{BACKEND_URL}/api/orders/create",
                            json=payload,
                            headers=auth_headers,
                            timeout=BACKEND_TIMEOUT_SECONDS,
                        )
                    if resp.status_code == 401:
                        st.error(
                            "Phiên đăng nhập Firebase đã hết hạn hoặc không hợp lệ (HTTP 401). "
                            "Vui lòng đăng xuất và đăng nhập lại ở Sidebar."
                        )
                    elif not resp.ok:
                        detail = ""
                        try:
                            detail = str(resp.json().get("detail", resp.text))
                        except ValueError:
                            detail = resp.text
                        st.error(f"Không thể tạo đơn hàng (HTTP {resp.status_code}): {detail}")
                    else:
                        st.session_state["latest_order"] = resp.json()
                except requests.RequestException as exc:
                    st.error(
                        f"Không thể kết nối tới FastAPI backend (`{BACKEND_URL}`). "
                        f"Hãy chắc chắn server đang chạy (`uvicorn backend:app --reload --port 8000`).\n\n"
                        f"Chi tiết: `{exc}`"
                    )

        latest_order = st.session_state.get("latest_order")
        if latest_order:
            st.success(
                f"✅ Đã tạo đơn hàng **`{latest_order.get('order_id', '')}`** "
                f"— Trạng thái: **`{latest_order.get('status', 'pending')}`** "
                f"— Số tiền: **{int(latest_order.get('amount', 0)):,} ₫**"
            )
            st.link_button(
                "Thanh toán trên VNPAY Sandbox",
                str(latest_order.get("payment_url", "")),
                type="primary",
                use_container_width=True,
            )

        st.divider()

        # --- Section B: Order History from Cloud Firestore ---
        hist_col1, hist_col2 = st.columns([4, 1])
        with hist_col1:
            st.markdown("### 📋 Lịch sử đơn hàng (Cloud Firestore)")
        with hist_col2:
            if st.button(
                "🔄 Làm mới trạng thái",
                key="btn_refresh_orders",
                use_container_width=True,
            ):
                st.rerun()

        try:
            with st.spinner("Đang tải danh sách đơn hàng từ Firestore..."):
                orders_resp = requests.get(
                    f"{BACKEND_URL}/api/orders",
                    headers=auth_headers,
                    timeout=BACKEND_TIMEOUT_SECONDS,
                )
            if orders_resp.status_code == 401:
                st.error(
                    "Phiên đăng nhập đã hết hạn (HTTP 401). Vui lòng đăng nhập lại ở Sidebar."
                )
            elif not orders_resp.ok:
                st.error(
                    f"Không thể tải lịch sử đơn hàng (HTTP {orders_resp.status_code}): "
                    f"{orders_resp.text}"
                )
            else:
                orders_payload = orders_resp.json()
                orders_list = (
                    orders_payload.get("orders", [])
                    if isinstance(orders_payload, dict)
                    else orders_payload
                )

                if not orders_list:
                    st.info("Bạn chưa có đơn hàng nào. Hãy tạo một đơn hàng mẫu ở phía trên!")
                else:
                    rows = []
                    for item in orders_list:
                        vnp_data = item.get("vnp_data") or {}
                        rows.append(
                            {
                                "Mã đơn hàng": item.get("order_id", ""),
                                "Dịch vụ": item.get("service_name") or "—",
                                "Mô tả": item.get("order_info", ""),
                                "Số tiền (VND)": f"{int(item.get('amount', 0)):,} ₫",
                                "Trạng thái": _format_order_status(item.get("status")),
                                "Mã GD VNPAY": item.get("vnp_TransactionNo")
                                or vnp_data.get("vnp_TransactionNo")
                                or "—",
                                "Mã phản hồi": item.get("vnp_ResponseCode")
                                or vnp_data.get("vnp_ResponseCode")
                                or "—",
                                "Tạo lúc (UTC)": _format_timestamp(item.get("created_at")),
                                "Cập nhật (UTC)": _format_timestamp(item.get("updated_at")),
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True,
                    )
        except requests.RequestException as exc:
            st.warning(
                f"Chưa kết nối được tới backend (`{BACKEND_URL}/api/orders`) để tải lịch sử đơn hàng. "
                f"Hãy khởi chạy FastAPI bằng `uvicorn backend:app --reload --port 8000`.\n\n"
                f"Chi tiết: `{exc}`"
            )
