"""
MyTravelHelper — Streamlit Web Application
==========================================
An interactive AI Travel Assistant powered by free, local CPU Hugging Face
Transformers pipelines (no paid APIs).
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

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
    analyze_sentiment,
    detect_topics,
)

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MyTravelHelper — AI Travel Assistant",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle custom styling for badges and cards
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
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Helper Functions for UI Rendering
# ---------------------------------------------------------------------------
def render_sample_buttons(tab_key: str, state_key: str, samples: dict[str, str]) -> None:
    """Render quick-fill Sample Text buttons that update a text_area via session_state."""
    st.caption("Quick Test — Sample Text:")
    cols = st.columns(len(samples))
    for idx, (label, text) in enumerate(samples.items()):
        if cols[idx].button(f"📝 {label}", key=f"{tab_key}_sample_{idx}", use_container_width=True):
            st.session_state[state_key] = text


def sentiment_badge(label: str) -> str:
    """Return an emoji-decorated label for sentiment display."""
    upper = label.upper()
    if upper == "POSITIVE":
        return "🟢 POSITIVE"
    if upper == "NEGATIVE":
        return "🔴 NEGATIVE"
    return "⚪ NOT MENTIONED"


# ---------------------------------------------------------------------------
# Sidebar — Architecture & Model Configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("✈️ MyTravelHelper")
    st.caption("100% Free & Local Hugging Face NLP Assistant (CPU-Optimized)")

    st.divider()
    st.subheader("Active Local Models")
    st.markdown(
        f"""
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
        "Models are cached in memory via `@st.cache_resource`. "
        "The first run downloads weights locally; subsequent queries run instantly."
    )


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>✈️ MyTravelHelper — AI Travel NLP Assistant</h1>
        <p>Analyze travel reviews, extract aspect-level feedback, classify traveler intents with NER highlighting, and detect multi-label travel topics — 100% locally on CPU.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Initialize Session State Defaults
# ---------------------------------------------------------------------------
st.session_state.setdefault("sentiment_input", next(iter(SAMPLE_TEXTS["sentiment"].values())))
st.session_state.setdefault("absa_input", next(iter(SAMPLE_TEXTS["absa"].values())))
st.session_state.setdefault("intent_input", next(iter(SAMPLE_TEXTS["intent_ner"].values())))
st.session_state.setdefault("topic_input", next(iter(SAMPLE_TEXTS["topics"].values())))


# ---------------------------------------------------------------------------
# Main 4 Tabs
# ---------------------------------------------------------------------------
tab_sentiment, tab_absa, tab_intent, tab_topics = st.tabs(
    [
        "😊 Sentiment Analysis",
        "🔍 Aspect-Based Sentiment (ABSA)",
        "🧭 Intent & NER Extraction",
        "🏷️ Multi-Label Topic Detection",
    ]
)

# ===========================================================================
# TAB 1: Overall Review Sentiment Analysis
# ===========================================================================
with tab_sentiment:
    st.subheader("Overall Travel Review Sentiment Analysis")
    st.write(
        "Evaluate the overall polarity (Positive / Negative) and sentence-by-sentence sentiment "
        "of any hotel, flight, restaurant, or destination review."
    )

    render_sample_buttons("tab1", "sentiment_input", SAMPLE_TEXTS["sentiment"])

    sentiment_text = st.text_area(
        "Enter a travel review (English):",
        key="sentiment_input",
        height=130,
        placeholder="Paste a travel review here...",
    )

    if st.button("Analyze Sentiment", key="btn_sentiment", type="primary"):
        if not sentiment_text.strip():
            st.warning("Please enter a travel review to analyze.")
        else:
            with st.spinner("Running Sentiment Analysis on CPU..."):
                res = analyze_sentiment(sentiment_text)

            overall = res["overall"]
            col1, col2 = st.columns([1, 2])
            with col1:
                st.metric(
                    label="Overall Sentiment",
                    value=sentiment_badge(overall["label"]),
                    delta=f"Confidence: {overall['score']:.1%}",
                )
            with col2:
                st.write("**Confidence Meter**")
                st.progress(overall["score"], text=f"{overall['label']} ({overall['score']:.2%})")

            if res["sentences"]:
                st.markdown("#### Sentence-Level Sentiment Breakdown")
                df_sent = pd.DataFrame(res["sentences"])
                df_sent["Confidence"] = df_sent["score"].map(lambda s: f"{s:.2%}")
                df_sent["Sentiment"] = df_sent["label"].map(sentiment_badge)
                st.dataframe(
                    df_sent[["sentence", "Sentiment", "Confidence"]].rename(
                        columns={"sentence": "Sentence"}
                    ),
                    use_container_width=True,
                    hide_index=True,
                )


# ===========================================================================
# TAB 2: Aspect-Based Sentiment Analysis (ABSA)
# ===========================================================================
with tab_absa:
    st.subheader("Aspect-Based Sentiment Analysis (ABSA)")
    st.write(
        "Automatically splits a travel review into sentences, assigns each sentence to a key "
        "aspect (`price`, `service`, `rooms`, `food`) via Zero-Shot Classification, and scores "
        "sentiment (Positive/Negative + confidence) per aspect."
    )

    render_sample_buttons("tab2", "absa_input", SAMPLE_TEXTS["absa"])

    selected_aspects = st.multiselect(
        "Aspects to evaluate:",
        options=["price", "service", "rooms", "food", "location", "cleanliness", "wifi"],
        default=DEFAULT_ASPECT_LABELS,
    )

    absa_text = st.text_area(
        "Enter a detailed hotel or restaurant review (English):",
        key="absa_input",
        height=150,
        placeholder="Example: The rooms were spotless, but the price was too high...",
    )

    if st.button("Run ABSA Analysis", key="btn_absa", type="primary"):
        if not absa_text.strip():
            st.warning("Please enter a review first.")
        elif not selected_aspects:
            st.warning("Please select at least one aspect.")
        else:
            with st.spinner("Running Zero-Shot Aspect Detection & Sentiment Scoring..."):
                absa_res = analyze_absa(
                    absa_text,
                    aspect_labels=selected_aspects,
                    min_aspect_score=absa_min_score,
                )

            overall = absa_res["overall_sentiment"]
            st.markdown(
                f"**Overall Review Sentiment:** {sentiment_badge(overall['label'])} "
                f"(`{overall['score']:.2%}`)"
            )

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
                    "Sentence": df_sentences["sentence"],
                    "Assigned Aspect": df_sentences["aspect"].str.upper(),
                    "Aspect Confidence": df_sentences["aspect_score"].map(lambda x: f"{x:.2%}"),
                    "Sentiment": df_sentences["sentiment"].map(sentiment_badge),
                    "Sentiment Confidence": df_sentences["sentiment_score"].map(lambda x: f"{x:.2%}"),
                }
            )
            st.dataframe(df_display, use_container_width=True, hide_index=True)


# ===========================================================================
# TAB 3: Intent Classification & Entity Extraction (NER)
# ===========================================================================
with tab_intent:
    st.subheader("Traveler Intent Classification & Named Entity Extraction (NER)")
    st.write(
        "Classify what the traveler wants to do (`book hotel`, `find restaurant`, "
        "`ask for directions`, `flight inquiry`, `complaint`) and automatically extract & highlight "
        "named entities (`LOC`, `ORG`, `PER`, `MISC`)."
    )

    render_sample_buttons("tab3", "intent_input", SAMPLE_TEXTS["intent_ner"])

    custom_intents = st.multiselect(
        "Candidate Intents:",
        options=DEFAULT_INTENT_LABELS + ["cancel booking", "currency exchange", "visa inquiry"],
        default=DEFAULT_INTENT_LABELS,
    )

    intent_text = st.text_area(
        "Enter a traveler message or query (English):",
        key="intent_input",
        height=115,
        placeholder="Example: Book a room at Hilton Tokyo near Shibuya for Sarah Johnson...",
    )

    if st.button("Classify Intent & Extract Entities", key="btn_intent", type="primary"):
        if not intent_text.strip():
            st.warning("Please enter a traveler message first.")
        elif not custom_intents:
            st.warning("Please select at least one candidate intent.")
        else:
            with st.spinner("Running Zero-Shot Intent Classification & BERT NER..."):
                res = analyze_intent_and_entities(intent_text, intent_labels=custom_intents)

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

            st.markdown("#### Highlighted Entities in Traveler Query")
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
# TAB 4: Multi-Label Travel Topic Detection
# ===========================================================================
with tab_topics:
    st.subheader("Multi-Label Travel Topic Detection")
    st.write(
        "Detect multiple travel topics simultaneously (`multi_label=True`) from travel blogs, "
        "trip reports, or customer reviews and visualize confidence scores."
    )

    render_sample_buttons("tab4", "topic_input", SAMPLE_TEXTS["topics"])

    selected_topics = st.multiselect(
        "Candidate Travel Topics:",
        options=DEFAULT_TOPIC_LABELS + ["nightlife", "shopping", "weather", "family travel"],
        default=DEFAULT_TOPIC_LABELS,
    )

    topic_text = st.text_area(
        "Enter travel text, blog excerpt, or review (English):",
        key="topic_input",
        height=140,
        placeholder="Paste a travel story or review covering multiple topics...",
    )

    if st.button("Detect Travel Topics", key="btn_topics", type="primary"):
        if not topic_text.strip():
            st.warning("Please enter travel text to analyze.")
        elif not selected_topics:
            st.warning("Please select at least one topic label.")
        else:
            with st.spinner("Running Multi-Label Zero-Shot Topic Detection..."):
                res = detect_topics(
                    topic_text,
                    topic_labels=selected_topics,
                    threshold=topic_threshold,
                )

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
