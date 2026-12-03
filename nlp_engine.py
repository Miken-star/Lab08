"""
MyTravelHelper — Core NLP Engine Module
=======================================
Provides cached, CPU-optimized Hugging Face Transformers pipelines and
business-logic helpers for travel review & traveler query analysis:
  1. Overall Sentiment Analysis
  2. Aspect-Based Sentiment Analysis (ABSA)
  3. Intent Classification & Named Entity Recognition (NER)
  4. Multi-Label Travel Topic Detection

All models are free, open-source, English-capable, and run 100% locally on CPU
without any paid external APIs.
"""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st
from transformers import pipeline

# ---------------------------------------------------------------------------
# Model Identifiers (Optimized for CPU & Streamlit Community Cloud < 2.7 GB RAM)
# ---------------------------------------------------------------------------
SENTIMENT_MODEL_ID = "distilbert-base-uncased-finetuned-sst-2-english"
ZERO_SHOT_MODEL_ID = "MoritzLaurer/DeBERTa-v3-small-mnli-fever-docnli-ling-2c"
NER_MODEL_ID = "dslim/bert-base-NER"

# ---------------------------------------------------------------------------
# Default Travel Domain Labels
# ---------------------------------------------------------------------------
DEFAULT_ASPECT_LABELS = ["price", "service", "rooms", "food"]

DEFAULT_INTENT_LABELS = [
    "book hotel",
    "find restaurant",
    "ask for directions",
    "flight inquiry",
    "complaint",
]

DEFAULT_TOPIC_LABELS = [
    "accommodation",
    "transportation",
    "local cuisine",
    "sightseeing",
    "budget",
    "safety",
]

# Entity color palette for HTML highlighting in Streamlit UI
ENTITY_COLORS: dict[str, dict[str, str]] = {
    "LOC": {"bg": "#DBEAFE", "border": "#3B82F6", "text": "#1E3A8A", "label": "Location"},
    "ORG": {"bg": "#FEF3C7", "border": "#F59E0B", "text": "#78350F", "label": "Organization"},
    "PER": {"bg": "#DCFCE7", "border": "#22C55E", "text": "#14532D", "label": "Person"},
    "MISC": {"bg": "#F3E8FF", "border": "#A855F7", "text": "#581C87", "label": "Miscellaneous"},
}

# ---------------------------------------------------------------------------
# Curated Sample Texts for Quick Testing in UI & Notebook
# ---------------------------------------------------------------------------
SAMPLE_TEXTS: dict[str, dict[str, str]] = {
    "sentiment": {
        "Positive Boutique Hotel": (
            "We had an unforgettable stay at the riverside boutique hotel in Kyoto! "
            "The staff welcomed us warmly with matcha tea, and the suite had a breathtaking "
            "view of the garden. Everything felt calm, spotless, and thoughtfully designed."
        ),
        "Negative Airport Transfer": (
            "Our shuttle never showed up at the terminal and nobody answered the support line "
            "for over an hour. We ended up paying triple for a late-night cab. "
            "It was a stressful and disappointing start to our vacation."
        ),
        "Mixed City Break": (
            "The central location near the metro station made exploring effortless. "
            "Unfortunately, street noise kept us awake past midnight and the air conditioning "
            "barely cooled the bedroom."
        ),
    },
    "absa": {
        "Mixed Luxury Hotel Review": (
            "The rooms were spacious, spotless, and had an incredible ocean view. "
            "However, the room price felt way too expensive for what was included. "
            "The front desk service was exceptionally friendly and checked us in early. "
            "Unfortunately, the breakfast food was cold and lacked variety."
        ),
        "Budget Hostel Stay": (
            "The nightly price was unbeatable for backpackers on a tight budget. "
            "The shared rooms were cramped and the beds squeaked all night. "
            "Reception service was slow and unhelpful when we asked for extra towels. "
            "On the bright side, the homemade street food served at the rooftop cafe was delicious."
        ),
        "Resort & Spa Experience": (
            "Our suite rooms were beautifully decorated with plush bedding and a private balcony. "
            "Dinner food at the seafood grill was fresh and full of local flavor. "
            "Poolside service was attentive and always brought cold water promptly. "
            "Overall the package price offered great value for a five-star resort."
        ),
    },
    "intent_ner": {
        "Hotel Booking (Paris)": (
            "Hi, my name is Sarah Johnson and I want to book a 3-night stay at Hilton Paris Opera "
            "near the Eiffel Tower next Friday."
        ),
        "Restaurant Search (Tokyo)": (
            "Can you recommend an authentic Japanese ramen restaurant near Shibuya Station in Tokyo "
            "for David Chen tonight?"
        ),
        "Flight Inquiry (Singapore)": (
            "What is the baggage allowance for Singapore Airlines flight SQ321 departing from "
            "London Heathrow to Changi Airport?"
        ),
        "Directions Request (Rome)": (
            "How do I get from Roma Termini station to the Colosseum by metro without getting lost?"
        ),
        "Customer Complaint (Resort)": (
            "I want to file a formal complaint against Marriott Beach Resort in Phuket because "
            "Manager Alex Brown refused to refund our double-charged reservation."
        ),
    },
    "topics": {
        "Backpacking Southeast Asia": (
            "We stayed at a cozy family guesthouse in Hanoi for under $20 a night, took the "
            "overnight sleeper train to Da Nang, and tried amazing pho and banh mi at local night "
            "markets. Walking around the Old Quarter felt very safe even late in the evening."
        ),
        "European City Tour": (
            "Buying a 72-hour metro pass in Vienna saved us a lot of money while hopping between "
            "Schonbrunn Palace, Belvedere Museum, and historic cathedrals. We balanced our daily "
            "budget by grabbing fresh pastries from neighborhood bakeries."
        ),
        "Solo Safety & Transit Guide": (
            "Always book licensed airport taxis or use the express rail line when arriving late "
            "at night. Keep copies of your passport at the hotel safe and stick to well-lit "
            "main avenues in unfamiliar districts."
        ),
    },
}


# ---------------------------------------------------------------------------
# Cached Hugging Face Pipelines (@st.cache_resource prevents reloading)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading Sentiment Analysis model...")
def load_sentiment_pipeline():
    """Load and cache the CPU Sentiment Analysis pipeline."""
    return pipeline(
        task="sentiment-analysis",
        model=SENTIMENT_MODEL_ID,
        device=-1,
    )


@st.cache_resource(show_spinner="Loading Zero-Shot Classification model...")
def load_zero_shot_pipeline():
    """Load and cache the CPU Zero-Shot Classification pipeline (ABSA, Intent, Topic)."""
    return pipeline(
        task="zero-shot-classification",
        model=ZERO_SHOT_MODEL_ID,
        device=-1,
    )


@st.cache_resource(show_spinner="Loading Named Entity Recognition (NER) model...")
def load_ner_pipeline():
    """Load and cache the CPU NER pipeline with simple token aggregation."""
    return pipeline(
        task="ner",
        model=NER_MODEL_ID,
        aggregation_strategy="simple",
        device=-1,
    )


# ---------------------------------------------------------------------------
# Text Preprocessing Helpers
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Normalize whitespace and strip leading/trailing noise."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    return cleaned


def split_sentences(text: str, split_contrasts: bool = True) -> list[str]:
    """
    Split a travel review into clean sentences/clauses.

    When `split_contrasts=True`, also splits compound contrast clauses joined by
    ', but ' / ', however ' when both sides contain at least 3 words so ABSA can
    attribute distinct sentiments to different aspects within one sentence.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    # Protect common abbreviations from accidental sentence splits
    protected = re.sub(
        r"\b(Mr|Mrs|Ms|Dr|Prof|St|Mt|vs|etc|e\.g|i\.e)\.",
        r"\1<DOT>",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Split on sentence-ending punctuation or newlines
    raw_parts = re.split(r"(?<=[.!?])\s+|\n+|;\s*", protected)
    sentences: list[str] = []

    for part in raw_parts:
        part = part.replace("<DOT>", ".").strip()
        if not part:
            continue

        if split_contrasts:
            contrast_parts = re.split(
                r",\s+(?=(?:but|however|although|though|yet)\b)",
                part,
                flags=re.IGNORECASE,
            )
            if len(contrast_parts) > 1 and all(len(c.split()) >= 3 for c in contrast_parts):
                for clause in contrast_parts:
                    clause = re.sub(
                        r"^(?:but|however|although|though|yet)\s+",
                        "",
                        clause.strip(),
                        flags=re.IGNORECASE,
                    ).strip()
                    if clause:
                        sentences.append(clause)
                continue

        sentences.append(part)

    return sentences


# ---------------------------------------------------------------------------
# Task 1: Overall Sentiment Analysis
# ---------------------------------------------------------------------------
def analyze_sentiment(text: str) -> dict[str, Any]:
    """
    Analyze overall sentiment and per-sentence sentiment breakdown for a review.
    """
    cleaned = clean_text(text)
    if not cleaned:
        return {"overall": None, "sentences": []}

    clf = load_sentiment_pipeline()
    overall_raw = clf(cleaned, truncation=True)[0]
    overall = {
        "label": str(overall_raw["label"]).upper(),
        "score": round(float(overall_raw["score"]), 4),
    }

    sentences = split_sentences(cleaned, split_contrasts=False)
    sentence_results: list[dict[str, Any]] = []
    if sentences:
        preds = clf(sentences, truncation=True)
        for sent, pred in zip(sentences, preds):
            sentence_results.append(
                {
                    "sentence": sent,
                    "label": str(pred["label"]).upper(),
                    "score": round(float(pred["score"]), 4),
                }
            )

    return {"overall": overall, "sentences": sentence_results}


# ---------------------------------------------------------------------------
# Task 2: Aspect-Based Sentiment Analysis (ABSA)
# ---------------------------------------------------------------------------
def analyze_absa(
    review_text: str,
    aspect_labels: list[str] | None = None,
    min_aspect_score: float = 0.25,
) -> dict[str, Any]:
    """
    Perform Aspect-Based Sentiment Analysis (ABSA):
      1. Split the review into individual sentences/clauses.
      2. Use Zero-Shot Classification to identify the primary aspect for each sentence.
      3. Run Sentiment Analysis (POSITIVE/NEGATIVE + confidence) on each sentence.
      4. Aggregate per-aspect sentiment summaries.
    """
    labels = aspect_labels or DEFAULT_ASPECT_LABELS
    cleaned = clean_text(review_text)
    if not cleaned:
        return {"sentence_results": [], "aspect_summary": [], "overall_sentiment": None}

    zsc = load_zero_shot_pipeline()
    sent_clf = load_sentiment_pipeline()

    sentences = split_sentences(cleaned, split_contrasts=True)
    if not sentences:
        return {"sentence_results": [], "aspect_summary": [], "overall_sentiment": None}

    # Overall sentiment of the full review
    overall_raw = sent_clf(cleaned, truncation=True)[0]
    overall_sentiment = {
        "label": str(overall_raw["label"]).upper(),
        "score": round(float(overall_raw["score"]), 4),
    }

    sentence_results: list[dict[str, Any]] = []
    aspect_buckets: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in labels}

    # Batch sentiment scoring for speed on CPU
    sent_preds = sent_clf(sentences, truncation=True)

    for sent, s_pred in zip(sentences, sent_preds):
        zs_out = zsc(
            sent,
            candidate_labels=labels,
            hypothesis_template="This travel review sentence is about {}.",
            multi_label=False,
        )
        top_aspect = zs_out["labels"][0]
        top_aspect_score = round(float(zs_out["scores"][0]), 4)
        all_aspect_scores = {
            lbl: round(float(sc), 4)
            for lbl, sc in zip(zs_out["labels"], zs_out["scores"])
        }

        assigned_aspect = top_aspect if top_aspect_score >= min_aspect_score else "other"
        sentiment_label = str(s_pred["label"]).upper()
        sentiment_score = round(float(s_pred["score"]), 4)

        record = {
            "sentence": sent,
            "aspect": assigned_aspect,
            "aspect_score": top_aspect_score,
            "sentiment": sentiment_label,
            "sentiment_score": sentiment_score,
            "all_aspect_scores": all_aspect_scores,
        }
        sentence_results.append(record)

        if assigned_aspect in aspect_buckets:
            aspect_buckets[assigned_aspect].append(record)

    aspect_summary: list[dict[str, Any]] = []
    for aspect in labels:
        items = aspect_buckets[aspect]
        if not items:
            aspect_summary.append(
                {
                    "aspect": aspect,
                    "mentions": 0,
                    "positive_count": 0,
                    "negative_count": 0,
                    "dominant_sentiment": "NOT MENTIONED",
                    "avg_confidence": 0.0,
                    "signed_score": 0.0,
                }
            )
            continue

        pos_items = [x for x in items if x["sentiment"] == "POSITIVE"]
        neg_items = [x for x in items if x["sentiment"] == "NEGATIVE"]
        signed_values = [
            x["sentiment_score"] if x["sentiment"] == "POSITIVE" else -x["sentiment_score"]
            for x in items
        ]
        avg_signed = sum(signed_values) / len(signed_values)
        avg_conf = sum(x["sentiment_score"] for x in items) / len(items)

        if len(pos_items) > len(neg_items):
            dominant = "POSITIVE"
        elif len(neg_items) > len(pos_items):
            dominant = "NEGATIVE"
        else:
            dominant = "POSITIVE" if avg_signed >= 0 else "NEGATIVE"

        aspect_summary.append(
            {
                "aspect": aspect,
                "mentions": len(items),
                "positive_count": len(pos_items),
                "negative_count": len(neg_items),
                "dominant_sentiment": dominant,
                "avg_confidence": round(avg_conf, 4),
                "signed_score": round(avg_signed, 4),
            }
        )

    return {
        "sentence_results": sentence_results,
        "aspect_summary": aspect_summary,
        "overall_sentiment": overall_sentiment,
    }


# ---------------------------------------------------------------------------
# Task 3: Intent Classification & Named Entity Recognition (NER)
# ---------------------------------------------------------------------------
def analyze_intent_and_entities(
    query_text: str,
    intent_labels: list[str] | None = None,
) -> dict[str, Any]:
    """
    Classify the traveler's intent via Zero-Shot Classification and extract
    named entities (LOC, ORG, PER, MISC) via dslim/bert-base-NER.
    """
    labels = intent_labels or DEFAULT_INTENT_LABELS
    cleaned = clean_text(query_text)
    if not cleaned:
        return {
            "top_intent": None,
            "top_intent_score": 0.0,
            "intent_scores": [],
            "entities": [],
            "grouped_entities": {},
            "highlighted_html": "",
        }

    zsc = load_zero_shot_pipeline()
    ner = load_ner_pipeline()

    zs_out = zsc(
        cleaned,
        candidate_labels=labels,
        hypothesis_template="The user wants to {}.",
        multi_label=False,
    )
    intent_scores = [
        {"intent": lbl, "score": round(float(sc), 4)}
        for lbl, sc in zip(zs_out["labels"], zs_out["scores"])
    ]

    raw_entities = ner(cleaned)
    entities: list[dict[str, Any]] = []
    grouped: dict[str, list[str]] = {"LOC": [], "ORG": [], "PER": [], "MISC": []}

    for ent in raw_entities:
        group = str(ent.get("entity_group", "MISC")).upper()
        start = int(ent["start"])
        end = int(ent["end"])
        score = float(ent["score"])

        # Merge contiguous WordPiece fragments of the same entity type (e.g., "Phuke" + "t" -> "Phuket")
        if (
            entities
            and entities[-1]["entity_group"] == group
            and start == entities[-1]["end"]
        ):
            prev = entities[-1]
            prev["end"] = end
            prev["word"] = cleaned[prev["start"]:end].strip()
            prev["score"] = round((prev["score"] + score) / 2.0, 4)
            continue

        # Use exact substring from input text for clean word reconstruction
        surface_word = cleaned[start:end].strip() or str(ent["word"]).strip()
        entities.append(
            {
                "word": surface_word,
                "entity_group": group,
                "score": round(score, 4),
                "start": start,
                "end": end,
            }
        )

    for item in entities:
        group = item["entity_group"]
        grouped.setdefault(group, [])
        if item["word"] not in grouped[group]:
            grouped[group].append(item["word"])

    highlighted_html = render_highlighted_entities_html(cleaned, entities)

    return {
        "top_intent": intent_scores[0]["intent"],
        "top_intent_score": intent_scores[0]["score"],
        "intent_scores": intent_scores,
        "entities": entities,
        "grouped_entities": grouped,
        "highlighted_html": highlighted_html,
    }


def render_highlighted_entities_html(
    text: str,
    entities: list[dict[str, Any]],
) -> str:
    """Build safe, color-coded HTML spans highlighting NER entities in text."""
    if not text:
        return ""
    if not entities:
        return f"<div style='line-height:2.0;font-size:1.05rem;'>{html.escape(text)}</div>"

    sorted_entities = sorted(entities, key=lambda e: (e["start"], -e["end"]))
    parts: list[str] = []
    cursor = 0

    for ent in sorted_entities:
        start, end = ent["start"], ent["end"]
        if start < cursor or start < 0 or end > len(text):
            continue

        if start > cursor:
            parts.append(html.escape(text[cursor:start]))

        group = ent["entity_group"]
        style = ENTITY_COLORS.get(
            group,
            {"bg": "#E5E7EB", "border": "#6B7280", "text": "#111827", "label": group},
        )
        span_text = html.escape(text[start:end])
        badge = (
            f"<span style='background:{style['bg']};border:1px solid {style['border']};"
            f"color:{style['text']};padding:2px 7px;border-radius:6px;font-weight:600;"
            f"margin:0 2px;display:inline-block;'>"
            f"{span_text} "
            f"<span style='background:{style['border']};color:#FFFFFF;font-size:0.72rem;"
            f"padding:1px 5px;border-radius:4px;margin-left:4px;vertical-align:middle;'>"
            f"{html.escape(group)}</span></span>"
        )
        parts.append(badge)
        cursor = end

    if cursor < len(text):
        parts.append(html.escape(text[cursor:]))

    return (
        "<div style='line-height:2.2;font-size:1.05rem;padding:14px 16px;"
        "border-radius:10px;border:1px solid #E5E7EB;background:#FAFAFA;color:#111827;'>"
        + "".join(parts)
        + "</div>"
    )


# ---------------------------------------------------------------------------
# Task 4: Multi-Label Travel Topic Detection
# ---------------------------------------------------------------------------
def detect_topics(
    text: str,
    topic_labels: list[str] | None = None,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """
    Detect multiple travel topics simultaneously using Zero-Shot Classification
    with `multi_label=True`.
    """
    labels = topic_labels or DEFAULT_TOPIC_LABELS
    cleaned = clean_text(text)
    if not cleaned:
        return {"detected_topics": [], "all_scores": [], "threshold": threshold}

    zsc = load_zero_shot_pipeline()
    zs_out = zsc(
        cleaned,
        candidate_labels=labels,
        hypothesis_template="This text is about {}.",
        multi_label=True,
    )

    all_scores = [
        {
            "topic": lbl,
            "score": round(float(sc), 4),
            "detected": float(sc) >= threshold,
        }
        for lbl, sc in zip(zs_out["labels"], zs_out["scores"])
    ]
    detected_topics = [item for item in all_scores if item["detected"]]

    return {
        "detected_topics": detected_topics,
        "all_scores": all_scores,
        "threshold": threshold,
    }
