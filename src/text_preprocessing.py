"""Negation-aware NLP preprocessing and lexical signal extraction for Customer Remarks."""

from __future__ import annotations

import re
from typing import Dict, List

import numpy as np
import pandas as pd

# Comprehensive English contraction expansion map (preserves negation polarity)
CONTRACTIONS: Dict[str, str] = {
    "can't": "cannot",
    "won't": "will not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "hasn't": "has not",
    "haven't": "have not",
    "hadn't": "had not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "mustn't": "must not",
    "needn't": "need not",
    "it's": "it is",
    "that's": "that is",
    "what's": "what is",
    "there's": "there is",
    "i'm": "i am",
    "i've": "i have",
    "i'll": "i will",
    "i'd": "i would",
    "you're": "you are",
    "you've": "you have",
    "you'll": "you will",
    "they're": "they are",
    "they've": "they have",
    "we're": "we are",
    "we've": "we have",
    "he's": "he is",
    "she's": "she is",
    "let's": "let us",
    "ain't": "is not",
}

_CONTRACTION_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS.keys()) + r")\b",
    flags=re.IGNORECASE,
)

# Stopwords carefully exclude negations & sentiment intensifiers ("not", "no", "never", "very")
NEGATION_AWARE_STOPWORDS = {
    "a", "an", "the", "and", "or", "if", "as", "at", "by", "for", "from",
    "in", "into", "of", "on", "to", "with", "is", "am", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "having", "do", "does", "did",
    "doing", "this", "that", "these", "those", "i", "me", "my", "myself", "we",
    "our", "ours", "you", "your", "yours", "he", "him", "his", "she", "her",
    "hers", "it", "its", "they", "them", "their", "theirs", "which", "who",
    "whom", "what", "where", "when", "why", "how", "will", "would", "shall",
    "should", "can", "could", "may", "might", "must", "so", "than", "then",
    "there", "here", "such", "also", "just", "about", "after", "before", "up",
    "out", "all", "any", "both", "each", "few", "other", "some", "own", "same",
}

# Domain typo & slang rephrasing observed in Flipkart Customer Remarks
REPHRASE_MAP: Dict[str, str] = {
    "godd": "good",
    "gud": "good",
    "gd": "good",
    "coustomer": "customer",
    "costumer": "customer",
    "custmer": "customer",
    "cheep": "cheap",
    "thnx": "thanks",
    "thnks": "thanks",
    "thx": "thanks",
    "tq": "thanks",
    "ty": "thanks",
    "thankyou": "thank you",
    "pls": "please",
    "plz": "please",
    "okk": "ok",
    "okay": "ok",
    "wrost": "worst",
    "wrst": "worst",
    "pathetc": "pathetic",
    "disapointed": "disappointed",
    "disapointing": "disappointing",
    "resolvd": "resolved",
    "servce": "service",
    "servis": "service",
    "suport": "support",
    "exelent": "excellent",
    "excellant": "excellent",
    "nyc": "nice",
    "awsm": "awesome",
    "awsome": "awesome",
    "froud": "fraud",
    "frod": "fraud",
}

# Lightweight morphological normalizer (avoids external NLTK corpus dependency)
IRREGULAR_LEMMAS: Dict[str, str] = {
    "worse": "bad",
    "worst": "worst",
    "better": "good",
    "best": "best",
    "resolved": "resolve",
    "resolving": "resolve",
    "resolves": "resolve",
    "cancelled": "cancel",
    "canceled": "cancel",
    "cancelling": "cancel",
    "canceling": "cancel",
    "delayed": "delay",
    "delaying": "delay",
    "delays": "delay",
    "refunded": "refund",
    "refunding": "refund",
    "refunds": "refund",
    "delivered": "deliver",
    "delivering": "deliver",
    "delivery": "deliver",
    "cheated": "cheat",
    "cheating": "cheat",
    "disappointed": "disappoint",
    "disappointing": "disappoint",
    "disappointment": "disappoint",
    "satisfied": "satisfy",
    "satisfying": "satisfy",
    "satisfaction": "satisfy",
    "helpful": "help",
    "helped": "help",
    "helping": "help",
    "issues": "issue",
    "problems": "problem",
    "services": "service",
    "products": "product",
    "returns": "return",
    "returned": "return",
    "returning": "return",
    "ordered": "order",
    "orders": "order",
    "ordering": "order",
    "working": "work",
    "worked": "work",
    "works": "work",
    "talking": "talk",
    "talked": "talk",
    "calling": "call",
    "called": "call",
    "calls": "call",
    "waiting": "wait",
    "waited": "wait",
    "closed": "close",
    "closing": "close",
    "received": "receive",
    "receiving": "receive",
    "replaced": "replace",
    "replacing": "replace",
    "replacement": "replace",
    "damaged": "damage",
    "broken": "break",
    "missing": "miss",
    "wasting": "waste",
    "wasted": "waste",
    "disconnected": "disconnect",
    "disconnecting": "disconnect",
    "rude": "rude",
    "rudely": "rude",
    "politely": "polite",
    "nicely": "nice",
    "quickly": "quick",
    "faster": "fast",
    "fastest": "fast",
    "slowly": "slow",
    "pathetic": "pathetic",
    "useless": "useless",
    "horrible": "horrible",
    "terrible": "terrible",
    "thanks": "thank",
    "thankful": "thank",
}

POSITIVE_LEXICON = {
    "good", "very", "nice", "thank", "excellent", "best", "happy", "great",
    "awesome", "super", "fast", "quick", "polite", "helpful", "solve", "resolve",
    "satisfy", "love", "amazing", "fine", "ok", "well", "appreciate", "kind",
    "professional", "smooth", "perfect", "cool", "wonderful", "cooperative",
}

NEGATIVE_LEXICON = {
    "bad", "worst", "poor", "pathetic", "useless", "rude", "horrible", "terrible",
    "cheat", "fraud", "scam", "waste", "disappoint", "delay", "late", "slow",
    "cancel", "damage", "break", "miss", "wrong", "fake", "cheap", "loss",
    "problem", "issue", "disconnect", "unprofessional", "irresponsible", "angry",
    "frustrate", "annoying", "horrendous", "nonsense", "fail", "failed", "unable",
    "unhelpful", "careless", "never", "not", "no", "nothing",
}

NEGATION_WORDS = {"no", "not", "nor", "never", "neither", "cannot", "without", "nothing"}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_DIGIT_WORD_RE = re.compile(r"\b\w*\d\w*\b")
_PUNCT_RE = re.compile(r"[^\w\s]")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_MULTISPACE_RE = re.compile(r"\s+")


def expand_contractions(text: str) -> str:
    """Step 1: Normalize curly apostrophes & expand English contractions preserving negation."""
    normalized = text.replace("\u2019", "'").replace("\u2018", "'")
    return _CONTRACTION_RE.sub(
        lambda m: CONTRACTIONS.get(m.group(0).lower(), m.group(0)), normalized
    )


def lowercase_text(text: str) -> str:
    """Step 2: Normalize text to lowercase."""
    return text.lower()


def remove_punctuation(text: str) -> str:
    """Step 4: Strip punctuation characters."""
    return _PUNCT_RE.sub(" ", text)


def remove_urls_and_digit_words(text: str) -> str:
    """Step 3: Remove URLs and tokens containing digits before punctuation stripping."""
    no_url = _URL_RE.sub(" ", text)
    return _DIGIT_WORD_RE.sub(" ", no_url)


def remove_stopwords_and_whitespace(text: str) -> str:
    """Step 5: Remove non-informative stopwords while keeping negation words."""
    tokens = [w for w in text.split() if w not in NEGATION_AWARE_STOPWORDS]
    return _MULTISPACE_RE.sub(" ", " ".join(tokens)).strip()


def rephrase_text(text: str) -> str:
    """Step 6: Collapse elongated letters and standardize common Flipkart typos."""
    collapsed = _REPEAT_CHAR_RE.sub(r"\1\1", text)
    words = [REPHRASE_MAP.get(w, w) for w in collapsed.split()]
    return " ".join(words)


def tokenize_text(text: str) -> List[str]:
    """Step 7: Tokenize cleaned text into alphabetic word tokens."""
    return re.findall(r"[a-z]+", text)


_PROTECTED_LY_WORDS = frozenset(
    {
        "reply",
        "supply",
        "apply",
        "comply",
        "imply",
        "multiply",
        "rely",
        "family",
        "daily",
        "early",
        "july",
        "holy",
        "ugly",
        "ally",
        "belly",
        "bully",
        "folly",
        "fully",
        "rally",
        "silly",
        "tally",
        "costly",
        "friendly",
        "timely",
        "likely",
        "unlikely",
    }
)
_PROTECTED_ED_WORDS = frozenset({"embed", "shred", "naked", "wicked", "sacred", "hundred"})
_DOUBLE_CONSONANTS_TO_UNWRAP = frozenset({"b", "g", "m", "n", "p", "r", "t"})


def normalize_token(token: str) -> str:
    """Step 8: Deterministic morphological lemmatization / suffix normalization."""
    if token in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[token]
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ing"):
        base = token[:-3]
        if base in {"cancell", "travell", "modell", "labell"}:
            return base[:-1]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLE_CONSONANTS_TO_UNWRAP:
            base = base[:-1]
        return base
    if (
        len(token) > 4
        and token.endswith("ed")
        and token not in _PROTECTED_ED_WORDS
        and not token.endswith("eed")
    ):
        base = token[:-2]
        if base in {"cancell", "travell", "modell", "labell"}:
            return base[:-1]
        if len(base) >= 3 and base[-1] == base[-2] and base[-1] in _DOUBLE_CONSONANTS_TO_UNWRAP:
            base = base[:-1]
        return base
    if len(token) > 5 and token.endswith("ily") and token not in _PROTECTED_LY_WORDS:
        return token[:-3] + "y"
    if len(token) > 5 and token.endswith("ly") and token not in _PROTECTED_LY_WORDS:
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize_tokens(tokens: List[str]) -> List[str]:
    """Apply morphological normalization across a token list."""
    return [normalize_token(tok) for tok in tokens]


def preprocess_remark(text: str) -> str:
    """Run the complete 8-step textual cleaning & normalization pipeline."""
    if not text or not isinstance(text, str):
        return ""
    s = expand_contractions(text)
    s = lowercase_text(s)
    s = remove_urls_and_digit_words(s)
    s = remove_punctuation(s)
    s = rephrase_text(s)
    s = remove_stopwords_and_whitespace(s)
    tokens = tokenize_text(s)
    norm_tokens = normalize_tokens(tokens)
    return " ".join(norm_tokens)


def extract_text_meta_features(remarks_series: pd.Series) -> pd.DataFrame:
    """Step 9: Extract structural, punctuation, negation, and lexical sentiment signals.

    Note: Question marks (`??` from exported emojis), exclamation points, character
    length, and negation-adjusted lexical polarity carry strong signal before punctuation
    stripping removes them.
    """
    raw = remarks_series.astype("string").fillna("").astype(str)
    stripped = raw.str.strip()

    char_len = stripped.str.len().astype(np.int32)
    word_count = stripped.str.split().str.len().fillna(0).astype(np.int16)
    avg_word_len = np.where(word_count > 0, char_len / np.maximum(word_count, 1), 0.0)
    qmark_count = stripped.str.count(r"\?").astype(np.int16)
    excl_count = stripped.str.count(r"!").astype(np.int16)
    digit_count = stripped.str.count(r"\d").astype(np.int16)
    upper_chars = stripped.str.count(r"[A-Z]").astype(np.int16)
    alpha_chars = stripped.str.count(r"[A-Za-z]").astype(np.int16)
    upper_ratio = np.where(alpha_chars > 0, upper_chars / np.maximum(alpha_chars, 1), 0.0)

    cleaned_texts = [preprocess_remark(t) for t in stripped]
    pos_counts = np.zeros(len(cleaned_texts), dtype=np.int16)
    neg_counts = np.zeros(len(cleaned_texts), dtype=np.int16)
    negation_counts = np.zeros(len(cleaned_texts), dtype=np.int16)
    polarity_scores = np.zeros(len(cleaned_texts), dtype=np.float32)

    for i, ctext in enumerate(cleaned_texts):
        if not ctext:
            continue
        toks = ctext.split()
        pos = 0
        neg = 0
        negations = 0
        for idx, tok in enumerate(toks):
            prev_negated = idx > 0 and toks[idx - 1] in NEGATION_WORDS
            if tok in NEGATION_WORDS:
                negations += 1
            if tok in POSITIVE_LEXICON:
                if prev_negated:
                    neg += 2  # "not good" flips strongly negative
                else:
                    pos += 1
            elif tok in NEGATIVE_LEXICON and tok not in NEGATION_WORDS:
                if prev_negated:
                    pos += 1  # e.g. "no issue", "no problem"
                else:
                    neg += 1
        pos_counts[i] = pos
        neg_counts[i] = neg
        negation_counts[i] = negations
        polarity_scores[i] = (pos - neg) / float(len(toks) + 1)

    return pd.DataFrame(
        {
            "cleaned_remarks": cleaned_texts,
            "remarks_char_len": char_len.to_numpy(),
            "remarks_log1p_len": np.log1p(char_len.to_numpy()),
            "remarks_word_count": word_count.to_numpy(),
            "remarks_avg_word_len": avg_word_len.astype(np.float32),
            "remarks_qmark_count": qmark_count.to_numpy(),
            "remarks_excl_count": excl_count.to_numpy(),
            "remarks_digit_flag": (digit_count.to_numpy() > 0).astype(np.int8),
            "remarks_upper_ratio": upper_ratio.astype(np.float32),
            "lex_pos_count": pos_counts,
            "lex_neg_count": neg_counts,
            "lex_negation_count": negation_counts,
            "lex_polarity_score": polarity_scores,
        },
        index=remarks_series.index,
    )
