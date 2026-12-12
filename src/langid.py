"""Word-level reasoning language profiler for Marathi, Hindi, Roman Marathi, and English.

Each word in a thinking trace falls into one of two scripts:
- Latin letters: English vs. Roman-script Marathi -> labelled by L3Cube MeLID-RoBERTa.
- Devanagari: Marathi vs. Hindi -> distinguished via high-frequency marker words.
"""

import re

WORD = re.compile(r"[\u0900-\u097f]+|[A-Za-z]+")
DEVA = re.compile(r"[\u0900-\u097f]")

# Words that differ between Marathi and Hindi. Expand as you read more traces.
MARATHI_MARKERS = {
    "आहे", "आहेत", "आणि", "म्हणून", "मध्ये", "नाही", "किती",
    "एकूण", "पण", "म्हणजे", "होता", "होती",
}
HINDI_MARKERS = {
    "है", "हैं", "और", "इसलिए", "मैं", "नहीं", "कितने", "कितना",
    "कुल", "लेकिन", "था", "थे", "थी",
}


def profile(thinking, latin_labeller=None):
    """Compute script/language shares and Marathi vs. Hindi marker counts."""
    words = WORD.findall(thinking)
    deva = [w for w in words if DEVA.search(w)]
    latin = [w for w in words if not DEVA.search(w)]

    labels = (
        latin_labeller(latin)
        if (latin_labeller and latin)
        else ["en"] * len(latin)
    )
    roman_mr = labels.count("mr")
    english = labels.count("en")

    m = sum(w in MARATHI_MARKERS for w in deva)
    h = sum(w in HINDI_MARKERS for w in deva)
    total = len(deva) + roman_mr + english

    share = lambda x: round(x / total, 3) if total else 0.0
    return {
        "n_words": total,
        "share_devanagari": share(len(deva)),
        "share_roman_marathi": share(roman_mr),
        "share_english": share(english),
        "marathi_markers": m,
        "hindi_markers": h,
        "looks_hindi": h > m,
    }


def dominant(p, threshold=0.6):
    """Return the dominant language label for a profile dict."""
    parts = {
        "devanagari": p["share_devanagari"],
        "roman_marathi": p["share_roman_marathi"],
        "english": p["share_english"],
    }
    lang = max(parts, key=parts.get)
    if parts[lang] < threshold:
        return "mixed"
    if lang == "devanagari":
        return "hindi" if p["looks_hindi"] else "marathi"
    return lang


def load_melid_labeller(device=0, model_name="l3cube-pune/me-lid-roberta", label_map=None):
    """Load the MeLID-RoBERTa token-classification pipeline and return a labeller fn.

    NOTE: On first run, inspect the printed `id2label` dict to verify `label_map`
    matches the model's exact label names.
    """
    from transformers import pipeline

    lid = pipeline(
        "token-classification",
        model=model_name,
        aggregation_strategy="first",
        device=device,
    )
    print("MeLID id2label:", lid.model.config.id2label)

    # Verified on Kaggle against l3cube-pune/me-lid-roberta id2label:
    # {0: 'Marathi', 1: 'English', 2: 'Other'}
    mapping = label_map or {
        "Marathi": "mr",
        "English": "en",
        "Other": "other",
        "MR": "mr",
        "EN": "en",
    }

    def melid_labeller(latin_words, chunk=100):
        labels = []
        for i in range(0, len(latin_words), chunk):
            text = " ".join(latin_words[i : i + chunk])
            for ent in lid(text):
                # One grouped entity can span several neighbouring words with the same label.
                n = len(ent["word"].split())
                labels.extend([mapping.get(ent["entity_group"], "other")] * n)
        return labels

    return melid_labeller
