"""Answer extraction and scoring for GSM8K-Indic model outputs.

Handles:
- Splitting thinking (`</think>`) from the final answer
- Devanagari digits (०१२३४५६७८९)
- Indian and Western comma formats (1,250 and 1,00,000)
- Nested braces inside `\\boxed{...}`
- Missing boxes (fallback to last number in the answer part)
- Truncated outputs (finish_reason == "length" or missing `</think>`)
"""

import re

DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def split_output(text):
    """Return (thinking, answer_part). No '</think>' means the model was cut off."""
    if "</think>" in text:
        return tuple(text.split("</think>", 1))
    return text, ""


def last_boxed(text):
    """Contents of the last \\boxed{...}, allowing nested braces inside it."""
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    i, depth = start + len("\\boxed{"), 1
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i:j]
    return None


def to_number(s):
    """Parse a numeric string, stripping commas and trailing periods."""
    try:
        return float(s.replace(",", "").rstrip("."))  # handles 1,250 and 1,00,000
    except ValueError:
        return None


def extract_answer(answer_part):
    """Extract (number, source) from the post-</think> answer part."""
    t = answer_part.translate(DEVA_DIGITS)
    box = last_boxed(t)
    if box is not None:
        boxed_nums = NUMBER.findall(box)
        if boxed_nums:
            return to_number(boxed_nums[-1]), "boxed"
    nums = NUMBER.findall(t)
    return (to_number(nums[-1]), "last_number") if nums else (None, "none")


def gold_number(answer_field):
    """Extract the gold numeric answer from a raw number or GSM8K '#### 72' string."""
    s = str(answer_field)
    if "####" in s:  # full GSM8K solution ending in '#### 72'
        s = s.split("####")[-1]
    return to_number(s.strip().translate(DEVA_DIGITS))


def score(text, gold, finish_reason):
    """Score a single model output against a numeric gold answer."""
    thinking, answer_part = split_output(text)
    pred, how = extract_answer(answer_part)
    return {
        "pred": pred,
        "found_by": how,
        "thinking": thinking,
        "correct": (
            pred is not None and gold is not None and abs(pred - gold) < 1e-6
        ),
        "truncated": finish_reason == "length" or "</think>" not in text,
    }
