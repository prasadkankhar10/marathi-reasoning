"""Prompt and prefill builders for the 7 experimental conditions.

To force a reasoning language, each forced condition does two things:
1. Appends an English instruction to the user question.
2. Prefills the first sentence of the model's thinking right after `<think>\n`.

Because the prefill is part of the prompt, it does not appear in the model's
generated output, so Step 5 (language ID) only counts words the model wrote.
"""

ANSWER_RULE = "Solve the problem. Give the final answer as a single number inside \\boxed{}."

# (instruction added to the question, first sentence of the thinking)
FORCE = {
    "free": ("", ""),
    "en": (
        "Think step by step in English only.",
        "Okay, let me solve this step by step in English.",
    ),
    "mr": (
        "Think step by step in Marathi only, written in Devanagari script.",
        "ठीक आहे, हा प्रश्न टप्प्याटप्प्याने मराठीत सोडवू या.",
    ),
}

# condition -> (question field in problems_300.jsonl, reasoning instruction key)
CONDITIONS = {
    "E-free": ("en", "free"),
    "D-free": ("mr_deva", "free"),
    "D-en": ("mr_deva", "en"),
    "D-mr": ("mr_deva", "mr"),
    "R-free": ("mr_roman", "free"),
    "R-en": ("mr_roman", "en"),
    "R-mr": ("mr_roman", "mr"),
}


def build_prompt(tok, problem, condition):
    """Build the full chat-templated prompt (including thinking prefill)."""
    field, force = CONDITIONS[condition]
    instruction, prefix = FORCE[force]

    user = problem[field] + "\n\n" + ANSWER_RULE
    if instruction:
        user += " " + instruction

    prompt = tok.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if not prompt.rstrip().endswith("<think>"):  # some templates open it already
        prompt += "<think>\n"
    return prompt + prefix
