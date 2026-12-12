"""Resumable vLLM runner for evaluating reasoning models across all 7 conditions.

Designed for Kaggle GPU T4 x2 (`dtype="half"`, `tensor_parallel_size=2`).
Results are appended to JSONL after every batch, and already-completed problem IDs
are skipped on restart so an interrupted session costs nothing.

Usage (Kaggle / GPU machine):
    python src/run_model.py --model Qwen/Qwen3-4B --model-name qwen3-4b
    python src/run_model.py --model Qwen/Qwen3-4B --model-name qwen3-4b --pilot
"""

import argparse
import json
import os
import time

from prompts import CONDITIONS, build_prompt


def run_condition(
    llm,
    tok,
    problems,
    model_name,
    condition,
    params,
    batch=100,
    output_dir="outputs",
):
    """Run one condition in batches, appending to JSONL and skipping done IDs."""
    path = os.path.join(output_dir, model_name, f"{condition}.jsonl")
    os.makedirs(os.path.dirname(path), exist_ok=True)

    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            done = {json.loads(line)["id"] for line in f if line.strip()}

    todo = [p for p in problems if p["id"] not in done]
    if not todo:
        print(f"{condition}: already complete ({len(done)}/{len(problems)})")
        return

    for i in range(0, len(todo), batch):
        chunk = todo[i : i + batch]
        t0 = time.time()
        prompts = [build_prompt(tok, p, condition) for p in chunk]
        outs = llm.generate(prompts, params)

        with open(path, "a", encoding="utf-8") as f:
            for p, o in zip(chunk, outs):
                c = o.outputs[0]
                row = {
                    "id": p["id"],
                    "model": model_name,
                    "condition": condition,
                    "text": c.text,
                    "finish_reason": c.finish_reason,
                    "n_tokens": len(c.token_ids),
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        elapsed = max(time.time() - t0, 1e-6)
        print(
            f"{condition}: {i + len(chunk)}/{len(todo)}  "
            f"{n_tok / elapsed:.0f} tokens/s"
        )


def parse_args():
    parser = argparse.ArgumentParser(description="Run reasoning models via vLLM.")
    parser.add_argument("--model", required=True, help="Hugging Face model ID (e.g. Qwen/Qwen3-4B)")
    parser.add_argument("--model-name", required=True, help="Short output folder name (e.g. qwen3-4b)")
    parser.add_argument("--problems", default="data/problems_300.jsonl")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--conditions", nargs="*", default=list(CONDITIONS.keys()))
    parser.add_argument("--batch", type=int, default=100)
    parser.add_argument("--pilot", action="store_true", help="Run only the first 20 problems")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N problems")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--max-tokens", type=int, default=6144)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    with open(args.problems, encoding="utf-8") as f:
        problems = [json.loads(line) for line in f if line.strip()]

    if args.pilot:
        problems = problems[:20]
    elif args.limit is not None:
        problems = problems[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(
        model=args.model,
        dtype="half",  # T4 cannot run bfloat16
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    )

    # Sampling settings recommended on the Qwen3 model page for thinking mode
    params = SamplingParams(
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )

    for cond in args.conditions:
        if cond not in CONDITIONS:
            raise ValueError(f"Unknown condition: {cond!r}. Expected one of {list(CONDITIONS)}")
        run_condition(
            llm,
            tok,
            problems,
            args.model_name,
            cond,
            params,
            batch=args.batch,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
