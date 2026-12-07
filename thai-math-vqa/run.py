# -*- coding: utf-8 -*-
"""
Thai Math VQA inference with an open-weights VLM (Qwen2.5-VL) via vLLM.

Reads a CSV (test.csv or train.csv), runs the VLM on each image, parses the
final answer, and writes a predictions CSV. For test it writes a Kaggle-ready
`id,answer` submission.

Usage (on a GPU node):
    python run.py --split test  --out submission.csv
    python run.py --split train --out train_pred.csv     # for self-eval

Key flags:
    --model   HF repo id or local path (default: Qwen2.5-VL-72B-Instruct-AWQ)
    --tp      tensor-parallel size = number of GPUs (default 4)
    --n       self-consistency samples (1 = greedy; >1 = majority vote)
    --max-len max model context length
"""
import argparse
import csv
import os
import re
import sys
from collections import Counter

# Make sibling import work regardless of CWD
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from normalize import normalize  # noqa: E402

# ---------------------------------------------------------------- prompt
SYSTEM = (
    "You are an expert mathematician who solves Thai school math problems "
    "(arithmetic, algebra, geometry, combinatorics, word problems) from images."
)

INSTRUCTION = (
    "อ่านโจทย์คณิตศาสตร์ในภาพ (ภาษาไทย) แล้วแก้ปัญหาทีละขั้นอย่างรอบคอบ\n"
    "จากนั้นตอบ **คำตอบสุดท้ายเท่านั้น** ในบรรทัดสุดท้าย โดยขึ้นต้นด้วย `ANSWER:` "
    "ตามรูปแบบนี้:\n"
    "- ถ้าเป็นจำนวน ให้ตอบตัวเลขล้วน เช่น `ANSWER: 36` หรือ `ANSWER: -2` หรือ `ANSWER: 2.8125`\n"
    "- ถ้าโจทย์ต้องการหน่วย ให้ใส่หน่วยภาษาไทยตามโจทย์ เช่น `ANSWER: 20 ตารางเซนติเมตร`, `ANSWER: 30 องศา`\n"
    "- ถ้าเป็นเศษส่วน กรณฑ์ หรือพีชคณิต ให้ใช้ LaTeX เช่น `ANSWER: $\\frac{17}{36}$`, `ANSWER: $6\\sqrt{3}$`\n"
    "- ถ้าเป็นข้อสอบแบบเลือกตอบ (ก ข ค ง จ) ให้ตอบ เช่น `ANSWER: ข้อ (จ)`\n"
    "ตอบสั้น กระชับ และต้องมีบรรทัด `ANSWER:` เสมอ"
)

ANSWER_RE = re.compile(r"ANSWER\s*[:：]\s*(.+?)\s*$", re.IGNORECASE | re.DOTALL)


def parse_answer(text: str) -> str:
    """Extract the string after the last ANSWER: marker."""
    if not text:
        return ""
    # take the LAST occurrence
    matches = list(re.finditer(r"ANSWER\s*[:：]\s*", text, re.IGNORECASE))
    if matches:
        tail = text[matches[-1].end():].strip()
        # answer is usually a single line
        tail = tail.splitlines()[0].strip() if tail else ""
        # drop trailing markdown/period noise
        tail = tail.strip().strip("*").strip()
        return tail
    # fallback: last non-empty line
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return lines[-1] if lines else ""


# ---------------------------------------------------------------- io
def read_rows(csv_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def resolve_image(data_dir, image_path):
    """The CSV stores e.g. 'images/0.jpg' but the real tree may be nested
    ('images/images/0.jpg') or flat. Try the likely locations."""
    base = os.path.basename(image_path)                       # 0.jpg
    candidates = [
        os.path.join(data_dir, image_path),                   # images/0.jpg
        os.path.join(data_dir, "images", image_path),         # images/images/0.jpg
        os.path.join(data_dir, "images", base),               # images/0.jpg
        os.path.join(data_dir, "images", "images", base),     # images/images/0.jpg
    ]
    for c in candidates:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"image not found for {image_path}; tried {candidates}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="..",
                    help="dir containing train.csv/test.csv and images/")
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--model",
                    default=os.environ.get("VQA_MODEL", "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"))
    ap.add_argument("--tp", type=int, default=int(os.environ.get("VQA_TP", "4")))
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--n", type=int, default=1, help="self-consistency samples")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N rows")
    ap.add_argument("--max-pixels", type=int, default=1280 * 28 * 28,
                    help="cap image tokens to control memory")
    args = ap.parse_args()

    # heavy imports here so --help is fast
    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    from qwen_vl_utils import process_vision_info

    data_dir = os.path.abspath(args.data_dir)
    csv_path = os.path.join(data_dir, f"{args.split}.csv")
    rows = read_rows(csv_path)
    if args.limit:
        rows = rows[:args.limit]
    print(f"[run] {len(rows)} rows from {csv_path}", flush=True)

    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_len,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=0.92,
        trust_remote_code=True,
        enforce_eager=False,
    )

    # Build prompts
    prompts = []
    for r in rows:
        img_path = resolve_image(data_dir, r["image_path"])
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "image", "image": f"file://{img_path}"},
                {"type": "text", "text": INSTRUCTION},
            ]},
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        image_inputs, _ = process_vision_info(messages)
        prompts.append({"prompt": text,
                        "multi_modal_data": {"image": image_inputs}})

    if args.n > 1:
        sp = SamplingParams(temperature=max(args.temperature, 0.7), top_p=0.95,
                            max_tokens=args.max_tokens, n=args.n, seed=0)
    else:
        sp = SamplingParams(temperature=args.temperature,
                            max_tokens=args.max_tokens, n=1)

    print(f"[run] generating with {args.model} (tp={args.tp}, n={args.n})", flush=True)
    outputs = llm.generate(prompts, sp)

    # Collect answers
    results = []
    for r, out in zip(rows, outputs):
        cands = [parse_answer(o.text) for o in out.outputs]
        cands = [c for c in cands if c]
        if not cands:
            ans = "0"
        elif len(cands) == 1:
            ans = cands[0]
        else:
            # majority vote on the NORMALIZED form, keep a raw representative
            norm2raw = {}
            votes = Counter()
            for c in cands:
                key = normalize(c)
                votes[key] += 1
                norm2raw.setdefault(key, c)
            best_key, _ = votes.most_common(1)[0]
            ans = norm2raw[best_key]
        results.append((r["id"], ans))

    # Write CSV
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for rid, ans in results:
            w.writerow([rid, ans])
    print(f"[run] wrote {len(results)} predictions -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
