# %% [markdown]
# # Thai Call Center ASR - Kaggle Inference Pipeline
#
# Test-only ASR pipeline for `individual-test-thai-call-center-asr`.
#
# Strategy:
# - Use a pretrained Whisper ASR model.
# - Group augmented files because `_phone`, `_noise`, `_fast`, `_slow`, and `_pitch`
#   have the same ground-truth text as the original audio.
# - Transcribe the clearest available representative for each group, then copy that
#   transcript to all augmented variants.
# - Write `/kaggle/working/submission.csv`.

# %%
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from IPython.display import display
except Exception:
    display = print


# %%
CFG = {
    # New recommended first try: Thai fine-tuned distilled Whisper Large V3 Turbo.
    # Other useful candidates:
    # - "openai/whisper-large-v3-turbo"
    # - "typhoon-ai/typhoon-whisper-large-v3"
    # - "openai/whisper-large-v3"
    # - "pmootr/pathumma-large-v3-dora-robust"
    # - "openai/whisper-medium"
    "model_id": "biodatlab/distill-whisper-th-large-v3",
    "language": "thai",
    "task": "transcribe",
    "batch_size": 8,
    "num_beams": 1,
    # Keep None to use Whisper's max_length=448 and avoid max_new_tokens/max_length warning.
    # If transcripts are cut off, set this to 160 or 224.
    "max_new_tokens": None,
    "auto_install_missing_packages": True,
    "use_cache": True,
    "save_every_batches": 10,
    "submit_clean_text": True,
    # Prompt Whisper toward verbatim Thai call-center style, including fillers.
    # If it makes output worse, set to "" and rerun.
    "initial_prompt": "ถอดเสียงภาษาไทยตามที่พูดจริงในบทสนทนาคอลเซ็นเตอร์ธนาคาร รวมคำว่า ค่ะ ครับ เอ่อ อืม ฮัลโหล บัญชี บัตรเครดิต สินเชื่อ โอนเงิน",
}


# %%
def ensure_packages() -> None:
    required = {
        "torch": "torch",
        "transformers": "transformers>=4.44.0",
        "accelerate": "accelerate",
        "soundfile": "soundfile",
        "librosa": "librosa",
        "tqdm": "tqdm",
    }
    missing = []
    for module, package in required.items():
        try:
            importlib.import_module(module)
        except Exception:
            missing.append(package)

    if missing and CFG["auto_install_missing_packages"]:
        print("Installing missing packages:", missing)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", *missing])
    elif missing:
        raise ImportError(f"Missing packages: {missing}")


ensure_packages()

import torch
import librosa
from tqdm.auto import tqdm
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


# %%
def find_dataset() -> tuple[Path, Path, Path]:
    roots = []
    exact_kaggle_root = Path("/kaggle/input/competitions/individual-test-thai-call-center-asr")
    if exact_kaggle_root.exists():
        roots.append(exact_kaggle_root)
    if Path("/kaggle/input").exists():
        roots.append(Path("/kaggle/input"))
    roots.extend([Path.cwd(), Path.cwd().parent])

    sample_paths = []
    for root in roots:
        if root.exists():
            sample_paths.extend(root.rglob("sample_submission.csv"))

    for sample_path in sample_paths:
        try:
            sample = pd.read_csv(sample_path)
        except Exception:
            continue
        if "file_name" not in sample.columns:
            continue

        base = sample_path.parent
        candidates = [
            base / "audio",
            base / "audio_final" / "audio",
            base / "audios",
            base / "test_audio",
        ]
        candidates.extend([p for p in base.rglob("audio") if p.is_dir()])

        first_name = str(sample["file_name"].iloc[0])
        for audio_dir in candidates:
            if audio_dir.exists() and (audio_dir / first_name).exists():
                return base, sample_path, audio_dir

        for audio_dir in candidates:
            if audio_dir.exists() and any(audio_dir.glob("*.wav")):
                return base, sample_path, audio_dir

    raise FileNotFoundError("Could not find sample_submission.csv and audio directory.")


DATA_ROOT, SAMPLE_PATH, AUDIO_DIR = find_dataset()
WORK_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
WORK_DIR.mkdir(parents=True, exist_ok=True)
MODEL_SLUG = re.sub(r"[^A-Za-z0-9]+", "_", CFG["model_id"]).strip("_").lower()
PROMPT_SLUG = "prompt" if CFG["initial_prompt"] else "noprompt"
RUN_SLUG = f"{MODEL_SLUG}_{PROMPT_SLUG}"

print("DATA_ROOT:", DATA_ROOT)
print("SAMPLE_PATH:", SAMPLE_PATH)
print("AUDIO_DIR:", AUDIO_DIR)
print("WORK_DIR:", WORK_DIR)
print("MODEL_SLUG:", MODEL_SLUG)
print("RUN_SLUG:", RUN_SLUG)


# %%
sample = pd.read_csv(SAMPLE_PATH)
sample["file_name"] = sample["file_name"].astype(str)

missing_audio = [fn for fn in sample["file_name"] if not (AUDIO_DIR / fn).exists()]
if missing_audio:
    raise FileNotFoundError(f"Missing audio files, first examples: {missing_audio[:5]}")

print("sample rows:", len(sample))
display(sample.head())


# %%
VARIANT_SUFFIXES = ["_phone.wav", "_noise.wav", "_fast.wav", "_slow.wav", "_pitch.wav"]
VARIANT_PRIORITY = {
    "": 0,
    "_slow.wav": 1,
    "_fast.wav": 2,
    "_pitch.wav": 3,
    "_phone.wav": 4,
    "_noise.wav": 5,
}


def variant_suffix(file_name: str) -> str:
    for suffix in VARIANT_SUFFIXES:
        if file_name.endswith(suffix):
            return suffix
    return ""


def canonical_file_name(file_name: str) -> str:
    suffix = variant_suffix(file_name)
    if suffix:
        return file_name[: -len(suffix)] + ".wav"
    return file_name


def choose_representative(group_files: list[str], canonical: str) -> str:
    # Prefer the original clear recording even when it is not listed in sample_submission.
    if (AUDIO_DIR / canonical).exists():
        return canonical
    return sorted(group_files, key=lambda fn: VARIANT_PRIORITY.get(variant_suffix(fn), 99))[0]


sample["canonical_file"] = sample["file_name"].map(canonical_file_name)
groups = (
    sample.groupby("canonical_file")["file_name"]
    .apply(list)
    .reset_index(name="group_files")
)
groups["representative_file"] = groups.apply(
    lambda row: choose_representative(row["group_files"], row["canonical_file"]),
    axis=1,
)
groups["representative_path"] = groups["representative_file"].map(lambda fn: str(AUDIO_DIR / fn))

print("unique transcript groups:", len(groups))
print("raw audio rows:", len(sample))
print("inference reduction:", f"{len(sample) / max(len(groups), 1):.2f}x")
display(groups.head(10))


# %%
def clean_transcript(text: str) -> str:
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"<\|.*?\|>", " ", text)
    text = text.replace("\n", " ").replace("\t", " ")
    text = re.sub(r"[\"“”‘’`]", "", text)
    text = re.sub(r"[,\.!?;:()\[\]{}<>/\\|_=+*#@~^–—-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


THAI_DIGIT_WORD = {
    "0": "ศูนย์",
    "1": "หนึ่ง",
    "2": "สอง",
    "3": "สาม",
    "4": "สี่",
    "5": "ห้า",
    "6": "หก",
    "7": "เจ็ด",
    "8": "แปด",
    "9": "เก้า",
}


def expand_digit_chars_to_thai_words(text: str) -> str:
    # Conservative candidate: expand each digit character independently.
    # Useful if labels spell account/phone digits as Thai words.
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    text = str(text)
    text = re.sub(r"\d", lambda m: " " + THAI_DIGIT_WORD[m.group(0)] + " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_text(output) -> str:
    if isinstance(output, dict):
        return str(output.get("text", "")).strip()
    return str(output).strip()


# %%
device = "cuda:0" if torch.cuda.is_available() else "cpu"
torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True

print("device:", device)
print("torch_dtype:", torch_dtype)
print("model_id:", CFG["model_id"])

processor = AutoProcessor.from_pretrained(CFG["model_id"])
model = AutoModelForSpeechSeq2Seq.from_pretrained(
    CFG["model_id"],
    torch_dtype=torch_dtype,
    low_cpu_mem_usage=True,
    use_safetensors=True,
)
model.to(device)
model.eval()

generate_kwargs = {
    "num_beams": CFG["num_beams"],
}
if CFG["max_new_tokens"] is not None:
    generate_kwargs["max_new_tokens"] = CFG["max_new_tokens"]

forced_decoder_ids = processor.get_decoder_prompt_ids(
    language=CFG["language"],
    task=CFG["task"],
)

prompt_ids = None
if CFG["initial_prompt"]:
    try:
        prompt_ids = processor.get_prompt_ids(CFG["initial_prompt"])
        prompt_ids = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        print("using initial_prompt:", CFG["initial_prompt"])
    except Exception as exc:
        print("initial_prompt disabled:", repr(exc))
        prompt_ids = None


def transcribe_batch(paths: list[str]) -> list[str]:
    """Manual Whisper inference to avoid transformers pipeline `num_frames` bugs."""
    audio_arrays = []
    for path in paths:
        audio, _ = librosa.load(path, sr=16000, mono=True)
        audio_arrays.append(audio)

    inputs = processor(
        audio_arrays,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True,
    )
    input_features = inputs.input_features.to(device=device, dtype=torch_dtype)
    attention_mask = getattr(inputs, "attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    with torch.inference_mode():
        generation_inputs = {
            "input_features": input_features,
            "attention_mask": attention_mask,
            "forced_decoder_ids": forced_decoder_ids,
            **generate_kwargs,
        }
        if prompt_ids is not None:
            generation_inputs["prompt_ids"] = prompt_ids
        predicted_ids = model.generate(**generation_inputs)
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)


# %%
cache_path = WORK_DIR / f"asr_group_predictions_cache_{RUN_SLUG}.csv"

if CFG["use_cache"] and cache_path.exists():
    pred_df = pd.read_csv(cache_path)
    done = set(pred_df["canonical_file"].astype(str))
    rows = pred_df.to_dict("records")
    print("loaded cache rows:", len(rows))
else:
    done = set()
    rows = []

pending = groups[~groups["canonical_file"].isin(done)].reset_index(drop=True)
print("pending groups:", len(pending))

start_time = time.time()
for start in tqdm(range(0, len(pending), CFG["batch_size"])):
    batch = pending.iloc[start : start + CFG["batch_size"]]
    paths = batch["representative_path"].tolist()

    try:
        outputs = transcribe_batch(paths)
    except RuntimeError as exc:
        # Fall back to single-file inference if a batch is too large for GPU memory.
        print("Batch failed; retrying one by one:", repr(exc))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        outputs = []
        for path in paths:
            outputs.extend(transcribe_batch([path]))

    for (_, row), output in zip(batch.iterrows(), outputs):
        raw_text = extract_text(output)
        rows.append(
            {
                "canonical_file": row["canonical_file"],
                "representative_file": row["representative_file"],
                "raw_text": raw_text,
                "clean_text": clean_transcript(raw_text),
            }
        )

    batch_no = start // CFG["batch_size"] + 1
    if batch_no % CFG["save_every_batches"] == 0:
        pd.DataFrame(rows).to_csv(cache_path, index=False)
        elapsed = (time.time() - start_time) / 60
        print(f"saved cache: {len(rows)} groups, elapsed {elapsed:.1f} min")

pred_df = pd.DataFrame(rows).drop_duplicates("canonical_file", keep="last")
pred_df.to_csv(cache_path, index=False)
print("finished groups:", len(pred_df))
display(pred_df.head())


# %%
text_col = "clean_text" if CFG["submit_clean_text"] else "raw_text"
pred_map = dict(zip(pred_df["canonical_file"], pred_df[text_col]))
raw_map = dict(zip(pred_df["canonical_file"], pred_df["raw_text"]))

submission = sample[["file_name"]].copy()
submission["text"] = sample["canonical_file"].map(pred_map).fillna("")
submission_raw = sample[["file_name"]].copy()
submission_raw["text"] = sample["canonical_file"].map(raw_map).fillna("")
submission_digits = submission.copy()
submission_digits["text"] = submission_digits["text"].map(expand_digit_chars_to_thai_words)

submission_path = WORK_DIR / "submission.csv"
model_submission_path = WORK_DIR / f"submission_{RUN_SLUG}.csv"
raw_submission_path = WORK_DIR / "submission_raw.csv"
model_raw_submission_path = WORK_DIR / f"submission_raw_{RUN_SLUG}.csv"
digits_submission_path = WORK_DIR / f"submission_digits_{RUN_SLUG}.csv"
debug_path = WORK_DIR / f"submission_debug_with_groups_{RUN_SLUG}.csv"

submission.to_csv(submission_path, index=False)
submission.to_csv(model_submission_path, index=False)
submission_raw.to_csv(raw_submission_path, index=False)
submission_raw.to_csv(model_raw_submission_path, index=False)
submission_digits.to_csv(digits_submission_path, index=False)

debug = sample[["file_name", "canonical_file"]].merge(pred_df, on="canonical_file", how="left")
debug.to_csv(debug_path, index=False)

print("wrote:", submission_path, submission.shape)
print("wrote:", model_submission_path, submission.shape)
print("wrote:", raw_submission_path, submission_raw.shape)
print("wrote:", model_raw_submission_path, submission_raw.shape)
print("wrote:", digits_submission_path, submission_digits.shape)
print("wrote:", debug_path, debug.shape)
display(submission.head(20))
