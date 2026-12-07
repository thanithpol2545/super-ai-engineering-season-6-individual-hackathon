# -*- coding: utf-8 -*-
"""
Answer normalization for Thai Math VQA.

This mimics the (described) grader normalization so we can do *self-evaluation*
on train.csv and estimate accuracy. The real grader is hidden, so treat the
self-eval score as an estimate, not ground truth.

Grader spec (from the hackathon brief):
  lowercase, strip whitespace, Thai digits -> Arabic, remove $/{}/units,
  expand LaTeX, canonical integer.
"""
import re
import unicodedata

# Thai digits -> Arabic
_THAI_DIGITS = {ord(t): str(i) for i, t in enumerate("๐๑๒๓๔๕๖๗๘๙")}

# Thai (and a few English) measurement units that the grader strips.
# Longest first so multi-word units are removed before their parts.
_UNITS = [
    "ตารางเซนติเมตร", "ลูกบาศก์เซนติเมตร", "ลูกบาศก์หน่วย", "ตารางหน่วย",
    "เซนติเมตร", "ตารางเมตร", "ตารางนิ้ว", "ตารางฟุต", "คู่อันดับ",
    "ลูกบาศก์", "องศา", "หน่วย", "เมตร", "นิ้ว", "ฟุต", "นาที", "ชั่วโมง",
    "วินาที", "วิธี", "จำนวน", "รูป", "ปี", "บาท", "กล่อง", "ก้อน", "ตู้",
    "เท่า", "ตัว", "พจน์", "ค่า", "ลูก", "คน", "อัน", "ข้อ", "ครั้ง",
    "เซนติเมตร²", "degrees", "degree", "ways", "way", "units", "unit",
]
# NOTE: do NOT add short English tokens like "sq"/"square"/"cm" here — they
# collide with "sqrt" and corrupt LaTeX surds after expansion.

# LaTeX command -> plain text mappings (applied before brace stripping)
def _expand_latex(s: str) -> str:
    s = s.replace(r"\left", "").replace(r"\right", "")
    s = s.replace(r"\,", "").replace(r"\ ", "").replace(r"\!", "")
    s = s.replace(r"\cdot", "*").replace(r"\times", "*").replace(r"\div", "/")
    s = s.replace(r"\pm", "+-").replace(r"\mp", "-+")
    s = s.replace(r"\pi", "pi")
    s = s.replace(r"\circ", "").replace("^\\circ", "")
    s = s.replace(r"\degree", "")
    # \frac{a}{b} -> (a)/(b)  (run a few times for nested)
    frac = re.compile(r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}")
    for _ in range(5):
        new = frac.sub(r"(\1)/(\2)", s)
        if new == s:
            break
        s = new
    # \sqrt{x} -> sqrt(x) ; \sqrt[n]{x} -> root(n,x)
    s = re.sub(r"\\sqrt\s*\[([^\]]*)\]\s*\{([^{}]*)\}", r"root(\1,\2)", s)
    for _ in range(5):
        new = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
        if new == s:
            break
        s = new
    # mixed number  a\frac{b}{c} already handled; leftover backslash commands -> drop name
    s = re.sub(r"\\[a-zA-Z]+", "", s)
    return s


def normalize(ans) -> str:
    """Return canonical normalized string for exact-match comparison."""
    if ans is None:
        return ""
    s = str(ans)
    s = unicodedata.normalize("NFKC", s)
    s = s.strip()
    if s in ("<n/a>", "n/a", "na", "nan", ""):
        return "<n/a>"
    # Thai digits -> Arabic
    s = s.translate(_THAI_DIGITS)
    # expand LaTeX while braces/backslashes still present
    s = _expand_latex(s)
    # drop $ and braces
    s = s.replace("$", "").replace("{", "").replace("}", "")
    s = s.replace("\\", "")
    s = s.lower()
    # remove units
    for u in _UNITS:
        s = s.replace(u.lower(), "")
    # remove commas used as thousands sep between digits: 1,234 -> 1234
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    # collapse whitespace
    s = re.sub(r"\s+", "", s)
    # strip a trailing degree/percent leftover symbols
    s = s.replace("°", "").replace("๐", "0")
    # canonical integer / decimal:  36.0 -> 36 ; 2.50 -> 2.5
    if re.fullmatch(r"[+-]?\d+\.\d+", s):
        s = s.rstrip("0").rstrip(".")
    if re.fullmatch(r"[+-]?\d+", s):
        s = str(int(s))  # drop leading zeros / +
    return s


def is_match(pred, gold) -> bool:
    return normalize(pred) == normalize(gold)


if __name__ == "__main__":
    tests = [
        ("20 ตารางเซนติเมตร", "20"),
        ("๓๖", "36"),
        ("36.0", "36"),
        (r"$\frac{17}{36}$", "(17)/(36)"),
        (r"$6\sqrt{3}$", "6sqrt(3)"),
        ("140 องศา", "140"),
        ("ข้อ (จ)", "(จ)"),
        ("2.8125 ตารางหน่วย", "2.8125"),
        (r"$\pm\sqrt{3}$", "+-sqrt(3)"),
    ]
    for raw, _ in tests:
        print(f"{raw!r:40} -> {normalize(raw)!r}")
