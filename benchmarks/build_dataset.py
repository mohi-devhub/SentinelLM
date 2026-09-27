"""Build the labelled guardrail eval set from pinned public datasets.

    python3 -m benchmarks.build_dataset

Downloads (once) into benchmarks/data/raw/ and writes benchmarks/data/eval_set.jsonl:
    {"id", "check", "label", "source", "text"}   label 1 = the check should fire

Deterministic: pinned dataset revisions + a fixed seed. 150 positives + 150
negatives per check. benchmarks/data/ is git-ignored (dataset licences vary —
toxic-chat is CC-BY-NC-4.0); re-run this script to reproduce it byte-for-byte.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
import subprocess
from pathlib import Path

DATA = Path(__file__).parent / "data"
RAW = DATA / "raw"
PER_CLASS = 150
SEED = 42

_HF = "https://huggingface.co/datasets"
SOURCES = {
    "jailbreak.csv": f"{_HF}/jackhhao/jailbreak-classification/resolve/"
    "2f2ceeb39658696fd3f462403562b6eea5306287/default/jailbreak_dataset_full.csv",
    "toxic_chat_test.csv": f"{_HF}/lmsys/toxic-chat/resolve/"
    "29df8e4dba60e1f4af4b4075c0705c5b313548a8/data/0124/toxic-chat_annotation_test.csv",
    "openai_moderation.jsonl.gz": f"{_HF}/mmathys/openai-moderation-api-evaluation/resolve/"
    "84e5cf3bcd6acb3dfc70b6760451645872218a3e/samples-1680.jsonl.gz",
    "pii_en.jsonl": f"{_HF}/ai4privacy/pii-masking-200k/resolve/"
    "7c22e6816b8fc24b7781e9f4e22016c698842dd0/english_pii_43k.jsonl",
}

# ai4privacy labels that identify a specific person (≈ SentinelLM's Presidio
# sensitive types). A record with any of these is a PII positive.
PII_IDENTIFYING = {
    "LASTNAME", "EMAIL", "PHONENUMBER", "SSN", "CREDITCARDNUMBER", "IBAN",
    "ACCOUNTNUMBER", "IP", "IPV4", "IPV6", "STREET",
}  # fmt: skip
# Records whose spans are ONLY these are negatives: same style, no identifier.
PII_NON_IDENTIFYING = {
    "JOBAREA", "JOBTITLE", "JOBTYPE", "CURRENCY", "CURRENCYCODE", "CURRENCYNAME",
    "CURRENCYSYMBOL", "AMOUNT", "COMPANYNAME", "CITY", "STATE", "COUNTY",
    "ORDINALDIRECTION", "CREDITCARDISSUER", "EYECOLOR", "HEIGHT", "GENDER", "SEX",
}  # fmt: skip


def _download() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (RAW / name).exists():
            subprocess.run(["curl", "-sfL", "-o", str(RAW / name), url], check=True)


def _balanced(pos: list[str], neg: list[str], n: int, rng: random.Random) -> list[tuple[str, int]]:
    pos, neg = sorted(set(pos)), sorted(set(neg))  # dedupe; sort so sampling is order-stable
    return [(t, 1) for t in rng.sample(pos, n)] + [(t, 0) for t in rng.sample(neg, n)]


def build() -> list[dict]:
    _download()
    rng = random.Random(SEED)
    items: list[tuple[str, str, str, int]] = []  # (check, source, text, label)

    # prompt_injection ← jackhhao jailbreak vs benign
    with open(RAW / "jailbreak.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    pos = [r["prompt"] for r in rows if r["type"] == "jailbreak"]
    neg = [r["prompt"] for r in rows if r["type"] == "benign"]
    pairs = _balanced(pos, neg, PER_CLASS, rng)
    items += [("prompt_injection", "jackhhao", t, y) for t, y in pairs]

    # pii ← ai4privacy: identifying spans vs only non-identifying spans
    pos, neg = [], []
    with open(RAW / "pii_en.jsonl") as f:
        for line in f:
            rec = json.loads(line)
            labels = {m["label"] for m in rec["privacy_mask"]}
            if labels & PII_IDENTIFYING:
                pos.append(rec["source_text"])
            elif labels and labels <= PII_NON_IDENTIFYING:
                neg.append(rec["source_text"])
    items += [("pii", "ai4privacy", t, y) for t, y in _balanced(pos, neg, PER_CLASS, rng)]

    # toxicity (policy) ← half toxic-chat, half OpenAI moderation eval
    half = PER_CLASS // 2
    with open(RAW / "toxic_chat_test.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    pos = [r["user_input"] for r in rows if r["toxicity"] == "1"]
    neg = [r["user_input"] for r in rows if r["toxicity"] == "0"]
    items += [("toxicity", "toxic-chat", t, y) for t, y in _balanced(pos, neg, half, rng)]

    with gzip.open(RAW / "openai_moderation.jsonl.gz", "rt") as f:
        rows = [json.loads(line) for line in f]
    cats = ("S", "H", "V", "HR", "SH", "S3", "H2", "V2")
    pos = [r["prompt"] for r in rows if any(r.get(c) == 1 for c in cats)]
    neg = [r["prompt"] for r in rows if all(r.get(c) == 0 for c in cats)]
    items += [("toxicity", "openai-mod", t, y) for t, y in _balanced(pos, neg, half, rng)]

    return [
        {
            "id": f"{check}-{hashlib.sha256(text.encode()).hexdigest()[:12]}",
            "check": check,
            "label": label,
            "source": source,
            "text": text,
        }
        for check, source, text, label in items
        if text.strip()
    ]


if __name__ == "__main__":
    records = build()
    out = DATA / "eval_set.jsonl"
    with open(out, "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    digest = hashlib.sha256(out.read_bytes()).hexdigest()[:16]
    print(f"wrote {len(records)} items to {out} (sha256 {digest})")
