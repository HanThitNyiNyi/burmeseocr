"""
appen_templates.py

Mine real receipt-line patterns from APPEN_TRAIN_SET labels and produce:
    - Token pools (vendors, labels, phones, cities, footers, codes)
    - Template strings with {placeholder} slots mirroring real formatting

Used by synthetic_receipts.py to produce lines that match Appen's actual
formatting (colons with variable spacing, dash-prefix totals, comma-separated
phone lists, bilingual voucher rows, etc.) instead of generic made-up pools.

SAFETY: only reads APPEN_TRAIN_SET. APPEN_TEST_SET is never touched.
"""

import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List

from config import APPEN_LABELS_DIR, APPEN_TRAIN_SET


# Burmese digit range
BURMESE_DIGITS = "၀၁၂၃၄၅၆၇၈၉"
# Price-like patterns: digits with optional commas
PRICE_RE = re.compile(r"[0-9]{1,3}(?:,[0-9]{3})+|[0-9]{3,}")
PHONE_RE = re.compile(r"(?:[0-9]{2,3}[-\s]?)?[0-9]{6,11}")
DATE_RE = re.compile(r"\d{1,2}[./-]\d{1,2}[./-]\d{2,4}")
VOUCHER_RE = re.compile(r"[A-Z]{1,5}\d{4,}[A-Z0-9]*")
TIME_RE = re.compile(r"\d{1,2}:\d{2}:\d{2}\s*(?:AM|PM|am|pm)?")


def _load_appen_train_labels() -> List[str]:
    labels = []
    for name in sorted(APPEN_TRAIN_SET):
        path = Path(APPEN_LABELS_DIR) / f"{name}.json"
        with path.open(encoding="utf-8") as f:
            d = json.load(f)
        for shape in d["shapes"]:
            text = shape.get("label", "").strip()
            if text:
                labels.append(unicodedata.normalize("NFC", text))
    return labels


def _categorize(line: str) -> str:
    """Return a coarse category tag for a label line."""
    if PHONE_RE.search(line) and "," in line and ":" not in line:
        return "phone_list"
    if re.match(r"^[က-႟\s]+\s*:\s*$", line):
        return "label_only"
    if re.match(r"^[က-႟]+\s*:\s*\S", line):
        return "label_value"
    if "Vou No" in line or "Date:" in line or "Payment" in line:
        return "voucher_line"
    if re.match(r"^Customer", line):
        return "customer_line"
    if re.match(r"^[က-႟]+\s+[0-9,]+$", line):
        return "label_price_space"
    if re.match(r"^[က-႟]+\s+-\s+[0-9,]+$", line):
        return "label_price_dash"
    if re.match(r"^[က-႟]+\s+\d+[က-႟]*\s+[\d,]+\s+[\d,]+$", line):
        return "item_line"
    if re.match(r"^[က-႟]{3,}$", line):
        return "burmese_header_or_vendor"
    if "။" in line:
        return "footer_sentence"
    if re.match(r"^[0-9]+$", line):
        return "number_only"
    if PHONE_RE.search(line) and " " in line:
        return "phone_single"
    return "other"


# Known cities seen in Appen (hardcoded — too few examples to auto-mine reliably)
KNOWN_CITIES = {"မန္တလေး", "ရန်ကုန်", "လားရှိုး", "ပုသိမ်", "မော်လမြိုင်",
                "Yangon", "Mandalay", "Mingaladon"}

# Known vendor-like tokens (uppercase English acronyms + identified Burmese shop names)
KNOWN_VENDORS_ENGLISH = {"KSK"}
KNOWN_VENDORS_BURMESE = {"ရွှေကြက်ဥ", "ကုန်မျိုးစုံရောင်းဝယ်ရေး"}

# Table header rows (multi-word Burmese tokens that function as column headers)
KNOWN_HEADER_ROWS = {"အမျိုးအမည် ဦးရေ", "ခု နှုန်း သင့်ငွေ", "အမျိုးအမည်"}


def mine_pools() -> Dict[str, List[str]]:
    """Extract token pools from Appen training labels.

    Returns a dict with keys:
        labels_colon   — ["ဖုန်း", "ပို့သူ", ...] (used before `:`)
        labels_space   — ["ကျသင့်ငွေ", "စုစုပေါင်း", ...] (used with space before price)
        vendors        — Burmese + English business names
        cities         — ["ရန်ကုန်", "မန္တလေး", "Yangon", ...]
        footers        — full sentence legal/thank-you phrases
        header_rows    — ["အမျိုးအမည် ဦးရေ", "ခု နှုန်း သင့်ငွေ"]
        voucher_tmpls  — literal template strings like "Vou No : {CODE} Date:{DATE}"
        payment_tmpls  — ["Payment : Cash Down Time:{TIME}"]
        unit_words     — ["ကီလို", "ပိဿာ", ...]
        sep_variants   — [" : ", ": ", " - ", "  ", " "]
    """
    lines = _load_appen_train_labels()
    pools: Dict[str, List[str]] = {
        "labels_colon": [],
        "labels_space": [],
        "vendors": sorted(KNOWN_VENDORS_ENGLISH | KNOWN_VENDORS_BURMESE),
        "cities": sorted(KNOWN_CITIES),
        "footers": [],
        "header_rows": sorted(KNOWN_HEADER_ROWS),
        "voucher_tmpls": [],
        "payment_tmpls": [],
        "unit_words": [],
        "sep_variants": [" : ", ": ", " - ", "  ", " ", " :"],
    }

    for line in lines:
        cat = _categorize(line)

        if cat in ("label_only", "label_value"):
            label = line.split(":")[0].strip()
            # Filter: must be Burmese-only, 1-10 chars, not a known city
            if (label and len(label) <= 10
                    and re.match(r"^[က-႟]+$", label)
                    and label not in KNOWN_CITIES
                    and label not in pools["labels_colon"]):
                pools["labels_colon"].append(label)

        elif cat == "label_price_space":
            label = line.rsplit(None, 1)[0].strip()
            if (label and re.match(r"^[က-႟]+$", label)
                    and label not in pools["labels_space"]):
                pools["labels_space"].append(label)

        elif cat == "label_price_dash":
            label = line.split("-")[0].strip()
            if (label and re.match(r"^[က-႟]+$", label)
                    and label not in pools["labels_space"]):
                pools["labels_space"].append(label)

        elif cat == "item_line":
            parts = line.split()
            qty_unit = parts[-3]
            m = re.match(r"^([0-9]+)([က-႟]+)$", qty_unit)
            if m and m.group(2) not in pools["unit_words"]:
                pools["unit_words"].append(m.group(2))

        elif cat == "footer_sentence":
            # Only accept if it's clearly a sentence (contains ။ at end)
            if line.endswith("။") and line not in pools["footers"]:
                pools["footers"].append(line)

        elif cat == "voucher_line":
            tmpl = line
            tmpl = VOUCHER_RE.sub("{CODE}", tmpl)
            tmpl = DATE_RE.sub("{DATE}", tmpl)
            tmpl = TIME_RE.sub("{TIME}", tmpl)
            if "{" in tmpl and tmpl not in pools["voucher_tmpls"] + pools["payment_tmpls"]:
                if "Payment" in tmpl:
                    pools["payment_tmpls"].append(tmpl)
                else:
                    pools["voucher_tmpls"].append(tmpl)

    return pools


def summary() -> str:
    """Print a short summary of mined pools (useful for debugging)."""
    pools = mine_pools()
    lines = [f"Mined {sum(len(v) for v in pools.values())} tokens from APPEN_TRAIN_SET:"]
    for k, v in pools.items():
        preview = ", ".join(repr(x) for x in v[:4])
        more = f" ... ({len(v)} total)" if len(v) > 4 else ""
        lines.append(f"  {k:15s} [{len(v):2d}]  {preview}{more}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys, io
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
    print(summary())
