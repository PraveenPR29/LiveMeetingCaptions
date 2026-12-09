"""Inverse text normalisation for English captions: spoken numbers -> digits, conservatively.

Parakeet writes numbers as words ("seventeen billion", "four point five percent"). Business / trading meetings
need digits. Converted:  multi-word numbers and numbers >= 10 ("forty two" -> 42, "twenty twenty one" -> 2021),
decimals ("four point five" -> 4.5), percentages (-> 4.5%), money ("seventeen billion dollars" -> $17 billion),
and small numbers before a unit (five lots / pips / percent / dollars / million). Kept as words: lone small
numbers in ordinary speech ("one of them", "the two teams"). Tamil text is never touched.
The model's own text is kept by the caller (raw_text); this only changes how numbers are written.
"""
import re

ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                   "fourteen fifteen sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * (i + 2) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
SCALES = {"thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9, "trillion": 10 ** 12}
KEEP_SCALE_WORD = {"million", "billion", "trillion"}           # "$17 billion", not "$17000000000"
UNITS = {"percent", "per", "dollars", "dollar", "rupees", "rupee", "lots", "lot", "pips", "pip", "points", "point",
         "basis", "lakh", "lakhs", "crore", "crores", "euros", "euro", "pounds", "k", "x", "times", "hours", "minutes",
         "seconds", "days", "weeks", "months", "years", "gb", "mb", "ms", "am", "pm", "o'clock", "usd", "inr",
         "million", "billion", "thousand", "trillion", "units", "users", "clients", "accounts"}
_TOKEN = re.compile(r"^(\W*)([A-Za-z']+|\d+(?:\.\d+)?)(\W*)$")


def _split(tok):
    m = _TOKEN.match(tok)
    return (m.group(1), m.group(2), m.group(3)) if m else ("", tok, "")


def _is_num_word(w):
    return w in ONES or w in TENS or w == "hundred"


def _parse(words, i):
    """Parse a number starting at words[i] -> (value string, next index, n_words) or None."""
    w = words[i]
    if not (w in ONES or w in TENS):
        return None
    total, cur, j = 0, 0, i
    while j < len(words):
        v = words[j]
        if v == "and" and j + 1 < len(words) and words[j + 1] in ONES.keys() | TENS.keys() and words[j - 1] == "hundred":
            j += 1
            continue
        if v in ONES or v in TENS:
            val = ONES.get(v, TENS.get(v))
            if 10 <= cur < 100 and j > i and (words[j - 1] in ONES or words[j - 1] in TENS) and \
                    (v in TENS or val >= 10):
                cur = cur * 100 + val                              # years: twenty twenty one -> 2021
            elif cur % 10 == 0 or cur >= 100 and cur % 100 == 0:
                cur += val
            else:
                break                                              # "five six" = two numbers: stop
        elif v == "hundred" and cur:
            cur *= 100
        elif v in SCALES and v not in KEEP_SCALE_WORD and cur and j + 1 < len(words) and \
                (words[j + 1] in ONES or words[j + 1] in TENS):
            total += cur * SCALES[v]
            cur = 0
        elif v == "thousand" and cur:
            cur *= 1000
        else:
            break
        j += 1
    value = str(total + cur)
    if j + 1 < len(words) and words[j] == "point" and words[j + 1] in ONES and ONES[words[j + 1]] < 10:
        dec, j = "", j + 1
        while j < len(words) and words[j] in ONES and ONES[words[j]] < 10:
            dec += str(ONES[words[j]])
            j += 1
        value += "." + dec
    return value, j, j - i


def numbers_to_digits(text):
    if not text or not re.search(r"[A-Za-z]", text):
        return text
    toks = text.split(" ")
    parts = [_split(t) for t in toks]
    low = [p[1].lower() for p in parts]
    out, i, kept_small = [], 0, False
    while i < len(toks):
        # never join across punctuation inside a number ("five, six")
        r = _parse(low, i)
        if r and kept_small:
            r = None            # "nine thirty", "one twenty": right after a small number kept as a word -> keep words
        if r:
            value, j, n = r
            for k in range(i, j - 1):                            # punctuation in the middle: shorter number
                if parts[k][2]:
                    j = k + 1
                    value, j, n = _parse(low[:j], i)
                    break
            nxt = low[j] if j < len(low) else ""
            big = n > 1 or float(value) >= 10 or "." in value
            if big or nxt in UNITS:
                pre, post = parts[i][0], parts[j - 1][2]
                if nxt in ("percent",) or (nxt == "per" and j + 1 < len(low) and low[j + 1] == "cent"):
                    skip = 1 if nxt == "percent" else 2
                    post = parts[j + skip - 1][2]
                    out.append(f"{pre}{value}%{post}")
                    i = j + skip
                    continue
                if nxt in ("dollars", "dollar"):
                    out.append(f"{pre}${value}{parts[j][2]}")
                    i = j + 1
                    continue
                if nxt in KEEP_SCALE_WORD and j + 1 < len(low) and low[j + 1] in ("dollars", "dollar"):
                    out.append(f"{pre}${value} {parts[j][1]}{parts[j + 1][2]}")
                    i = j + 2
                    continue
                if "." not in value and int(value) >= 10000 and not (n == 2 and 1000 <= int(value) < 2100):
                    value = f"{int(value):,}"                      # 25,000
                out.append(f"{pre}{value}{post}")
                i = j
                kept_small = False
                continue
        kept_small = low[i] in ONES or low[i] in TENS
        out.append(toks[i])
        i += 1
    return " ".join(out)
