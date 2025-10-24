import re
import numpy as np
import pandas as pd

URL_RE = re.compile(r"https?://\S+")
MENTION_RE = re.compile(r"@\w+")
MULTISPACE_RE = re.compile(r"\s+")

def normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = s.strip()
    s = URL_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = MULTISPACE_RE.sub(" ", s)
    return s

def winsorize(series: pd.Series, lower=0.01, upper=0.99):
    if len(series) == 0:
        return series
    lo = series.quantile(lower)
    hi = series.quantile(upper)
    return series.clip(lower=lo, upper=hi)

def contains_any(text: str, keywords):
    if not isinstance(text, str) or not keywords:
        return False
    t = text.lower()
    return any(k.lower() in t for k in keywords)
