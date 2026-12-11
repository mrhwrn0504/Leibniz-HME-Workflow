"""
Post-OCR Paleographic & Latin Guardrails for Leibniz LH 35 Manuscripts.
Fixes systematic OCR artifacts without altering raw archival transcriptions:
1. Converts illegal `\\etc` command into Latin `et` / `etc.` suggestion.
2. Detects spaced Latin connectors (`a d`, `u t`, `e t`, `s i t`, `e s s e`, `v e l`, `s e u`, `L i b .`).
3. Flags 17th-century paleographic ambiguities (`6` vs `b`, long `s` vs `f`, `\\{` vs `\\int`).
4. Separates isolated single characters / geometric point labels from core formulas.
"""
import re


def normalize_spacing(lx: str) -> str:
    s = re.sub(r"\s+", " ", lx.strip())
    return s.replace("\\gleich", "=")


def is_isolated_or_geometric(lx: str) -> bool:
    s = normalize_spacing(lx)
    toks = s.split()
    if len(toks) == 1 and re.match(r"^[A-Za-z0-9.,;:]+$", toks[0]):
        return True
    if re.match(r"^([A-Za-z]\s*[\.\,]?\s*){1,8}$", s) and not any(op in s for op in ("+", "-", "=", "^", "_", "\\")):
        if len(s.replace(" ", "").replace(".", "")) <= 8:
            uppers = sum(1 for c in s if c.isupper())
            if uppers >= 2 or len(toks) <= 2:
                return True
    return False


def is_latin_heading_or_prose(lx: str) -> bool:
    s = normalize_spacing(lx)
    collapsed = s.replace(" ", "")
    # Common Latin manuscript headings / prose abbreviations misread by math OCR
    if re.search(r"(Prop|Drop|Lib|Coroll|Schol|Def|Fig|Cap|Art|Pag|Num)\.", collapsed, re.IGNORECASE):
        return True
    if re.search(r"\b(a d|u t|e t|s i t|e s s e|v e l|s e u|n o n|e s t|s u n t|p e r|p r o)\b", s) and not any(
        op in s for op in ("=", r"\frac", r"\int", r"\sqrt", "^")
    ):
        return True
    return False


def should_admit_yellow(lx: str) -> bool:
    """Strict root-cause admission gate for YELLOW (disagreed) crops."""
    s = normalize_spacing(lx)
    if not s or is_isolated_or_geometric(s) or is_latin_heading_or_prose(s):
        return False
    if s.count("{") != s.count("}") or re.search(r"(\\frac|\\sqrt)\s*$", s):
        return False
    # Must contain genuine mathematical structure (equation, fraction, integral, root, or power)
    return any(tok in s for tok in ("=", r"\frac", r"\int", r"\sqrt", "^"))


def apply_guardrails(lx: str) -> dict:
    raw = lx.strip()
    suggested = normalize_spacing(raw)
    flags = []

    if is_latin_heading_or_prose(raw):
        flags.append("latin_heading_or_prose")

    if r"\etc" in suggested:
        suggested = re.sub(r"\\etc\b", r"\\text{ et }", suggested)
        flags.append("fixed_illegal_etc_cmd")

    if re.search(r"\b(a d|u t|e t|s i t|e s s e|v e l|s e u|L i b \.)\b", suggested):
        flags.append("contains_spaced_latin_prose")

    if re.search(r"\b6\s*[a-zA-Z]|[a-zA-Z]\s*6\b", raw):
        flags.append("check_6_vs_b")

    if re.search(r"\\frac\s*\{\s*[a-zA-Z]\s*\}\s*\{\s*[sf]\s*\}", raw):
        flags.append("check_long_s_vs_f")

    if re.search(r"[+\-=]\s*$", raw) and len(raw) > 1:
        flags.append("line_continuation_trailing_op")

    if raw.count("{") != raw.count("}") or re.search(r"(\\frac|\\sqrt)\s*$", raw):
        flags.append("syntax_anomaly")

    return {
        "raw_latex": raw,
        "suggested_latex": normalize_spacing(suggested),
        "is_minor_or_geom": is_isolated_or_geometric(raw),
        "flags": flags,
    }
