"""
Leibniz Symbolic Engine (Secondary Development on top of VLM-Math + Leibniz-HME)

Translates 17th-century Leibniz / Akademie-Ausgabe historical LaTeX tokens
(e.g. \\gleich, \\gleichnum, \\overline grouping, :: proportions, \\wurzelb,
presubscripts _1 X _2 Y, planetary/alchemical symbols, differential pairs dx,
dot multiplication 1.2) into clean algebraic SymPy trees for:
  1. Syntax normalization without altering historical mathematical errors
  2. SymPy parsing & differential/algebraic step verification
  3. Top-K CoMER/VLM beam-search candidate reranking
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import leibniz_fast_core as lfc
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

TRANSFORMATIONS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)

# Special historical placeholder symbols in Leibniz manuscripts (Leibniz-HME vocab)
HISTORICAL_SYMBOLS = {
    r"\astrosun": "symSun",
    r"\mercury": "symMercury",
    r"\venus": "symVenus",
    r"\jupiter": "symJupiter",
    r"\mars": "symMars",
    r"\rightmoon": "symMoon",
    r"\totenkopf": "symSkull",
    r"\aleph": "symAleph",
    r"\salpetera": "symNiter",
    r"\Delta": "symDelta",
    r"\Omega": "symOmega",
    r"\Pi": "symPiCap",
    r"\Theta": "symThetaCap",
    r"\alpha": "symAlpha",
    r"\beta": "symBeta",
    r"\gamma": "symGamma",
    r"\delta": "symDeltaSmall",
    r"\varepsilon": "symEps",
    r"\theta": "symTheta",
    r"\lambda": "symLam",
    r"\mu": "symMu",
    r"\nu": "symNu",
    r"\xi": "symXi",
    r"\pi": "pi",
    r"\varrho": "symRho",
    r"\varphi": "symPhi",
    r"\phi": "symPhi",
    r"\psi": "symPsi",
    r"\omega": "symOmegaSmall",
    r"\sigma": "symSigma",
    r"\upsilon": "symUpsilon",
    r"\infty": "oo",
}

DIFF_VARS = set("xyztwuvrspefghklmnpq")


@dataclass
class NormalizedLeibnizLatex:
    raw: str
    standard_latex: str
    sympy_text: str
    eq_labels: List[str] = field(default_factory=list)
    boxed_fragments: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def _find_matching_delim(s: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(s)):
        if s[i] == open_ch:
            depth += 1
        elif s[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return -1


def _extract_brace_arg(s: str, pos: int, allow_parens: bool = False) -> Tuple[Optional[str], int]:
    """Read optional whitespace + '{...}' (or '(...)') starting at pos."""
    n = len(s)
    i = pos
    while i < n and s[i].isspace():
        i += 1
    if i < n and s[i] == "{":
        end = _find_matching_delim(s, i, "{", "}")
        if end != -1:
            return s[i + 1 : end], end + 1
    if allow_parens and i < n and s[i] == "(":
        end = _find_matching_delim(s, i, "(", ")")
        if end != -1:
            return s[i + 1 : end], end + 1
    if i < n:
        return s[i], i + 1
    return None, i


def _replace_macro_1arg(
    s: str, macro: str, fmt_fn, allow_parens: bool = False
) -> Tuple[str, List[str]]:
    extracted: List[str] = []
    out: List[str] = []
    i = 0
    mlen = len(macro)
    while i < len(s):
        if s.startswith(macro, i) and (
            i + mlen == len(s) or not s[i + mlen].isalpha()
        ):
            arg, nxt = _extract_brace_arg(s, i + mlen, allow_parens=allow_parens)
            if arg is not None:
                extracted.append(arg.strip())
                out.append(fmt_fn(arg.strip()))
                i = nxt
                continue
        out.append(s[i])
        i += 1
    return "".join(out), extracted


def _replace_macro_2arg(s: str, macro: str, fmt_fn) -> str:
    out: List[str] = []
    i = 0
    mlen = len(macro)
    while i < len(s):
        if s.startswith(macro, i) and (
            i + mlen == len(s) or not s[i + mlen].isalpha()
        ):
            a1, nxt1 = _extract_brace_arg(s, i + mlen)
            a2, nxt2 = _extract_brace_arg(s, nxt1) if a1 is not None else (None, nxt1)
            if a1 is not None and a2 is not None:
                out.append(fmt_fn(a1.strip(), a2.strip()))
                i = nxt2
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _expand_powers_roots_fracs(s: str) -> str:
    cur = s
    for _ in range(12):
        prev = cur
        cur = _replace_macro_2arg(cur, r"\frac", lambda a, b: f"(({a})/({b}))")
        cur = _replace_macro_2arg(cur, r"\wurzelb", lambda n, x: f"root(({x}), ({n}))")
        cur, _ = _replace_macro_1arg(cur, r"\sqrt", lambda a: f"sqrt({a})", allow_parens=True)
        cur, _ = _replace_macro_1arg(cur, r"\wurzela", lambda a: f"sqrt({a})", allow_parens=True)
        cur, _ = _replace_macro_1arg(cur, r"\surd", lambda a: f"sqrt({a})", allow_parens=True)
        cur = _replace_macro_2arg(cur, r"\root", lambda r, x: f"root(({x}), ({r}))")
        if cur == prev:
            break
    return cur


def _collapse_spaced_digits(s: str) -> str:
    """Collapse spaced digits inside numbers like '1 0' -> '10', preserving '0 ~ 1' spacing."""
    # Replace '~' first with distinct separator ';' token temporarily so '0 ~ 1 ~ 3' does NOT fuse into '013'
    prev = None
    while prev != s:
        prev = s
        s = re.sub(r"(\d) (\d)", r"\1\2", s)
    return s


def normalize_leibniz_latex(raw_tex: str) -> NormalizedLeibnizLatex:
    """
    Convert Academy-Edition / Leibniz-HME token string to clean SymPy-parseable form.
    Preserves historical errors (no auto-fixing math content).
    """
    warnings: List[str] = []
    eq_labels: List[str] = []
    boxed: List[str] = []

    s = raw_tex.replace("$", "").strip()
    s = lfc.resolve_leibniz_ambiguity_fast(s)
    # Collapse multi-digit space tokens BEFORE turning '~' into space, avoiding octal '0123'!
    s = _collapse_spaced_digits(s)
    s = re.sub(r"\b0(\d+)\b", lambda m: " , ".join(["0"] + list(m.group(1))), s) if False else s
    # Keep '~'-separated number sequences distinct
    s = s.replace("~", " , ")

    # Leibniz special Academy macro: `{ exp \over ^ { . } }` or `{ { exp } \over { ^ { . } } }` means superscript `^{exp}`!
    s = re.sub(r"\{\s*([^{}]+?)\s*\\over\s*\{\s*\^\s*\{\s*\.\s*\}\s*\}\s*\}", r" ^ { \1 } ", s)
    s = re.sub(r"\{\s*([^{}]+?)\s*\\over\s*\^\s*\{\s*\.\s*\}\s*\}", r" ^ { \1 } ", s)

    # Remove trailing '+ \etc', '- \etc', or standalone '\etc' cleanly without leaving dangling operators
    s = re.sub(r"[+\-*/]\s*\\(etc|ldots|cdots)\b", " ", s)
    s = re.sub(r"\\(etc|ldots|cdots)\b", " ", s)

    # \gleichnum{tag}, \glnum{tag} -> '=' + preserve tag
    s, lbls1 = _replace_macro_1arg(s, r"\gleichnum", lambda a: " = ")
    s, lbls2 = _replace_macro_1arg(s, r"\glnum", lambda a: " = ")
    eq_labels.extend(lbls1 + lbls2)

    s = re.sub(r"\\(gleicht|gleich|simeq)\b", " = ", s)
    s = re.sub(r"\\(leq|geq|neq|rightarrow)\b", " = ", s)

    # Framed/boxed/bracketed forms
    s, b1 = _replace_macro_1arg(s, r"\Umrahm", lambda a: f" ({a}) ")
    s, b2 = _replace_macro_1arg(s, r"\umrahm", lambda a: f" ({a}) ")
    boxed.extend(b1 + b2)
    s = _replace_macro_2arg(s, r"\zaehlstu", lambda a, tag: f" ({a}) ")
    s, _ = _replace_macro_1arg(s, r"\str", lambda a: f" {a} ")
    s, _ = _replace_macro_1arg(s, r"\overbrace", lambda a: f" ({a}) ")
    s, _ = _replace_macro_1arg(s, r"\underbrace", lambda a: f" ({a}) ")
    s, _ = _replace_macro_1arg(s, r"\underline", lambda a: f" ({a}) ")
    s, _ = _replace_macro_1arg(s, r"\frown", lambda a: f" arc_{a.replace(' ','')} ")
    s, _ = _replace_macro_1arg(s, r"\hyp", lambda a: f" ({a}) ")
    s, _ = _replace_macro_1arg(s, r"\hebr", lambda a: f" hebr_{a.replace(' ','')} ")
    s, _ = _replace_macro_1arg(s, r"\hbox", lambda a: " ")
    s = re.sub(r"\\hebrew\s+([a-zA-Z])", r" hebr_\1 ", s)

    # Grouping overline (vinculum -> parentheses)
    for _ in range(8):
        if r"\overline" not in s:
            break
        s, _ = _replace_macro_1arg(s, r"\overline", lambda a: f" ({a}) ")

    # Leibniz operators & signs
    s = re.sub(r"\\mal\b", " * ", s)
    s = re.sub(r"\\cdot\b", " * ", s)
    s = re.sub(r"\\times\b", " * ", s)
    s = re.sub(r"\\durch\b", " / ", s)
    s = re.sub(r"\\div\b", " / ", s)
    s = re.sub(r"\\groesser\b", " > ", s)
    s = re.sub(r"\\(Pm|pm|pmp)\b", " + ", s)
    s = re.sub(r"\\(mmpp|mpp|mp)\b", " - ", s)
    s = re.sub(r"\\(of|limits|left|right)\b", " ", s)
    s = re.sub(r"\\(forall|exists|in|propa|oplus)\b", " , ", s)
    s = re.sub(r"\\prime\b", "_prime ", s)
    s = re.sub(r"\\pkt\b", " unk_pkt ", s)
    s = re.sub(r"\\(rect|rechteck)\b", " = ", s)
    s = re.sub(r"\\(Log|log)\b", " log ", s)
    s = re.sub(r"\\sin\b", " sin ", s)
    s = re.sub(r"\\cos\b", " cos ", s)
    s = re.sub(r"\\tan\b", " tan ", s)
    s = re.sub(r"\\int\b", " Int ", s)

    # Double colon proportion '::' -> '=', single ':' -> '/'
    s = re.sub(r":\s*:", " = ", s)
    s = s.replace(":", " / ")

    # Leibniz comma grouping next to operators (e.g. ': ,' or ', : ,') -> space around operator
    s = re.sub(r",\s*([/=+\-*])", r" \1", s)
    s = re.sub(r"([/=+\-*])\s*,", r"\1 ", s)

    # Historical fractional/dotted exponent macro: `{ e - 1 \over ^ { . } }` or `{ { e - 1 } \over { ^ { . } } }`
    s = re.sub(r"\{\s*((?:[^{}]|\{[^{}]*\})+?)\s*\\over\s*\{\s*\^\s*\{\s*\.\s*\}\s*\}\s*\}", r" ^ { \1 } ", s)
    s = re.sub(r"\{\s*((?:[^{}]|\{[^{}]*\})+?)\s*\\over\s*\^\s*\{\s*\.\s*\}\s*\}", r" ^ { \1 } ", s)

    # Leibniz dot '.' used as multiplication between digits or variables (e.g. `1 . 2`, `3 X . R`)
    s = s.replace(".", " * ")

    # Auto-close trailing unclosed '{' (e.g. truncated crop ground-truth) before parsing
    ob = s.count("{")
    cb = s.count("}")
    if ob > cb:
        s = s + (" }" * (ob - cb))

    std_latex = re.sub(r"\s+", " ", s).strip()
    sym = std_latex

    for k, v in HISTORICAL_SYMBOLS.items():
        sym = re.sub(re.escape(k) + r"\b", f" {v} ", sym)

    # Leading-zero digit sequences like '014916' -> comma-separated integers '0, 1, 4, ...'
    sym = re.sub(r"\b0(\d+)\b", lambda m: "0, " + ", ".join(m.group(1)), sym)

    # \expo { 2 } expr -> (expr)**2
    sym = re.sub(r"\\expo\s*\{\s*(\d+)\s*\}\s*(\([^)]+\)|[a-zA-Z0-9_]+)", r"(\2)**\1", sym)

    sym = _expand_powers_roots_fracs(sym)

    # `{ A \over B }` infix fractions
    sym = re.sub(r"\{\s*([^{}]+?)\s*\\over\s*([^{}]+?)\s*\}", r"((\1)/(\2))", sym)
    sym = sym.replace(r"\over", " / ")

    # Presubscripts `_ { 1 } X` -> `C1_X`
    sym = re.sub(r"(?:(?<=^)|(?<=[\s+\-*/=(,]))_\s*\{\s*(\d+)\s*\}\s*([a-zA-Z])", r"C\1_\2", sym)
    sym = re.sub(r"([a-zA-Z0-9)])\s*_\s*\{\s*([a-zA-Z0-9]+)\s*\}", r"\1_\2", sym)
    sym = re.sub(r"([a-zA-Z0-9)])\s*_\s*([a-zA-Z0-9])", r"\1_\2", sym)

    # Exponents `^ { expr }` -> `**(expr)` and `^ x` -> `**x`
    for _ in range(8):
        m = re.search(r"\^\s*\{", sym)
        if not m:
            break
        open_idx = sym.find("{", m.start())
        close_idx = _find_matching_delim(sym, open_idx, "{", "}")
        if close_idx == -1:
            break
        inner = sym[open_idx + 1 : close_idx].strip()
        sym = sym[: m.start()] + f"**({inner})" + sym[close_idx + 1 :]
    sym = re.sub(r"\^\s*([a-zA-Z0-9])", r"**\1", sym)

    # Clean dangling binary operators inside parens e.g. `( D + ) _ ( P )` -> mark/unwrap gracefully
    sym = re.sub(r"\+\s*\)", ")", sym)
    sym = re.sub(r"\)\s*_\s*\(([^)]+)\)", r"_lbl_\1", sym)

    # Differential pairs: `d ( x )` -> `dx`, `d x` -> `dx`
    sym = re.sub(r"\bd\s*\(\s*([a-zA-Z])\s*\)", r" d\1 ", sym)
    sym = re.sub(
        r"\bd\s+([a-zA-Z])\b",
        lambda m: f" d{m.group(1)} " if m.group(1) in DIFF_VARS else m.group(0),
        sym,
    )

    # Clean remaining braces and escaped delimiters
    sym = sym.replace(r"\{", "(").replace(r"\}", ")")
    sym = sym.replace("{", "(").replace("}", ")")
    sym = re.sub(r"[+\-*/]\s*$", "", sym.strip())
    sym = re.sub(r",\s*,", ",", sym)
    sym = re.sub(r"^[,*/\s]+|[,*/\s]+$", "", sym)
    # Strip trailing comma just inside closing paren or before operator
    sym = re.sub(r",\s*([+\-*/)=])", r" \1", sym)
    sym = re.sub(r"\s+", " ", sym).strip()

    if "\\" in sym:
        warnings.append(f"Unresolved macro: {re.findall(r'\\[a-zA-Z]+', sym)}")

    return NormalizedLeibnizLatex(
        raw=raw_tex,
        standard_latex=std_latex,
        sympy_text=sym,
        eq_labels=eq_labels,
        boxed_fragments=boxed,
        warnings=warnings,
    )


def _build_safe_locals() -> Dict[str, Any]:
    safe_locals: Dict[str, Any] = {
        "sqrt": sp.sqrt,
        "root": sp.root,
        "log": sp.log,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "oo": sp.oo,
        "Int": sp.Symbol("Int"),
    }
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz":
        safe_locals[ch] = sp.Symbol(ch)
        safe_locals[f"d{ch}"] = sp.Symbol(f"d{ch}")
    for name in set(HISTORICAL_SYMBOLS.values()):
        if name != "oo":
            safe_locals[name] = sp.Symbol(name)
    return safe_locals


SAFE_LOCALS = _build_safe_locals()


def _split_top_level(s: str, sep: str) -> List[str]:
    """Split string on sep ONLY at parentheses depth 0 so inner '\\gleich' doesn't break grouping."""
    parts = []
    depth = 0
    last = 0
    for i, ch in enumerate(s):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            parts.append(s[last:i].strip())
            last = i + 1
    parts.append(s[last:].strip())
    return parts


def parse_leibniz_to_sympy(raw_or_norm: str) -> Tuple[Optional[Any], NormalizedLeibnizLatex, Optional[str]]:
    """Parse Leibniz LaTeX to a SymPy Expr, Eq, or list of chained Eqs."""
    norm = normalize_leibniz_latex(raw_or_norm)
    s = norm.sympy_text
    if not s:
        return None, norm, "empty"

    # Replace nested '=' inside parentheses with '-' so expressions like 1/(t=c) remain valid
    def _clean_nested_eq(txt: str) -> str:
        out = []
        depth = 0
        for ch in txt:
            if ch in "([{":
                depth += 1
                out.append(ch)
            elif ch in ")]}":
                depth = max(0, depth - 1)
                out.append(ch)
            elif ch == "=" and depth > 0:
                out.append("-")
            else:
                out.append(ch)
        return "".join(out)

    try:
        top_eq = [p for p in _split_top_level(s, "=") if p]
        if len(top_eq) >= 2:
            parsed_parts = []
            for p in top_eq:
                expr = parse_expr(_clean_nested_eq(p), local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
                if not isinstance(expr, sp.Basic):
                    return None, norm, "non_expr_callable"
                parsed_parts.append(expr)
            if len(parsed_parts) == 2:
                return sp.Eq(parsed_parts[0], parsed_parts[1]), norm, None
            return [
                sp.Eq(parsed_parts[i], parsed_parts[i + 1])
                for i in range(len(parsed_parts) - 1)
            ], norm, None

        s_clean = _clean_nested_eq(s)
        top_gt = [p for p in _split_top_level(s_clean, ">") if p]
        if len(top_gt) == 2:
            p0 = parse_expr(top_gt[0], local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
            p1 = parse_expr(top_gt[1], local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
            if isinstance(p0, sp.Basic) and isinstance(p1, sp.Basic):
                return sp.Gt(p0, p1), norm, None
        expr = parse_expr(s_clean, local_dict=SAFE_LOCALS, transformations=TRANSFORMATIONS)
        if not isinstance(expr, sp.Basic):
            return None, norm, "non_expr_callable"
        return expr, norm, None
    except Exception as e:
        return None, norm, f"{type(e).__name__}: {str(e)[:120]}"


def verify_differential_or_algebraic_pair(step1_tex: str, step2_tex: str) -> Dict[str, Any]:
    """
    Verify two consecutive historical steps:
      Case A: Algebraic equivalence (lhs1 - rhs1 == lhs2 - rhs2 up to constant scalar)
      Case B: Total differential transition (F(vars)=0 -> dF(vars, dvars)=0)
    """
    obj1, n1, err1 = parse_leibniz_to_sympy(step1_tex)
    obj2, n2, err2 = parse_leibniz_to_sympy(step2_tex)
    if obj1 is None or obj2 is None:
        return {
            "status": "UNPARSEABLE",
            "err1": err1,
            "err2": err2,
            "sym1": n1.sympy_text,
            "sym2": n2.sympy_text,
        }

    if isinstance(obj1, list):
        obj1 = obj1[0]
    if isinstance(obj2, list):
        obj2 = obj2[0]
    if isinstance(obj1, tuple) or isinstance(obj2, tuple):
        return {"status": "SEQUENCE_UNCHECKED"}
    if not isinstance(obj1, sp.Basic) or not isinstance(obj2, sp.Basic):
        return {"status": "NOT_EXPR"}

    try:
        e1 = sp.expand(obj1.lhs - obj1.rhs) if isinstance(obj1, sp.Eq) else sp.expand(obj1)
        e2 = sp.expand(obj2.lhs - obj2.rhs) if isinstance(obj2, sp.Eq) else sp.expand(obj2)
        if not isinstance(e1, sp.Basic) or not isinstance(e2, sp.Basic):
            return {"status": "NOT_EXPR"}
        if sp.simplify(e1 - e2) == 0:
            return {"status": "ALGEBRAIC_EQUIVALENT", "residual": "0"}
        if sp.simplify(e1 + e2) == 0:
            return {"status": "ALGEBRAIC_EQUIVALENT_SIGN_FLIP", "residual": "0"}

        # Check total differential FIRST if step2 contains differential symbols
        d_syms = [
            s for s in e2.free_symbols if len(s.name) == 2 and s.name.startswith("d")
        ]
        if d_syms:
            total_diff = sp.Integer(0)
            for ds in d_syms:
                base_sym = sp.Symbol(ds.name[1:])
                if base_sym in e1.free_symbols:
                    total_diff += sp.diff(e1, base_sym) * ds
            total_diff = sp.expand(total_diff)
            if sp.simplify(total_diff - e2) == 0 or sp.simplify(total_diff + e2) == 0:
                return {
                    "status": "DIFFERENTIAL_VERIFIED",
                    "total_diff": str(total_diff),
                    "residual": "0",
                }
            return {
                "status": "MISMATCH",
                "expected_diff": str(total_diff),
                "observed_step2": str(e2),
                "residual": str(sp.simplify(total_diff - e2)),
            }

        # Check purely constant ratio e1 / e2 (no free symbols!)
        if e2 != 0:
            ratio = sp.simplify(e1 / e2)
            if not ratio.free_symbols and ratio != 0:
                return {"status": "SCALED_EQUIVALENT", "factor": str(ratio)}

        return {
            "status": "NOT_IDENTICAL",
            "expr1": str(e1),
            "expr2": str(e2),
            "diff": str(sp.simplify(e1 - e2)),
        }
    except Exception as e:
        return {"status": "VERIFY_ERROR", "error": str(e)[:120]}


def _has_uniform_case_sequence(tex: str) -> bool:
    """True when comma-separated single letters (like a, b, c, d, e) share consistent casing."""
    if "," not in tex:
        return False
    parts = [p.strip() for p in tex.replace(r"\etc", "").split(",") if p.strip()]
    single_alpha = [p for p in parts if len(p) == 1 and p.isalpha()]
    if len(single_alpha) < 3:
        return False
    return all(c.islower() for c in single_alpha) or all(c.isupper() for c in single_alpha)


def self_cancellation_detected(obj: Any, tex: str) -> bool:
    """Detect trivial self-cancellation hallucinations such as d\\bar{z} - d\\bar{z} = 0 or 1/z^2 - 1/z^2 = 0."""
    if "=" in tex or r"\gleich" in tex:
        parts = re.split(r"=|\\gleich", tex)
        if len(parts) >= 2:
            eq = obj[0] if (isinstance(obj, list) and obj and isinstance(obj[0], sp.Equality)) else (obj if isinstance(obj, sp.Equality) else None)
            if eq is not None:
                lhs_raw, rhs_raw = parts[0].strip(), parts[1].strip()
                if eq.lhs == 0 and len(lhs_raw) > 2 and "-" in lhs_raw and not lhs_raw.startswith("0"):
                    return True
                if eq.rhs == 0 and len(rhs_raw) > 2 and "-" in rhs_raw and not rhs_raw.startswith("0"):
                    return True
    return False


def is_identity_ratio_or_tautology(tex: str, obj: Any = None) -> bool:
    """
    Detect trivial self-ratio tautologies such as d\\bar{z} : d\\bar{z}, x / x, or d\\omega : d\\omega
    which arise from zero-signal noise hallucinations at image margins.
    """
    clean_tex = tex.strip()
    # 1. Colon ratio: 'A : A'
    if ":" in clean_tex:
        parts = [p.strip() for p in clean_tex.split(":") if p.strip()]
        if len(parts) == 2:
            t1 = re.sub(r"\s+", "", parts[0])
            t2 = re.sub(r"\s+", "", parts[1])
            if t1 == t2 and len(t1) > 0:
                return True

    # 2. Fraction ratio: \frac{A}{A}
    m = re.match(r"^\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}$", clean_tex)
    if m:
        n1 = re.sub(r"\s+", "", m.group(1))
        n2 = re.sub(r"\s+", "", m.group(2))
        if n1 == n2 and len(n1) > 0:
            return True

    # 3. SymPy evaluation to constant 1 from ratio of identical terms
    if obj is not None and str(obj) in ("1", "1.0"):
        if ":" in clean_tex or "/" in clean_tex or r"\frac" in clean_tex:
            if any(c.isalpha() for c in clean_tex):
                terms = [t for t in re.split(r"[=+\-]", clean_tex) if t.strip()]
                if len(terms) == 1 and (":" in terms[0] or "/" in terms[0]):
                    return True

    # 4. Identity equation: A = A or A \gleich A
    if "=" in clean_tex or r"\gleich" in clean_tex:
        parts = [p.strip() for p in re.split(r"=|\\gleich", clean_tex) if p.strip()]
        if len(parts) == 2:
            p1 = re.sub(r"\s+", "", parts[0])
            p2 = re.sub(r"\s+", "", parts[1])
            if p1 == p2 and len(p1) > 0 and any(c.isalpha() for c in p1):
                return True

    return False


def rerank_beam_candidates(
    candidates: List[Tuple[str, float]],
    context_tex_list: Optional[List[str]] = None,
) -> Tuple[str, float, List[Dict[str, Any]]]:
    """
    Rerank N-best CoMER/VLM hypotheses using neural log-score + strict syntax validity
    + neighboring variable / sequence consistency + verified algebraic/differential steps.
    """
    ctx_syms = set()
    if context_tex_list:
        for ctex in context_tex_list:
            obj, _, _ = parse_leibniz_to_sympy(ctex)
            if obj is not None:
                o = obj[0] if isinstance(obj, list) else obj
                if isinstance(o, sp.Basic) and hasattr(o, "free_symbols"):
                    ctx_syms.update(s.name for s in o.free_symbols)

    scored = []
    for tex, raw_score in candidates:
        obj, norm, perr = parse_leibniz_to_sympy(tex)
        bonus = 0.0
        notes = []

        # Fast Rust structural evaluation (brackets, differentials, math relations)
        rust_pre = lfc.score_beam_candidate_fast(tex, raw_score)
        diff_rust = (rust_pre - raw_score) * 0.20
        bonus += diff_rust
        if diff_rust != 0.0:
            notes.append(f"rust_eval={diff_rust:+.2f}")

        bal_ok = tex.count("{") == tex.count("}") and tex.count("(") == tex.count(")")
        if not bal_ok or norm.warnings:
            bonus -= 0.65
            notes.append("syntax_or_brace_issue")

        if obj is not None:
            obj_str = str(obj)
            # 1. Division by Zero Guard: division by numeric 0 (yielding SymPy zoo) is strictly forbidden in Leibniz math
            if "zoo" in obj_str or "/0" in obj_str or "/ 0" in obj_str or re.search(r"\\frac\s*\{[^}]*\}\s*\{\s*0\s*\}", tex):
                bonus -= 5.0
                notes.append("division_by_zero_forbidden")
            # 2. Trivial Self-Cancellation Guard: reject hallucinated A - A = 0 or 1/z^2 - 1/z^2 = 0
            elif obj_str in ("Eq(0, 0)", "0", "True") or self_cancellation_detected(obj, tex):
                bonus -= 4.0
                notes.append("trivial_cancellation_hallucination")
            # 3. Identity Ratio / Tautology Guard: reject hallucinated A : A or A / A = 1
            elif is_identity_ratio_or_tautology(tex, obj):
                bonus -= 5.0
                notes.append("identity_ratio_tautology_hallucination")
            else:
                bonus += 0.12
                notes.append("sympy_ok")

            if _has_uniform_case_sequence(tex):
                bonus += 0.10
                notes.append("seq_case_uniform")
            o = obj[0] if isinstance(obj, list) else obj
            cand_syms = {s.name for s in o.free_symbols} if (isinstance(o, sp.Basic) and hasattr(o, "free_symbols")) else set()
            if ctx_syms and cand_syms:
                jacc = len(cand_syms & ctx_syms) / max(len(cand_syms | ctx_syms), 1)
                bonus += 0.05 * jacc
                notes.append(f"ctx_var_jacc={jacc:.2f}")
            for ctex in (context_tex_list or [])[-2:]:
                v = verify_differential_or_algebraic_pair(ctex, tex)
                if v["status"] in (
                    "ALGEBRAIC_EQUIVALENT",
                    "DIFFERENTIAL_VERIFIED",
                    "SCALED_EQUIVALENT",
                ):
                    bonus += 1.2
                    notes.append(f"math_match:{v['status']}")
                    break
        else:
            bonus -= 0.15
            notes.append(f"sympy_fail:{perr}")

        total_score = float(raw_score) + bonus
        scored.append({
            "latex": tex,
            "neural_score": float(raw_score),
            "rerank_score": round(total_score, 4),
            "sympy_ok": obj is not None,
            "notes": notes,
        })

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    best = scored[0]
    return best["latex"], best["rerank_score"], scored


if __name__ == "__main__":
    s1 = r"z x \gleichnum { ( 1 ) } y"
    s2 = r"z d x + x d z \gleichnum { ( 2 ) } d y"
    res = verify_differential_or_algebraic_pair(s1, s2)
    print("Product-rule differential verification:", res)
    assert res["status"] == "DIFFERENTIAL_VERIFIED", res

    arc = r"d t : \overline { d \overline { x } : 2 \wurzelb { 2 } { x } } : : \sqrt { d \overline { x } ^ { 2 } + d \overline { y } ^ { 2 } } : d x"
    obj, norm, err = parse_leibniz_to_sympy(arc)
    print("Arc-length parse:", obj, "| err:", err)
    assert obj is not None, err
