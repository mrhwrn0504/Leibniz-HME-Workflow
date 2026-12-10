"""
Zero-Leakage Same-Page Context Memory, Symbolic Derivation Step Verifier,
and 4-Gate Zero-Tolerance Admission Controller ("同页上下行联动 + 数学推导自动验算 + 四重零容忍绿灯门禁").

100% Zero-Leakage Design:
  - Groups crops by manuscript page prefix (works on both official LH 35 scans and Leibniz-HME pages).
  - Builds page vocabulary & active equation list STRICTLY from our own engine's high-confidence predictions
    on that page (NEVER touches any ground-truth label!).
  - Uses SymPy symbolic algebra (with differentials dx, dy, dz as independent symbols) to test whether
    a candidate equation is an exact algebraic scaling, rearrangement, or division step of a neighboring
    high-confidence equation on the same page.
"""
import os
import re
from collections import Counter
import sympy as sp

MATH_OPS = {
    "=", "+", "-", ":", "^", "_", r"\gleich", r"\frac", r"\sqrt", r"\surd",
    r"\int", r"\overline", r"\mal", r"\Pm", r"\pmp", r"\mmpp", r"\umrahm",
    r"\zaehlstu", r"\gleichnum", r"\glnum", r"\root", r"\of",
}
DANGLING_END = {"=", "+", "-", ":", ",", r"\gleich", r"\mal", r"\Pm", r"\pmp", r"\mmpp"}
CONFUSABLE_LETTER_TWINS = {
    "G": ["C"], "C": ["G"],
    "X": ["R"], "R": ["X", "A"], "A": ["R"],
    "x": ["y", "X"], "y": ["x", "z"], "z": ["y", "x"],
    "+": ["-"], "-": ["+"],
}


def extract_page_group_key(filepath: str) -> str:
    """
    Extracts deterministic page key from manuscript crop path:
      - Leibniz-HME: img_LH_35_5_10_3v_1238_163_1.png -> img_LH_35_5_10_3v
      - Official LH35 Crops: 00068047_0015_p03.jpg -> 00068047_0015
    """
    bn = os.path.basename(filepath)
    stem = os.path.splitext(bn)[0]
    m_lh = re.match(r"^(\d{6,10}_\d{3,5})_[pr]\d+", stem)
    if m_lh:
        return m_lh.group(1)
    parts = stem.rsplit("_", 3)
    if len(parts) == 4 and all(p.isdigit() for p in parts[1:]):
        return parts[0]
    return stem


def is_geometry_label(pred: str) -> bool:
    toks = pred.strip().split()
    if not (2 <= len(toks) <= 5):
        return False
    if any(t in MATH_OPS or t == "d" for t in toks):
        return False
    upper_n = sum(1 for t in toks if len(t) == 1 and t.isupper())
    return upper_n >= 1 and all(len(t) == 1 and (t.isalpha() or t.isdigit()) for t in toks)


def _leibniz_to_sympy_expr(expr_str: str):
    """
    Converts a normalized Leibniz calculus expression string into a SymPy expression,
    representing differentials d\\overline{x} / d x as atomic symbols __dx, __dy, __dz, etc.
    Returns None if unparseable or unsupported.
    """
    if not expr_str or any(bad in expr_str for bad in (r"\int", r"\etc", r"\Pm", r"\pmp", r"\mmpp", r"\zaehlstu", r"\glnum", r"\gleichnum", ":")):
        return None
    s = expr_str.strip()
    s = re.sub(r"\.\s*$", "", s).strip()
    s = re.sub(r"\\umrahm\s*\{([^{}]+)\}", r"( \1 )", s)
    s = re.sub(r"\\Umrahm\s*\{([^{}]+)\}", r"( \1 )", s)
    s = re.sub(r"\\mal\b", "*", s)
    # Replace differentials d \overline { x } or d x with atomic tokens D_x
    s = re.sub(r"\bd\s+\\overline\s*\{\s*([a-zA-Z])\s*\}", r" D_\1 ", s)
    s = re.sub(r"\bd\s+([a-zA-Z])\b", r" D_\1 ", s)
    # Unwrap simple \overline { ... }
    for _ in range(3):
        s = re.sub(r"\\overline\s*\{([^{}]+)\}", r"( \1 )", s)
    # Convert \frac { A } { B } -> ((A)/(B))
    for _ in range(4):
        new_s = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"( ( \1 ) / ( \2 ) )", s)
        if new_s == s:
            break
        s = new_s
    # Convert \sqrt { A } or \surd x -> sqrt(A)
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r" sqrt( \1 ) ", s)
    s = re.sub(r"\\surd\s*\{([^{}]+)\}", r" sqrt( \1 ) ", s)
    s = re.sub(r"\\surd\s+([a-zA-Z0-9])", r" sqrt( \1 ) ", s)
    if "\\" in s:
        return None
    # Powers: ^ { n } -> ** ( n ), ^ n -> ** n
    s = re.sub(r"\^\s*\{([^{}]+)\}", r" ** ( \1 ) ", s)
    s = re.sub(r"\^\s*([a-zA-Z0-9])", r" ** \1 ", s)
    s = s.replace("{", "(").replace("}", ")")
    # Tokenize & insert implicit multiplication between adjacent atoms/parens
    toks = re.findall(r"D_[a-zA-Z]|sqrt|\*\*|[0-9]+|[a-zA-Z]|[+\-*/()]", s)
    if not toks:
        return None
    out = []
    for i, tk in enumerate(toks):
        if i > 0:
            prev = toks[i - 1]
            prev_is_val = (prev.startswith("D_") or prev.isdigit() or (len(prev) == 1 and prev.isalpha()) or prev == ")")
            curr_is_val = (tk.startswith("D_") or tk == "sqrt" or tk.isdigit() or (len(tk) == 1 and tk.isalpha()) or tk == "(")
            if prev_is_val and curr_is_val:
                out.append("*")
        out.append(tk)
    expr_code = " ".join(out)
    try:
        local_syms = {c: sp.Symbol(c) for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"}
        for c in "abcdefghijklmnopqrstuvwxyz":
            local_syms[f"D_{c}"] = sp.Symbol(f"D_{c}")
        local_syms["sqrt"] = sp.sqrt
        return sp.sympify(expr_code, locals=local_syms)
    except Exception:
        return None


def parse_equation_residual(eq_str: str):
    """Splits an equation on '=' or '\\gleich' and returns SymPy expression (LHS - RHS), or None."""
    parts = re.split(r"\\gleich|=", eq_str)
    if len(parts) != 2:
        return None
    lhs = _leibniz_to_sympy_expr(parts[0])
    rhs = _leibniz_to_sympy_expr(parts[1])
    if lhs is None or rhs is None:
        return None
    try:
        return sp.together(lhs - rhs)
    except Exception:
        return None


def is_exact_algebraic_step(res_neighbor, res_cand) -> bool:
    """
    Returns True iff res_cand == 0 is an exact algebraic scaling/rearrangement of res_neighbor == 0
    (i.e. res_neighbor / res_cand simplifies to a pure nonzero monomial/constant like y, -y, x, 2, 1/x).
    """
    if res_neighbor is None or res_cand is None:
        return False
    try:
        if sp.simplify(res_cand) == 0 or sp.simplify(res_neighbor) == 0:
            return False
        ratio = sp.cancel(res_neighbor / res_cand)
        if ratio == 0:
            return False
        # Must not contain sums/differences (+ or -) — only simple monomial/constant scaling!
        if isinstance(ratio, sp.Add):
            return False
        num, den = sp.fraction(ratio)
        if isinstance(num, sp.Add) or isinstance(den, sp.Add):
            return False
        # And must have at most 2 free symbols in the scaling factor (e.g. y, x, a, 2*y)
        if len(ratio.free_symbols) <= 2:
            return True
    except Exception:
        return False
    return False


class PageContextMemory:
    """Zero-leakage same-page vocabulary & equation memory built ONLY from high-confidence model predictions."""
    def __init__(self):
        self.upper_seqs = Counter()
        self.upper_letters = Counter()
        self.lower_vars = Counter()
        self.diff_vars = Counter()
        self.equations = []          # list of (idx, raw_str, sympy_residual)
        self.n_confident = 0

    def add_confident_prediction(self, idx: int, pred: str):
        if not pred:
            return
        self.n_confident += 1
        toks = pred.strip().split()
        if is_geometry_label(pred):
            self.upper_seqs[pred.strip()] += 1
        for i, t in enumerate(toks):
            if len(t) == 1 and t.isupper():
                self.upper_letters[t] += 1
            elif len(t) == 1 and t.islower() and t != "d":
                self.lower_vars[t] += 1
            if t == "d" and i + 1 < len(toks):
                nxt = toks[i + 1]
                if len(nxt) == 1 and nxt.islower():
                    self.diff_vars[nxt] += 1
                elif nxt == r"\overline" and i + 3 < len(toks) and toks[i + 2] == "{" and len(toks[i + 3]) == 1:
                    self.diff_vars[toks[i + 3]] += 1
        if (r"\gleich" in pred or "=" in pred) and len(toks) >= 4:
            res = parse_equation_residual(pred)
            if res is not None:
                self.equations.append((idx, pred, res))

    def score_candidate(self, idx: int, cand: str) -> float:
        """
        Computes a principled, bounded page-context + symbolic-math verification score for `cand`.
        Returns 0.0 when no strong evidence applies (never breaks clean formulas!).
        """
        if not cand or self.n_confident < 2:
            return 0.0
        bonus = 0.0
        toks = cand.strip().split()

        # 1. Geometry Point Sequence Consistency (e.g. B A C vs B A G, R X vs X X, X S vs x S)
        if is_geometry_label(cand):
            if self.upper_seqs[cand.strip()] >= 1:
                bonus += 0.14 if self.upper_seqs[cand.strip()] >= 2 else 0.09
            if sum(self.upper_letters.values()) >= 4:
                for t in toks:
                    if len(t) == 1 and t.isupper() and self.upper_letters[t] == 0:
                        bonus -= 0.07
                    if len(t) == 1 and t.islower() and t.upper() in self.upper_letters and self.upper_letters[t.upper()] >= 2:
                        bonus -= 0.08
            # Degenerate identical double point like "X X" is almost never a valid segment
            if len(toks) == 2 and toks[0] == toks[1] and toks[0].isupper() and self.upper_seqs[cand.strip()] == 0:
                bonus -= 0.09

        # 2. Separable Monomial Differential Consistency (e.g. f y d \overline{y} vs f x d \overline{y})
        m_sep = re.match(r"^([a-z])\s+([a-z])\s+d\s+(?:\\overline\s*\{\s*([a-z])\s*\}|([a-z]))$", cand.strip())
        if m_sep:
            v_mid = m_sep.group(2)
            v_diff = m_sep.group(3) or m_sep.group(4)
            if v_mid == v_diff:
                bonus += 0.13

        # 3. Exact Symbolic Algebraic Step Proof against neighboring Green equations on the SAME page!
        if self.equations and (r"\gleich" in cand or "=" in cand) and len(toks) >= 5:
            cand_res = parse_equation_residual(cand)
            if cand_res is not None:
                for nb_idx, nb_str, nb_res in self.equations:
                    if nb_idx == idx or nb_str.strip() == cand.strip():
                        continue
                    if is_exact_algebraic_step(nb_res, cand_res):
                        bonus += 0.24
                        break

        return round(bonus, 4)


def generate_targeted_math_twins(pred: str, page_mem: PageContextMemory):
    """
    Generates a tiny set of high-plausibility single-token confusion twins ONLY when `pred`
    shows a page-context anomaly (unknown geometry letter, degenerate double letter, mixed case,
    or unverified differential equation on a page with other equations).
    """
    twins = []
    toks = pred.strip().split()
    if not toks:
        return twins

    # Case 1: Geometry label with suspicious letter
    if is_geometry_label(pred) and page_mem.n_confident >= 2:
        for i, t in enumerate(toks):
            cands_t = list(CONFUSABLE_LETTER_TWINS.get(t, []))
            if len(t) == 1 and t.islower() and t.upper() in page_mem.upper_letters:
                cands_t.append(t.upper())
            for rep in set(cands_t):
                tw = " ".join(toks[:i] + [rep] + toks[i + 1:])
                if tw != pred and (page_mem.upper_seqs[tw] >= 1 or (rep.isupper() and page_mem.upper_letters[rep] >= 2)):
                    twins.append(tw)

    # Case 2: Differential equation with neighboring equations on same page -> check single x<->y or +<->- twin
    if page_mem.equations and (r"\gleich" in pred or "=" in pred) and len(toks) >= 5:
        base_res = parse_equation_residual(pred)
        already_proven = any(is_exact_algebraic_step(nr, base_res) for _, ns, nr in page_mem.equations if ns.strip() != pred.strip())
        if not already_proven:
            for i, t in enumerate(toks):
                if t in ("x", "y", "z", "+", "-"):
                    for rep in CONFUSABLE_LETTER_TWINS.get(t, []):
                        if rep.isupper():
                            continue
                        tw = " ".join(toks[:i] + [rep] + toks[i + 1:])
                        tw_res = parse_equation_residual(tw)
                        if tw_res is not None and any(is_exact_algebraic_step(nr, tw_res) for _, ns, nr in page_mem.equations if ns.strip() != tw.strip()):
                            twins.append(tw)

    # Case 3: Separable monomial differential f x d \overline{y} -> test f y d \overline{y}
    m_sep = re.match(r"^([a-z])\s+([a-z])\s+d\s+\\overline\s*\{\s*([a-z])\s*\}$", pred.strip())
    if m_sep and m_sep.group(2) != m_sep.group(3) and m_sep.group(2) in CONFUSABLE_LETTER_TWINS.get(m_sep.group(3), []):
        twins.append(f"{m_sep.group(1)} {m_sep.group(3)} d \\overline {{ {m_sep.group(3)} }}")

    return list(dict.fromkeys(twins))


def evaluate_zero_tolerance_gate4(
    a1_pred: str,
    a2_pred: str,
    b_pred: str,
    a1_tok_sc: float,
    a2_tok_sc: float,
    b_tok_sc: float,
    mirror_sc: float,
    canonical_fn,
    page_bonus: float = 0.0,
) -> tuple:
    """
    4-Gate Zero-Tolerance Admission Controller ("四重零容忍绿灯门禁"):
    Returns (is_green: bool, reason: str).
    Only emits GREEN_ACCEPT when ALL 4 independent gates pass with zero red flags!
    """
    if not a1_pred or not a2_pred or not b_pred:
        return False, "missing_brain_pred"
    c1, c2, cb = canonical_fn(a1_pred, True), canonical_fn(a2_pred, True), canonical_fn(b_pred, True)
    if not (c1 and c1 == c2 == cb):
        return False, "brains_disagree"
    toks = a2_pred.strip().split()
    if a2_pred.count("{") != a2_pred.count("}") or a2_pred.count("(") != a2_pred.count(")"):
        return False, "unbalanced_syntax"
    if not toks or toks[-1] in DANGLING_END:
        return False, "dangling_operator"
    if a1_tok_sc <= -0.09 or a2_tok_sc <= -0.09 or b_tok_sc <= -0.25:
        return False, "low_confidence"
    if mirror_sc < 0.38:
        return False, "low_mirror_match"
    if page_bonus < -0.05:
        return False, "page_context_anomaly"
    return True, "GREEN_4GATE_PASS"
