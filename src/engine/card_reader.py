"""Read every voter card on a page.

Per page: crop zones once -> one stacked Tesseract call per zone type -> RapidOCR rec-only on every
serial and Voter ID (always cross-checked) -> parse labelled fields while remembering where each value
sits in the image -> validate -> re-read ONLY cells that fail a check or have low confidence, in
batched rounds, stopping as soon as two valid reads agree. Nothing is guessed: a cell without two
agreeing valid reads (or one clean high-confidence read for free-text fields) stays unresolved and is
highlighted yellow in the workbook.
"""

import os
import re
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from rapidfuzz import fuzz

from src.engine import ocr as O
from src.field_extractor import FieldExtractor
from src.models import RelationshipEnum
from src.voter_card_detector import CardCropResult, VoterCardDetector

# Opt-in: cross-check EVERY name with RapidOCR instead of only failed / low-confidence ones (catches confident
# single-engine misreads such as "SAMPLEDAI" for "SAMPLEDRI", at extra RapidOCR time).
CROSSCHECK_ALL_NAMES = os.getenv("CROSSCHECK_ALL_NAMES", "0").lower() in ("1", "true", "yes")
CONF_MIN = 80.0          # Tesseract word confidence needed to accept a single free-text read
DIGIT_STRETCH = 1.6     # see RapidRec.rec: dense digit strings need horizontal room for doubled digits
STAMP_MIN = 250         # stamp-stroke pixels: Booth 23 deleted cards 432-1100+, active cards <= 113


def stamp_min() -> float:
    return STAMP_MIN * O.SCALE * O.SCALE  # an area: scales with the square of the resolution
DIGITS = "0123456789"
EPIC_WL = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789/"
# NB: no apostrophe -- pytesseract splits the config string with shlex and a quote breaks it
NAME_WL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz.-"
HOUSE_WL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789/-.,()"
GENDER_WL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

NAME_RE = re.compile(r"^[A-Za-z](?:[A-Za-z.'\-]| (?! ))*$")
HOUSE_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9/\-.,()]| (?! ))*$")
EPIC_STD_RE = re.compile(r"^[A-Z]{3}[0-9]{7}$")
EPIC_LEGACY_RE = re.compile(r"^[A-Z]{2,3}/[0-9]{2,4}/[0-9]{2,4}/[0-9]{4,7}$")
GENDERS = {"male": "Male", "female": "Female", "third gender": "Third Gender"}
DELETION_CODES = {"E": "Expired", "S": "Shifted", "R": "Duplicate", "M": "Missing", "Q": "Disqualified"}

FIELDS = ("name", "rel", "house", "age", "gender")
FUZZY_LABELS = {
    "name": ["name"],
    "father": ["fathersname", "fathername"],
    "husband": ["husbandsname", "husbandname"],
    "mother": ["mothersname", "mothername"],
    "other": ["othersname", "others", "guardiansname"],
    "house": ["housenumber", "houseno"],
    "age": ["age"],
    "gender": ["gender"],
}
REL_KEY_TO_ENUM = {"father": "Father", "husband": "Husband", "mother": "Mother", "other": "Other"}


# --------------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------------

def norm_value(kind: str, raw: str) -> str:
    v = O.norm_spaces(raw)
    if kind == "serial":
        return "".join(ch for ch in v if ch.isdigit()) if re.fullmatch(r"[\d ]+", v or "x") else v.replace(" ", "")
    if kind == "epic":
        return v.replace(" ", "").upper()
    if kind == "gender":
        return GENDERS.get(v.lower(), v)
    if kind == "age":
        # "31 Gautht.female" (gender label hidden by a stamp): the age value is the leading number
        m = re.match(r"^(\d{1,3})(?![\d])(?:\s|$)", v)
        return m.group(1) if m else v
    if kind in ("name", "rel", "house"):
        return v.strip(" :;,")
    return v


def is_valid(kind: str, v: str) -> bool:
    if not v:
        return False
    if kind == "serial":
        return v.isdigit() and not v.startswith("0") and int(v) > 0
    if kind == "epic":
        return bool(EPIC_STD_RE.match(v) or EPIC_LEGACY_RE.match(v))
    if kind in ("name", "rel"):
        return bool(NAME_RE.match(v))
    if kind == "house":
        return bool(HOUSE_RE.match(v))
    if kind == "age":
        return v.isdigit() and 18 <= int(v) <= 120
    if kind == "gender":
        return v in GENDERS.values()
    if kind == "badge":
        return v in ("", "#") or v in DELETION_CODES
    return True


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def gender_class(v: str) -> str:
    """
    Gender is one of three printed words. A read within 1 edit of exactly one of them (and strictly further
    from the others) is a read of that word ("Femaie"/"Fomale" -> Female, "Maie" -> Male).
    """
    if v in GENDERS.values():
        return v
    low = (v or "").strip().lower()
    if len(low) < 3:
        return ""
    d = {canon: _lev(low, key) for key, canon in GENDERS.items()}
    best = min(d, key=d.get)
    if d[best] <= 1 and all(dv > d[best] for k, dv in d.items() if k != best):
        return best
    return ""


def _family(method: str) -> str:
    return "rapid" if method.startswith("rapid") else "tess"


def consensus(kind: str, reads: List[Tuple[str, str]]) -> Optional[str]:
    """
    Accept a value only when BOTH engines (Tesseract and RapidOCR) produced it as a valid read, and no other
    valid value is also backed by both engines. Same-engine agreement is not enough: two reads of the same
    engine share its blind spots (e.g. both read a degraded "55" as "65" after binarisation).
    """
    primary = next((v for m, v in reads if m == "tess"), None)
    fams: Dict[str, set] = {}
    counts: Dict[str, int] = {}
    for m, v in reads:
        if m == "tess_alt" and v == primary:
            continue  # raw vs stamp-removed read of the same pixels
        if kind == "gender":
            v = gender_class(v)
        if is_valid(kind, v):
            fams.setdefault(v, set()).add(_family(m))
            counts[v] = counts.get(v, 0) + 1
    best = [v for v, f in fams.items() if len(f) >= 2]
    if len(best) == 1:
        # ...and no competing valid value read twice (e.g. "1-70" from RapidOCR vs "1-7C" twice from Tesseract)
        if any(c >= 2 for v, c in counts.items() if v != best[0]):
            return None
        return best[0]
    if best or kind != "age":
        return None
    # Age: RapidOCR read the same value from two image variants, and a Tesseract read of the same length
    # agrees on every digit it did produce ("&5" vs "55"); no Tesseract read gives a different valid age.
    rapid_vals = [v for m, v in reads if _family(m) == "rapid" and is_valid(kind, v)]
    tess_vals = [v for m, v in reads if _family(m) == "tess"]
    for v in set(rapid_vals):
        if rapid_vals.count(v) < 2:
            continue
        if any(is_valid(kind, t) and t != v for t in tess_vals):
            continue
        compatible = any(len(t) == len(v) and any(ch.isdigit() for ch in t)
                         and all((not a.isdigit()) or a == b for a, b in zip(t, v)) for t in tess_vals)
        if compatible:
            return v
    return None


# --------------------------------------------------------------------------------------------
# Stamp suppression (DELETED overlay is a thin grey OUTLINE drawn at ~35 degrees)
# --------------------------------------------------------------------------------------------

def _line_kernel(length: int, angle_deg: float) -> np.ndarray:
    k = np.zeros((length, length), np.uint8)
    c = (length - 1) / 2.0
    dx = np.cos(np.radians(angle_deg)) * c
    dy = -np.sin(np.radians(angle_deg)) * c
    cv2.line(k, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 1, 1)
    return k


def stamp_angle(gray: np.ndarray) -> Optional[float]:
    """Angle (deg, 15-75) of the long straight oblique strokes of a DELETED overlay, or None if there are none."""
    inv = (gray < 190).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(inv, 1, np.pi / 360, threshold=18, minLineLength=16, maxLineGap=2)
    if lines is None:
        return None
    angs = []
    for x1, y1, x2, y2 in lines[:, 0, :]:
        a = float(np.degrees(np.arctan2(-(y2 - y1), x2 - x1))) % 180.0
        if 15.0 <= a <= 75.0:
            angs.append(a)
    return float(np.median(angs)) if angs else None


def _stamp_mask(gray: np.ndarray, ang: float) -> np.ndarray:
    inv = (gray < 200).astype(np.uint8) * 255
    mask = np.zeros_like(inv)
    # 17 px oriented openings at the stamp's own angle and its perpendicular: printed text strokes are
    # horizontal/vertical or shorter than 17 px, so they are (almost) never selected.
    for a in (ang - 2, ang, ang + 2, ang + 88, ang + 90, ang + 92):
        mask = cv2.bitwise_or(mask, cv2.morphologyEx(inv, cv2.MORPH_OPEN, _line_kernel(max(9, O.px(17)) | 1, a)))
    return mask


def suppress_stamp(gray: np.ndarray) -> np.ndarray:
    """
    Remove a DELETED overlay (thin outline letters at ~30 deg) and inpaint the removed pixels so text strokes
    crossing it are reconnected. Returns the input unchanged when no stamp strokes are found.
    """
    ang = stamp_angle(gray)
    if ang is None:
        return gray
    mask = _stamp_mask(gray, ang)
    if not mask.any():
        return gray
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8))
    return cv2.inpaint(gray, mask, 2, cv2.INPAINT_TELEA)


def stamp_score(gray: np.ndarray) -> int:
    ang = stamp_angle(gray)
    if ang is None:
        return 0
    return int(cv2.countNonZero(_stamp_mask(gray, ang)))


# --------------------------------------------------------------------------------------------
# Field parsing with image positions
# --------------------------------------------------------------------------------------------

def _word_spans(line: Dict) -> List[Tuple[int, int, Tuple]]:
    spans = []
    pos = 0
    for w in line["words"]:
        spans.append((pos, pos + len(w[4]), w))
        pos += len(w[4]) + 1
    return spans


def _char_range_to_x(line: Dict, c0: int, c1: int) -> Tuple[Optional[float], Optional[float], float]:
    x0 = x1 = None
    confs = []
    for ws, we, w in _word_spans(line):
        if we <= c0 or ws >= c1:
            continue
        wl = max(1, we - ws)
        width = w[2] - w[0]
        lx = w[0] + (max(0, c0 - ws) / wl) * width
        rx = w[0] + (min(wl, c1 - ws) / wl) * width
        x0 = lx if x0 is None else min(x0, lx)
        x1 = rx if x1 is None else max(x1, rx)
        if w[5] >= 0:
            confs.append(w[5])
    return x0, x1, (min(confs) if confs else 0.0)


def _label_key(txt: str) -> str:
    # Label text only (never voter data): undo classic OCR glyph splits before comparing.
    k = re.sub(r"[^a-z]", "", txt.lower())
    return k.replace("rn", "m").replace("vv", "w").replace("cl", "d")


def _fuzzy_label(seg: str) -> Optional[Tuple[str, int]]:
    """Match an unrecognised label like 'Fatners Narne :' -> ('father', value_offset) by edit distance."""
    m = re.match(r"^\s*([A-Za-z' ]{2,22}?)\s*[:;>]\s*", seg)
    if not m:
        return None
    key = _label_key(m.group(1))
    if len(key) < 3:
        return None
    scored = []
    for field, variants in FUZZY_LABELS.items():
        d = min(_lev(key, v) for v in variants)
        tol = 1 if len(key) <= 6 else 2
        if d <= tol:
            scored.append((d, field))
    if not scored:
        return None
    scored.sort()
    if len(scored) > 1 and scored[0][0] == scored[1][0] and scored[0][1] != scored[1][1]:
        return None  # equally close to two different labels
    return scored[0][1], m.end()


_LABELISH = re.compile(r"^\s*[A-Za-z' ]{2,22}?\s*[:;]")


def parse_card_lines(fx: FieldExtractor, lines: List[Dict]) -> Dict[str, Any]:
    """
    Parse labelled fields from Tesseract lines, recording for each field the (line, char range)
    parts its value came from so the exact pixels can be re-read later.
    """
    fields: Dict[str, Dict[str, Any]] = {}
    rel_type = ""
    active: Optional[str] = None
    for li, line in enumerate(lines):
        text = line["text"]
        if text.strip().lower() in ("photo", "available", "not available", "photo available"):
            continue
        matches = list(fx._inline_label_re.finditer(text))
        seg_bounds: List[Tuple[int, int]] = []
        if len(matches) <= 1:
            seg_bounds = [(0, len(text))]
        else:
            starts = [m.start() for m in matches]
            if starts[0] > 0 and text[:starts[0]].strip():
                seg_bounds.append((0, starts[0]))
            for i, s in enumerate(starts):
                seg_bounds.append((s, starts[i + 1] if i + 1 < len(starts) else len(text)))

        for s0, s1 in seg_bounds:
            raw_seg = text[s0:s1]
            lead = len(raw_seg) - len(raw_seg.lstrip())
            seg = raw_seg.strip()
            base = s0 + lead
            hit: Optional[Tuple[str, int, int]] = None  # field, value start, value end (line char offsets)

            for rel_enum, rel_re in fx._rel_patterns:
                m = rel_re.match(seg)
                if m:
                    if "rel" not in fields:
                        rel_type = rel_enum.value
                        hit = ("rel", base + m.start(1), base + m.end(1))
                    else:
                        hit = ("_dup", 0, 0)
                    break
            if hit is None:
                for fname, rx in (("name", fx._name_re), ("house", fx._house_re), ("age", fx._age_re), ("gender", fx._gender_re)):
                    m = rx.match(seg)
                    if m:
                        hit = (fname, base + m.start(1), base + m.end(1)) if fname not in fields else ("_dup", 0, 0)
                        break
            if hit is None:
                fz = _fuzzy_label(seg)
                if fz:
                    lab, voff = fz
                    fname = lab
                    if lab in REL_KEY_TO_ENUM:
                        fname = "rel"
                    if fname not in fields:
                        if fname == "rel":
                            rel_type = REL_KEY_TO_ENUM[lab]
                        hit = (fname, base + voff, base + len(seg))
                    else:
                        hit = ("_dup", 0, 0)

            if hit is not None:
                fname, v0, v1 = hit
                if fname == "_dup":
                    active = None
                    continue
                fields[fname] = {"parts": [(li, v0, v1)]}
                active = fname if fname in ("name", "rel", "house") else None
            elif active in ("name", "rel") and s0 == 0 and not _LABELISH.match(seg):
                # wrapped continuation of a name; a "Something :" line is an unread label, never a continuation
                fields[active]["parts"].append((li, base, base + len(seg)))
            else:
                active = None

    for fname, f in fields.items():
        texts, confs = [], []
        for li, c0, c1 in f["parts"]:
            texts.append(lines[li]["text"][c0:c1])
            _, _, cf = _char_range_to_x(lines[li], c0, c1)
            if lines[li]["text"][c0:c1].strip():
                confs.append(cf)
        f["raw"] = O.norm_spaces(" ".join(texts))
        f["conf"] = min(confs) if confs else 0.0
    return {"fields": fields, "rel_type": rel_type}


# --------------------------------------------------------------------------------------------
# Card reading
# --------------------------------------------------------------------------------------------

def _tight(gray: np.ndarray, thr: int = 170) -> np.ndarray:
    bb = O.ink_bbox(gray, thr)
    if bb is None:
        return gray
    x0, y0, x1, y1 = bb
    return gray[max(0, y0 - 2):y1 + 2, max(0, x0 - 2):x1 + 2]


def _strip_frame(gray: np.ndarray) -> np.ndarray:
    """Whiten long straight box/border lines inside small zone crops (serial box, EPIC header)."""
    inv = (gray < 170).astype(np.uint8) * 255
    h, w = inv.shape
    hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(w * 0.5)), 1))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(12, int(h * 0.7))))
    lines = cv2.bitwise_or(cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk), cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk))
    out = gray.copy()
    out[cv2.dilate(lines, np.ones((3, 3), np.uint8)) > 0] = 255
    return out


STROKES = set("Il1|!i")  # this font's I, l, 1 are bare vertical strokes; engines pick any of these glyphs
PUNCT = set(".,")        # the small dot after an initial is often read as a comma


def merge_letters(a: str, b: str) -> Optional[str]:
    """
    Compare two reads letter by letter (spaces removed). Identical characters must match; where both reads
    saw a bare vertical stroke, the letter is taken from whichever read produced a LETTER (I or l) -- if
    one says I and the other l, or neither produced a letter, there is no agreement. '.'/',' -> '.'.
    Returns the agreed letter string or None.
    """
    if len(a) != len(b):
        return None
    out = []
    for x, y in zip(a, b):
        if x == y:
            out.append(x)
        elif x in STROKES and y in STROKES:
            letters = {c for c in (x, y) if c in "Ili"}
            if not letters:
                return None
            out.append(letters.pop() if len(letters) == 1 else "\x00")  # I vs l: settled by word case
        elif x in PUNCT and y in PUNCT:
            out.append(".")
        else:
            return None
    return "".join(out)


def _settle_stroke_case(v: str) -> Optional[str]:
    """
    A bare vertical stroke that one engine read as "I" and the other as "l" is the same glyph in this font.
    Inside a word whose other letters are all capitals it is "I" ("PI." not "Pl."); all lowercase -> "l";
    mixed or no other letters -> unresolved.
    """
    out = []
    for word in v.split(" "):
        if "\x00" in word:
            others = [ch for ch in word if ch.isalpha()]
            if others and all(ch.isupper() for ch in others):
                word = word.replace("\x00", "I")
            else:
                return None  # lowercase / mixed words: "l" vs "i" vs "I" cannot be told apart
        out.append(word)
    return " ".join(out)


def letters_match(tess_letters: str, other_letters: str) -> bool:
    return merge_letters(tess_letters, other_letters) is not None


def _space_positions(v: str) -> List[int]:
    """Letter index before which each space occurs ("SITARA E" -> [6])."""
    out, n = [], 0
    for ch in v:
        if ch == " ":
            out.append(n)
        else:
            n += 1
    return out


class CardCell:
    __slots__ = ("kind", "reads", "value", "resolved", "reason", "crops", "forced", "single_ok", "img_reads", "how")

    def __init__(self, kind: str):
        self.kind = kind
        self.reads: List[Tuple[str, str]] = []
        self.value = ""
        self.resolved = False
        self.reason = ""
        self.crops: List[np.ndarray] = []   # native value crops (one per wrapped line)
        self.forced = False                 # require 2 agreeing reads even if the first looks clean
        self.single_ok = False
        self.img_reads: List[Tuple[str, str, List[int]]] = []  # (engine family, image-spaced read, ambiguous positions)
        self.how = ""

    def add(self, method: str, raw: str):
        self.reads.append((method, norm_value(self.kind, raw)))

    def _name_consensus(self) -> Optional[str]:
        """
        Names / relative names:
        (A) two valid reads agree exactly and come from different engines (two Tesseract reads share the
            same blind spots: this font's "I" comes out as "!" and some spaces are dropped), or
        (B) an image-spaced read (words split on measured ink gaps) has the same letters as a read from the
            other engine; spacing then comes from the gaps. A dot-then-3px gap is ambiguous and must be
            settled by a Tesseract line read with the same letters, otherwise nothing is accepted.
        """
        primary = next((v for m, v in self.reads if m == "tess"), None)
        by_val: Dict[str, set] = {}
        for m, v in self.reads:
            if m == "tess_alt" and v == primary:
                continue
            if is_valid(self.kind, v):
                by_val.setdefault(v, set()).add(_family(m))
        cands = [v for v, fam in by_val.items() if len(fam) >= 2]
        if len(cands) > 1:
            return None
        if len(cands) == 1:
            cand = cands[0]
            supporters = [m for m, v in self.reads if v == cand]
            if all("words" in m for m in supporters):
                # word-by-word reads share one image split, so their spacing is not independent: if a line read
                # with the same letters saw an extra space (tight "N A" gap), the spacing is ambiguous
                cand_sp = set(_space_positions(cand))
                for m, v in self.reads:
                    if "words" in m or not v:
                        continue
                    if merge_letters(cand.replace(" ", ""), v.replace(" ", "")) is not None and                             not set(_space_positions(v)).issubset(cand_sp):
                        return None
            self.how = "2 engines agree"
            return cand
        line_reads = [(m, v) for m, v in self.reads if "words" not in m]
        for fam, img_text, amb in self.img_reads:
            letters = img_text.replace(" ", "")
            # may contain a generic bar "|" (see read_words); only the MERGED result has to be a valid name
            if not letters or not is_valid(self.kind, img_text.replace("|", "I")):
                continue
            for m, v in self.reads:
                if _family(m) == fam:
                    continue
                merged = merge_letters(letters, v.replace(" ", ""))
                if merged is None:
                    continue
                letters_out = merged
                sp = set(_space_positions(img_text))
                # another read has a space where the image shows no split ("XYZ.SAMPLAN ATESTY" with a tight
                # "N A" gap): the spacing is ambiguous, do not accept
                if not set(_space_positions(v)).issubset(sp | set(amb)):
                    continue
                ok = True
                for pos in amb:
                    votes = {pos in set(_space_positions(lv)) for lm, lv in line_reads
                             if _family(lm) == "tess" and letters_match(lv.replace(" ", ""), letters)}
                    if len(votes) != 1:
                        ok = False
                        break
                    if votes.pop():
                        sp.add(pos)
                    else:
                        sp.discard(pos)
                if not ok:
                    continue
                out, n = [], 0
                for ch in letters_out:
                    if n and n in sp:
                        out.append(" ")
                    out.append(ch)
                    n += 1
                cand = "".join(out)
                if "\x00" in cand:
                    cand = _settle_stroke_case(cand)
                    if cand is None:
                        continue
                if is_valid(self.kind, cand):
                    self.how = "letters agree across engines; spaces from image gaps"
                    return cand
        return None

    def settle(self) -> bool:
        if self.resolved:
            return True
        cv = self._name_consensus() if self.kind in ("name", "rel") else consensus(self.kind, self.reads)
        if cv is not None:
            if not self.how:
                self.how = "2 reads agree"
            self.value, self.resolved, self.reason = cv, True, ""
            return True
        if self.single_ok and not self.forced and self.reads and is_valid(self.kind, self.reads[0][1]):
            self.value, self.resolved, self.reason = self.reads[0][1], True, ""
            self.how = "single clean read"
            return True
        return False

    def finalize(self):
        if self.settle():
            return
        valid = [v for _, v in self.reads if is_valid(self.kind, v)]
        if self.reads and is_valid(self.kind, self.reads[0][1]):
            self.value = self.reads[0][1]
        elif valid:
            self.value = max(set(valid), key=valid.count)
        else:
            self.value = self.reads[0][1] if self.reads else ""
        if not self.reason:
            if not self.reads or not any(v for _, v in self.reads):
                self.reason = "Not readable"
            elif not valid:
                self.reason = "No valid read"
            else:
                self.reason = "Reads disagree"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "resolved": self.resolved,
            "reason": self.reason,
            "how": self.how,
            "reads": [[m, v] for m, v in self.reads],
        }


ROW_ORDER = ["Serial No", "Voter ID", "Name", "Father Name", "House No", "Age", "Gender", "Other Relation", "Status"]


DELETED_STAY_YELLOW = ("Serial No", "Status")


def derive_row(card: Dict[str, Any]) -> Dict[str, Any]:
    """
    Workbook values and yellow flags of one card, from its cells (the one place these rules live; used by the
    extraction, the re-verification agent and human edits):
    - Father Name only when the relation label says Father; Husband / Mother / Other go to Other Relation.
    - A cell is yellow when it is unresolved, or the relation label is unreadable, or a Father card has no name.
    - A human edit wins over every read and is never yellow (unless the person marked the cell unreadable).
    - On a Deleted row only Serial No and Status can be yellow; its other doubtful cells go to card["deleted_unread"]
      (shown red in the workbook, not needed for VERIFIED).
    The card's Status (and a Status flag, if any) is kept as it is.
    """
    cells = card["cells"]
    rel_type = card.get("relation_type", "")
    rel = cells["rel"]
    v = card.setdefault("values", {})
    v["Serial No"] = cells["serial"]["value"]
    v["Voter ID"] = cells["epic"]["value"]
    v["Name"] = cells["name"]["value"]
    v["Father Name"] = rel["value"] if rel_type == "Father" else ""
    v["House No"] = cells["house"]["value"]
    v["Age"] = cells["age"]["value"]
    v["Gender"] = cells["gender"]["value"]
    v["Other Relation"] = f"{rel_type}: {rel['value']}" if rel_type and rel_type != "Father" and rel["value"] else ""
    v.setdefault("Status", "Active")
    card["relation_name"] = rel["value"]

    old = card.get("unresolved", {})
    unresolved: Dict[str, str] = {}
    if not cells["serial"]["resolved"]:
        unresolved["Serial No"] = cells["serial"]["reason"]
    if not cells["epic"]["resolved"]:
        unresolved["Voter ID"] = cells["epic"]["reason"]
    if not cells["name"]["resolved"]:
        unresolved["Name"] = cells["name"]["reason"]
    if not rel_type:
        unresolved["Father Name"] = "Relation label not readable"
    elif rel_type == "Father":
        if not rel["resolved"] or not rel["value"]:
            unresolved["Father Name"] = rel["reason"] or "Father Name blank on a Father card"
    elif not rel["resolved"]:
        unresolved["Other Relation"] = rel["reason"]
    for kind, col in (("house", "House No"), ("age", "Age"), ("gender", "Gender")):
        if not cells[kind]["resolved"]:
            unresolved[col] = cells[kind]["reason"]
    if "Status" in old:
        unresolved["Status"] = old["Status"]
    for col, edit in (card.get("human_edits") or {}).items():
        if edit.get("mark") == "unreadable":
            # a person looked and could not read it either: stays yellow, the agent still never touches it
            unresolved[col] = "Unreadable on the card (marked by a person)"
            continue
        v[col] = edit["value"]
        unresolved.pop(col, None)
        if col in ("Father Name", "Other Relation"):
            unresolved.pop("Father Name", None)
            unresolved.pop("Other Relation", None)
    ordered = {k: unresolved[k] for k in ROW_ORDER if k in unresolved}
    # Deleted voters: a doubtful Name / Voter ID / House No ... is of no use to anyone, so it is not a yellow cell
    # (no human fix needed, the agent does not re-read it). It goes to the red zone. Serial No and Status stay yellow
    # on deleted rows too, because they decide the row counts.
    red: Dict[str, str] = {}
    if v["Status"] == "Deleted":
        red = {k: ordered.pop(k) for k in list(ordered) if k not in DELETED_STAY_YELLOW}
    card["unresolved"] = ordered
    card["deleted_unread"] = red
    return card


def join_words(words: List[str], gaps: List[int]) -> Tuple[str, List[int]]:
    """
    Join word reads using the measured gap before each word (Booth 23, threshold 190):
    >= 4 px -> space; 3 px -> space, except before a word starting with "." ("I|.TESTANI" is "I.TESTANI");
    3 px after a word ending in "." is ambiguous (returned in the ambiguous list, spaced by default).
    Returns (text, ambiguous letter positions).
    """
    if not words:
        return "", []
    out = words[0]
    n = len(words[0])
    amb: List[int] = []
    for prev, w, g in zip(words, words[1:], gaps):
        if g >= O.sure_gap():
            out += " " + w
        elif g <= 2 or w.startswith("."):
            out += w            # only happens right after a dot: "E." + "TESTI" -> "E.TESTI"
        elif prev.endswith("."):
            amb.append(n)       # dot then a 3 px gap: ambiguous, settled by a Tesseract line read
            out += " " + w
        else:
            out += " " + w
        n += len(w)
    return out, amb


def word_crops(crops: Sequence[np.ndarray]) -> List[Tuple[List[np.ndarray], List[int], List[int]]]:
    """Split each (wrapped-line) crop into word crops (+ gaps between words, + gap before each word's dot)."""
    out = []
    for crop in crops:
        words = O.split_words(crop)
        predot = list(O.LAST_PREDOT)
        out.append(([_tight(crop[:, max(0, s - 1):e + 1]) for s, e in words], O.word_gaps(words), predot))
    return out


def _flatten_parts(parts: List[Tuple[List[Any], List[int], List[int]]]) -> Tuple[List[Any], List[int], List[int]]:
    """Join wrapped lines; a line wrap counts as a certain word boundary."""
    items: List[Any] = []
    gaps: List[int] = []
    predots: List[int] = []
    for k, (ws, gs, pd) in enumerate(parts):
        if k and items:
            gaps.append(99)
        items.extend(ws)
        gaps.extend(gs)
        predots.extend(pd)
    return items, gaps, predots


def read_words(cells: List["CardCell"], crops_of: Callable[["CardCell"], List[np.ndarray]],
               recognise: Callable[[List[np.ndarray]], List[str]], family: str, method: str):
    """Word-by-word read of each cell's value pixels, joined with the image-gap spacing rule."""
    plan = []
    jobs: List[np.ndarray] = []
    for cell in cells:
        words, gaps, predots = _flatten_parts(word_crops(crops_of(cell)))
        plan.append((cell, len(jobs), len(words), gaps, predots))
        jobs.extend(words)
    texts = recognise(jobs) if jobs else []
    if family == "rapid":
        # RapidOCR drops a thin trailing bar or turns a lone "I." into a CJK glyph; where the IMAGE shows a
        # bare vertical bar, record a generic bar "|" for that glyph. Which letter it is must still come
        # from the other engine (merge_letters only accepts I/l from a read that produced a letter).
        fixed = []
        for img, t in zip(jobs, texts):
            t = t.replace(" ", "")
            whole, dot_end, last_bar = O.stroke_glyph(img)
            if whole:
                t = "|" + ("." if dot_end else "")
            elif last_bar and t and t[-1] not in STROKES and not (dot_end and t.endswith(".")):
                t = t + "|"
            fixed.append(t)
        texts = fixed
    else:
        # Tesseract reads a lone capital as a doubled pair ("P" -> "Pp", "C" -> "Cc"). A crop holding exactly
        # one glyph (one body component, optionally a trailing dot) can only be one letter (+ the dot).
        fixed = []
        for img, t in zip(jobs, texts):
            t = t.replace(" ", "")
            core = t.rstrip(".")
            if len(core) == 2 and core[1].lower() == core[0].lower() and O.glyph_count(img) == 1:
                t = core[0] + t[len(core):]
            fixed.append(t)
        texts = fixed
    # The image shows a dot at the end of a word ("P.", "KAY.") but the read has none: both engines sometimes
    # drop it ("P.SAMPLESHULU" -> "P SAMPLESHULU"). Such a read is incomplete and must not count.
    checked = []
    for img, t in zip(jobs, texts):
        d_start, d_end = O.dot_flags(img)
        if t and ((d_end and not t.endswith((".", ","))) or (d_start and not t.startswith((".", ",")))):
            t = ""
        # more separate glyphs in the image than letters in the read = a dropped letter ("EXAMPLEPALL" for
        # "...PALLI"); touching letters can only lower the glyph count, so this never rejects a complete read
        if t and O.glyph_count(img) > len([ch for ch in t if ch not in ".,"]):
            t = ""
        checked.append(t)
    texts = checked
    for cell, start, cnt, gaps, predots in plan:
        ws = [t.replace(" ", "") for t in texts[start:start + cnt]]
        if not ws or any(not w for w in ws):
            cell.add(method, "")  # a word the engine could not read empties the whole read
            continue
        # a dot preceded by a word-sized gap is its own token ("R .TESTMURTI", "TESTY .P")
        ws2: List[str] = []
        gaps2: List[int] = []
        for j, w in enumerate(ws):
            if j:
                gaps2.append(gaps[j - 1])
            if j < len(predots) and predots[j] >= O.sure_gap() and len(w) > 1 and w.endswith("."):
                ws2.append(w[:-1])
                gaps2.append(predots[j])
                ws2.append(".")
            else:
                ws2.append(w)
        txt, amb = join_words(ws2, gaps2)
        cell.add(method, txt)
        cell.img_reads.append((family, norm_value(cell.kind, txt), amb))


class PageCardReader:
    """Reads all cards of one page. Engines are shared per worker process."""

    def __init__(self, fx: FieldExtractor, card_det: VoterCardDetector, rapid: O.RapidRec):
        self.fx = fx
        self.card_det = card_det
        self.rapid = rapid
        self.t: Dict[str, float] = {}

    def _tick(self, key: str, t0: float):
        self.t[key] = self.t.get(key, 0.0) + (time.perf_counter() - t0)

    # ---- value crops -----------------------------------------------------------------------
    @staticmethod
    def _value_crop(det: np.ndarray, line: Dict, c0: int, c1: int, extend_right: bool, right_limit: Optional[float],
                    pad_y: int = 0, wide: bool = False) -> Tuple[Optional[np.ndarray], bool, int]:
        """
        Crop the pixels of a value. Returns (crop, ink_beyond_ocr, image_word_count).
        `ink_beyond_ocr` is True when ink continues right of the last OCR'd character (a dropped
        trailing letter), which forces a re-read.
        `pad_y` adds rows above/below; `wide` (agent) starts a little left of the OCR'd value instead of at the
        image colon and always runs to the card's right edge.
        """
        x0, x1, _ = _char_range_to_x(line, c0, c1)
        if x0 is None:
            return None, False, 0
        h, w = det.shape
        y0 = max(0, int(line["y0"]) - 2 - pad_y)
        y1 = min(h, int(np.ceil(line["y1"])) + 3 + pad_y)
        left = max(0, int(x0) - 2)
        if wide:
            left = max(0, int(x0) - O.px(8))
            extend_right, right_limit = True, right_limit
        # Start right after the label's colon as seen in the IMAGE (OCR often misreads or fuses it)
        # (nearest colon to the LEFT of the OCR'd start: Tesseract's word box can begin a glyph late, e.g. the box
        # of "MSAMPLEKAR" started at the S, which hid the space after "M")
        colons = O.find_colons(det[y0:y1, :])
        near = [cx for cx in colons if cx[1] <= x0 + O.px(10) and (x0 - cx[1]) <= O.px(60)]
        if near and not wide:
            left = near[-1][1] + 1
        elif near and wide:
            left = max(left, near[-1][1] + 1)   # never include the colon itself ("6" read from ": 5")
        if right_limit is not None:
            right = min(w, int(right_limit))
        elif extend_right:
            right = w - 2
        else:
            right = min(w, int(np.ceil(x1)) + 3)
        band = det[y0:y1, left:right]
        if band.size == 0:
            return None, False, 0
        words = O.split_words(band)
        if not words:
            return band, False, 0
        ink_right = words[-1][1] + left
        beyond = ink_right > (x1 + 4)
        return band[:, : max(1, words[-1][1] + 3)], beyond, len(words)

    def field_crops(self, det: np.ndarray, lines: List[Dict], fields: Dict[str, Any], kind: str,
                    pad_y: int = 0, wide: bool = False) -> List[np.ndarray]:
        """Value crops of one parsed field (one per wrapped line), same geometry rules as `read`."""
        f = fields.get(kind)
        if f is None:
            return []
        out = []
        for li, c0, c1 in f["parts"]:
            line = lines[li]
            right_limit = None
            if kind == "age" and "gender" in fields:
                gli, gc0, _ = fields["gender"]["parts"][0]
                if gli == li:
                    lab = line["text"].lower().rfind("gender", 0, gc0)
                    if lab >= 0:
                        lx, _, _ = _char_range_to_x(line, lab, lab + 1)
                        right_limit = (lx - 2) if lx is not None else None
            crop, _, _ = self._value_crop(det, line, c0, c1, kind in ("name", "rel", "house", "gender"), right_limit,
                                          pad_y=pad_y, wide=wide and kind != "age")
            if crop is not None and crop.size:
                out.append(crop)
        return out

    # ---- main ------------------------------------------------------------------------------
    def read(self, page_rgb: Image.Image, cards_meta: List[Dict[str, Any]], page_no: int, page_type: str,
             crop_saver: Optional[Callable[[Dict[str, Any], Image.Image], str]] = None,
             effort: int = 1) -> List[Dict[str, Any]]:
        t0 = time.perf_counter()
        if cards_meta:
            O.set_scale(float(np.median([m["bbox"][2] for m in cards_meta])))
        crops: List[CardCropResult] = [self.card_det.crop_card(page_rgb, m) for m in cards_meta]
        det = [np.array(c.details_image.convert("L")) for c in crops]
        ser = [_tight(_strip_frame(np.array(c.serial_image.convert("L")))) for c in crops]
        epi = [_tight(_strip_frame(np.array(c.epic_image.convert("L")))) for c in crops]
        badge = [(_tight(np.array(c.badge_image.convert("L"))) if c.badge_image is not None else None) for c in crops]
        self._tick("crop", t0)

        n = len(crops)
        # ---- primary reads ------------------------------------------------------------------
        t0 = time.perf_counter()
        det_lines = O.stack_tesseract(det, scale=3.0, psm=6)
        ser_t = O.stack_tesseract(ser, scale=3.0, psm=6, whitelist=DIGITS)
        epi_t = O.stack_tesseract(epi, scale=3.0, psm=6, whitelist=EPIC_WL)
        self._tick("tesseract", t0)

        t0 = time.perf_counter()
        badge_idx = [i for i, b in enumerate(badge) if b is not None]
        rap = self.rapid.rec(ser + epi, xstretch=DIGIT_STRETCH)
        rap_b = self.rapid.rec([badge[i] for i in badge_idx], xstretch=1.0)
        self._tick("rapid", t0)
        ser_r, epi_r = rap[:n], rap[n:2 * n]
        badge_r = {i: rap_b[k] for k, i in enumerate(badge_idx)}
        if badge_idx:
            t0 = time.perf_counter()
            badge_t_list = O.stack_tesseract([badge[i] for i in badge_idx], scale=3.0, psm=6, whitelist="#ESRMQ")
            self._tick("tesseract", t0)
            badge_t = {i: O.slot_text(badge_t_list[k])[0] for k, i in enumerate(badge_idx)}
        else:
            badge_t = {}

        cards: List[Dict[str, Any]] = []
        for i in range(n):
            serial = CardCell("serial")
            serial.add("tess", O.slot_text(ser_t[i])[0])
            serial.add("rapid", ser_r[i][0])
            serial.forced = True
            epic = CardCell("epic")
            epic.add("tess", O.slot_text(epi_t[i])[0])
            epic.add("rapid", epi_r[i][0])
            epic.forced = True
            cards.append({"i": i, "serial": serial, "epic": epic, "cells": {}, "rel_type": "", "lines": det_lines[i],
                          "ser_img": ser[i]})

            # Status from the left badge in the serial box (E/S/R/M/Q = deleted, '#' = modified)
            b_reads = []
            if badge[i] is not None:
                rb = "".join(ch for ch in badge_r[i][0].upper() if ch in "#ESRMQ")[:1]
                tb = "".join(ch for ch in badge_t.get(i, "").upper() if ch in "#ESRMQ")[:1]
                b_reads = [("rapid", rb), ("tess", tb)]
            cards[-1]["badge_reads"] = b_reads
            cards[-1]["stamp"] = stamp_score(det[i])

        # ---- deleted / stamped cards: second full read with the stamp strokes removed ----------
        alt_parse: Dict[int, Dict[str, Any]] = {}
        stamped = [c["i"] for c in cards if self._looks_deleted(c) or c["stamp"] >= stamp_min()]
        if stamped:
            t0 = time.perf_counter()
            clean = {i: suppress_stamp(det[i]) for i in stamped}
            clean_lines = O.stack_tesseract([clean[i] for i in stamped], scale=3.0, psm=6)
            self._tick("tesseract", t0)
            for i, lines in zip(stamped, clean_lines):
                raw_parse = parse_card_lines(self.fx, det_lines[i])
                clean_parse = parse_card_lines(self.fx, lines)
                # Use the stamp-free image (same geometry) for every later crop of this card
                det[i] = clean[i]
                if len(clean_parse["fields"]) >= len(raw_parse["fields"]):
                    cards[i]["lines"] = lines
                    alt_parse[i] = raw_parse
                else:
                    alt_parse[i] = clean_parse

        # ---- parse primary details ----------------------------------------------------------
        for c in cards:
            i = c["i"]
            parsed = parse_card_lines(self.fx, c["lines"])
            c["rel_type"] = parsed["rel_type"]
            if not c["rel_type"] and i in alt_parse:
                c["rel_type"] = alt_parse[i]["rel_type"]
            fields = parsed["fields"]
            for kind in FIELDS:
                cell = CardCell(kind)
                f = fields.get(kind)
                if f is None:
                    cell.reason = "Label not found"
                    c["cells"][kind] = cell
                    continue
                cell.add("tess", f["raw"])
                if i in alt_parse and kind in alt_parse[i]["fields"]:
                    cell.add("tess_alt", alt_parse[i]["fields"][kind]["raw"])
                beyond_any, count_ok = False, True
                for pi, (li, c0, c1) in enumerate(f["parts"]):
                    line = c["lines"][li]
                    right_limit = None
                    extend = kind in ("name", "rel", "house", "gender")
                    if kind == "age" and "gender" in fields:
                        gli, gc0, _ = fields["gender"]["parts"][0]
                        if gli == li:
                            # stop the age crop just before the "Gender" label
                            gx0, _, _ = _char_range_to_x(line, max(0, gc0 - 1), gc0)
                            lab = line["text"].lower().rfind("gender", 0, gc0)
                            if lab >= 0:
                                lx, _, _ = _char_range_to_x(line, lab, lab + 1)
                                right_limit = (lx - 2) if lx is not None else None
                    crop, beyond, img_words = self._value_crop(det[i], line, c0, c1, extend, right_limit)
                    if crop is not None:
                        cell.crops.append(crop)
                        part_txt = O.norm_spaces(line["text"][c0:c1])
                        if kind in ("name", "rel"):
                            gaps = O.word_gaps(O.split_words(crop))
                            img_spaces = sum(1 for g in gaps if g >= O.px(O.WORD_GAP_MIN))
                            ambiguous = any(O.px(O.WORD_GAP_MIN) <= g < O.sure_gap() for g in gaps) and "." in part_txt
                            n_tess = len(part_txt.split()) - 1
                            # Tesseract's spacing must match the image exactly (dots are attached to the letter
                            # before them, so "KAY.X" has no split); dot-then-3px gaps are never single-read
                            if n_tess != img_spaces or ambiguous:
                                count_ok = False
                        beyond_any = beyond_any or beyond
                raw = f["raw"]
                cell.single_ok = (f["conf"] >= CONF_MIN and not beyond_any and count_ok and bool(cell.crops)
                                  # house numbers: 8/B, 0/C/D/Q, 1/I are confused at this resolution -> 2 engines
                                  and kind != "house"
                                  # lowercase i / l cannot be told apart by one engine ("emparla" vs "emparia")
                                  and not (kind in ("name", "rel") and any(ch in "il" for ch in raw))
                                  and not (kind in ("name", "rel") and CROSSCHECK_ALL_NAMES))
                c["cells"][kind] = cell

        self._gender_from_age_line(cards, det)
        self._escalate(cards, det, ser, epi, effort)

        # ---- deleted cards: read again with the stamp removed ----------------------------------
        out: List[Dict[str, Any]] = []
        for c in cards:
            out.append(self._finish_card(c, crops[c["i"]], cards_meta[c["i"]], page_no, page_type, crop_saver))
        return out

    # ---- escalation rounds ---------------------------------------------------------------------
    def _escalate(self, cards: List[Dict[str, Any]], det, ser, epi, effort: int):
        def pending():
            res = []
            for c in cards:
                for cell in (c["serial"], c["epic"], *c["cells"].values()):
                    if not cell.settle() and (cell.crops or cell.kind in ("serial", "epic")):
                        res.append((c, cell))
            return res

        # Deleted / stamped cards: all text cells need two agreeing reads
        for c in cards:
            if self._looks_deleted(c):
                for cell in c["cells"].values():
                    cell.forced = True

        # Round 1: RapidOCR rec-only on the exact value pixels
        t0 = time.perf_counter()
        todo = pending()
        name_cells = [cell for _, cell in todo if cell.kind in ("name", "rel") and cell.crops]
        other_cells = [cell for _, cell in todo if cell.kind in ("house", "age", "gender") and cell.crops]
        rapid_texts = lambda imgs: [t for t, _ in self.rapid.rec(imgs)]
        tess_texts = lambda imgs: [O.slot_text(ls)[0] for ls in O.stack_tesseract(imgs, scale=3.0, psm=6, whitelist=NAME_WL)]
        if name_cells:
            read_words(name_cells, lambda cell: cell.crops, rapid_texts, "rapid", "rapid_words")
        if other_cells:
            flat = [cr for cell in other_cells for cr in cell.crops]
            res = self.rapid.rec(flat)
            k = 0
            for cell in other_cells:
                parts = [t for t, _ in res[k:k + len(cell.crops)]]
                k += len(cell.crops)
                joined = " ".join(parts)
                if cell.kind == "house":
                    # a house number is one token; spaces in a rapid read of it are model noise
                    cell.add("rapid", joined.replace(" ", ""))
                elif cell.kind == "age":
                    cell.add("rapid", re.sub(r"[^0-9]", "", joined))
                else:
                    cell.add("rapid", joined)
        # serial / epic disagreements: binarised + upscaled rapid read
        se = [(c, cell) for c, cell in todo if cell.kind in ("serial", "epic")]
        if se:
            imgs = [O.gamma(ser[c["i"]] if cell.kind == "serial" else epi[c["i"]]) for c, cell in se]
            res = self.rapid.rec(imgs, xstretch=DIGIT_STRETCH)
            for (c, cell), (t, _) in zip(se, res):
                cell.add("rapid_gamma", t)
        self._tick("reread_rapid", t0)

        # Round 2: Tesseract with a field-specific character whitelist, one stacked call per field type
        t0 = time.perf_counter()
        todo = pending()
        groups: Dict[str, List[Tuple[CardCell, List[np.ndarray]]]] = {}
        for c, cell in todo:
            if cell.kind == "serial":
                groups.setdefault(DIGITS + "|7", []).append((cell, [O.gamma(ser[c["i"]])]))
            elif cell.kind == "epic":
                groups.setdefault(EPIC_WL + "|7", []).append((cell, [O.gamma(epi[c["i"]])]))
            elif cell.kind in ("name", "rel"):
                pass  # handled word-by-word below
            elif cell.kind == "house":
                groups.setdefault(HOUSE_WL + "|6", []).append((cell, cell.crops))
            elif cell.kind == "age":
                groups.setdefault(DIGITS + "|6", []).append((cell, cell.crops))
            elif cell.kind == "gender":
                groups.setdefault(GENDER_WL + " |6", []).append((cell, cell.crops))
        for key, items in groups.items():
            wl, psm = key.rsplit("|", 1)
            flat = [cr for _, crs in items for cr in crs]
            res = O.stack_tesseract(flat, scale=3.0, psm=6, whitelist=None if wl == "NOWL" else wl.replace(" ", ""))
            k = 0
            for cell, crs in items:
                parts = []
                for _ in crs:
                    lines = res[k]
                    k += 1
                    if cell.kind in ("serial", "epic"):
                        parts.append(O.slot_text(lines)[0])
                    else:
                        parts.append(" ".join(ln["text"] for ln in lines))
                cell.add("tess_wl", " ".join(parts))
        # names: whitelisted Tesseract per WORD (a whitelist makes LSTM Tesseract drop spaces inside a line,
        # so words are read one by one and re-joined with the measured gaps)
        name_cells = [cell for _, cell in todo if cell.kind in ("name", "rel") and cell.crops]
        if name_cells:
            read_words(name_cells, lambda cell: cell.crops, tess_texts, "tess", "tess_words")
        self._tick("reread_tess", t0)

        if effort < 1:
            return
        # Round 3: variants for what is still open. A variant read only counts if its IMAGE differs from the
        # one already read (stamp suppression on an unstamped card changes nothing -> not a second read).
        t0 = time.perf_counter()
        todo = pending()
        clean_map: Dict[int, List[np.ndarray]] = {}
        for _, cell in todo:
            if cell.crops and cell.kind in ("name", "rel", "house", "age", "gender"):
                cl = [suppress_stamp(cr) for cr in cell.crops]
                if any(not np.array_equal(a_, b_) for a_, b_ in zip(cl, cell.crops)):
                    clean_map[id(cell)] = cl
        open_names = [cell for _, cell in todo if cell.kind in ("name", "rel") and cell.crops and id(cell) not in clean_map]
        if open_names:
            read_words(open_names, lambda cell: cell.crops,
                       lambda imgs: [t for t, _ in self.rapid.rec(imgs, xstretch=1.0)], "rapid", "rapid_words_x1")
            read_words(open_names, lambda cell: cell.crops,
                       lambda imgs: [O.slot_text(ls)[0] for ls in O.stack_tesseract(imgs, scale=4.0, psm=6, whitelist=NAME_WL)],
                       "tess", "tess_words_x4")
        name_cells = [cell for _, cell in todo if cell.kind in ("name", "rel") and id(cell) in clean_map]
        other_cells = [cell for _, cell in todo if cell.kind in ("house", "age", "gender") and cell.crops]
        if name_cells:
            clean_of = lambda cell: clean_map[id(cell)]
            read_words(name_cells, clean_of, rapid_texts, "rapid", "rapid_words_clean")
            read_words(name_cells, clean_of, tess_texts, "tess", "tess_words_clean")
        if other_cells:
            # gamma-darkened image (non-destructive; Otsu binarisation turned a degraded "55" into "65")
            # + stamp-free image when it differs
            variants: List[Tuple[CardCell, str, List[np.ndarray]]] = []
            for cell in other_cells:
                variants.append((cell, "gamma", [O.gamma(cr) for cr in cell.crops]))
                if id(cell) in clean_map:
                    variants.append((cell, "clean", clean_map[id(cell)]))
            flat = [cr for _, _, crs in variants for cr in crs]
            res = self.rapid.rec(flat)
            res_t = O.stack_tesseract(flat, scale=3.0, psm=6)
            k = 0
            for cell, tag, crs in variants:
                rp = " ".join(t for t, _ in res[k:k + len(crs)])
                tp = " ".join(" ".join(ln["text"] for ln in res_t[k + j]) for j in range(len(crs)))
                k += len(crs)
                if cell.kind == "age":
                    rp, tp = re.sub(r"[^0-9]", "", rp), re.sub(r"[^0-9]", "", tp)
                elif cell.kind == "house":
                    rp, tp = rp.replace(" ", ""), tp.replace(" ", "")
                cell.add(f"rapid_{tag}", rp)
                cell.add(f"tess_{tag}", tp)
        se = [(c, cell) for c, cell in todo if cell.kind in ("serial", "epic")]
        if se:
            imgs = [O.upscale(ser[c["i"]] if cell.kind == "serial" else epi[c["i"]], 3.0) for c, cell in se]
            res = self.rapid.rec(imgs, xstretch=2.0)
            for (c, cell), (t, _) in zip(se, res):
                cell.add("rapid_x3", t)
            wl_groups: Dict[str, List[Tuple[Any, Any]]] = {}
            for c, cell in se:
                wl_groups.setdefault(cell.kind, []).append((c, cell))
            for kind, items in wl_groups.items():
                src = ser if kind == "serial" else epi
                res = O.stack_tesseract([src[c["i"]] for c, _ in items], scale=4.0, psm=6, whitelist=DIGITS if kind == "serial" else EPIC_WL)
                for (c, cell), lines in zip(items, res):
                    cell.add("tess_x4", O.slot_text(lines)[0])
        self._tick("reread_variants", t0)

    def _gender_from_age_line(self, cards: List[Dict[str, Any]], det: List[np.ndarray]):
        """
        On stamped cards the DELETED overlay usually covers the word "Gender" but not the value after it.
        When the gender label was not found, read the whole "Age ... Gender ... <value>" line with both
        engines and use its last word as a gender read (both engines must still agree).
        """
        todo = []
        for c in cards:
            g = c["cells"].get("gender")
            if g is None or g.reads:
                continue
            age_line = None
            for li, ln in enumerate(c["lines"]):
                if re.match(r"^\s*A[gq][eo0]\b", ln["text"], re.IGNORECASE):
                    age_line = ln
                    break
            if age_line is None:
                continue
            h, w = det[c["i"]].shape
            y0 = max(0, int(age_line["y0"]) - 2)
            y1 = min(h, int(np.ceil(age_line["y1"])) + 3)
            band = det[c["i"]][y0:y1, :]
            if band.size:
                todo.append((c, g, band, age_line["text"]))
        if not todo:
            return
        res = self.rapid.rec([b for _, _, b, _ in todo], xstretch=1.0)
        last_word = re.compile(r"(Third\s*Gender|[A-Za-z]{3,8})\W*$")
        for (c, g, band, ttxt), (rtxt, _) in zip(todo, res):
            mt = last_word.search(ttxt)
            t_last = gender_class(mt.group(1)) if mt else ""
            mr = last_word.search(rtxt)
            r_last = gender_class(mr.group(1)) if mr else ""
            g.add("tess_ageline", t_last)
            g.add("rapid_ageline", r_last)
            g.forced = True
            g.reason = ""

    @staticmethod
    def _looks_deleted(c: Dict[str, Any]) -> bool:
        return any(v in DELETION_CODES for _, v in c.get("badge_reads", []))

    def _finish_card(self, c, crop: CardCropResult, meta, page_no, page_type, crop_saver) -> Dict[str, Any]:
        serial, epic, cells = c["serial"], c["epic"], c["cells"]
        for cell in (serial, epic, *cells.values()):
            cell.finalize()

        # ---- status --------------------------------------------------------------------------
        b_reads = c.get("badge_reads", [])
        codes = [v for _, v in b_reads]
        stamp = c.get("stamp", 0)
        status, status_ok, status_reason, del_code = "Active", True, "", ""
        if page_type == "DELETIONS":
            status = "Deleted"
        elif b_reads:
            if codes[0] == codes[1] and codes[0] in DELETION_CODES:
                status, del_code = "Deleted", codes[0]
            elif codes[0] == codes[1]:
                status = "Active"
            else:
                del_votes = sum(1 for v in codes if v in DELETION_CODES) + (1 if stamp >= stamp_min() else 0)
                if del_votes >= 2:
                    status = "Deleted"
                    del_code = next((v for v in codes if v in DELETION_CODES), "")
                elif del_votes == 0:
                    status = "Active"
                else:
                    status, status_ok = ("Deleted" if any(v in DELETION_CODES for v in codes) else "Active"), False
                    status_reason = f"Deletion badge unclear (reads={codes}, stamp={stamp})"
        elif stamp >= stamp_min():
            status_ok = False
            status_reason = f"Stamp-like strokes without a deletion badge (stamp={stamp})"

        readable_core = sum(1 for cell in (serial, epic, cells["name"]) if cell.value)
        card = {
            "page": page_no,
            "card_index": meta["card_index"],
            "card_id": meta["card_id"],
            "bbox": list(meta["bbox"]),
            "page_type": page_type,
            "values": {"Status": status},
            "relation_type": c.get("rel_type", ""),
            "deletion_code": del_code,
            "badge_reads": b_reads,
            "stamp_score": stamp,
            "cells": {
                "serial": serial.to_dict(), "epic": epic.to_dict(),
                **{k: v.to_dict() for k, v in cells.items()},
            },
            "unresolved": {} if status_ok else {"Status": status_reason},
            "unreadable": readable_core == 0,
            "ocr_lines": [ln["text"] for ln in c["lines"]],
        }
        # trained field reader: a veto on confirmed Serial/Age/Gender/House values (never sets a value)
        from src.engine import fieldnet as FN

        FN.attach(card, {"serial": [c.get("ser_img")], "age": cells["age"].crops, "gender": cells["gender"].crops,
                         "house": cells["house"].crops})
        derive_row(card)
        if crop_saver is not None:
            card["crop_path"] = crop_saver(card, crop.full_image)
        return card
