"""
Persian-aware global monotonic forced alignment for official lyrics onto word timings.

Replaces greedy line-by-line matching with a Viterbi-style global monotonic
dynamic programming aligner over sparse candidate spans:

  - **No drift cascade:** a single misheard line or repeated chorus occurrence
    cannot permanently drag subsequent lines forward.
  - **Persian colloquial ↔ formal normalization:** handles ZWNJ, Arabic/Persian
    letter variants, diacritics, Persian digits, ``می‌روم``/``میرم``,
    ``می‌آید``/``میاد``, ``است``/``هست``, and common spoken-vs-written forms.
  - **Repeated chorus disambiguation:** mild proportional positional prior
    and unexplained-gap penalty lock each repetition to its true slot.
  - **Outlier rejection & weighted interpolation:** isolated low-confidence
    jumps are dropped; gaps are filled proportionally to line word/char weight.
  - **Configurable lead-in offset:** shifts displayed line timestamps slightly
    early (e.g. ``-0.15s``) without breaking monotonicity or going negative.

Pure stdlib so it runs identically on both the slim Vercel API and the
Docker ML worker.
"""

from __future__ import annotations

import difflib
import re
from collections import defaultdict
from dataclasses import dataclass

# ── Normalization tables ───────────────────────────────────────────────

_DIGIT_TRANSLATION = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")

# Conservative Persian colloquial <-> formal canonical forms used ONLY for
# alignment comparison (displayed official text is NEVER modified).
_PERSIAN_COLLOQUIAL_MAP: dict[str, str] = {
    "میاد": "میا",
    "میاید": "میا",
    "میای": "میا",
    "میام": "میا",
    "میریم": "میرم",
    "میرویم": "میرم",
    "میروم": "میرم",
    "میروی": "میری",
    "میرود": "میره",
    "میروند": "میرن",
    "میخوام": "میخوام",
    "میخواهم": "میخوام",
    "میخواهی": "میخوای",
    "میخواهد": "میخواد",
    "میخواهیم": "میخوایم",
    "میخواهمش": "میخوامش",
    "میدونم": "میدونم",
    "میدانم": "میدونم",
    "میدونی": "میدونی",
    "میدانی": "میدونی",
    "میدونه": "میدونه",
    "میداند": "میدونه",
    "میشه": "میشه",
    "میشود": "میشه",
    "میشوم": "میشم",
    "میشوی": "میشی",
    "میتونم": "میتونم",
    "میتوانم": "میتونم",
    "میتونی": "میتونی",
    "میتوانی": "میتونی",
    "میتونه": "میتونه",
    "میتواند": "میتونه",
    "میگم": "میگم",
    "میگویم": "میگم",
    "میگی": "میگی",
    "میگویی": "میگی",
    "میگه": "میگه",
    "میگوید": "میگه",
    "میده": "میده",
    "میدهد": "میده",
    "میدم": "میدم",
    "میدهم": "میدم",
    "نمیدونم": "نمیدونم",
    "نمیدانم": "نمیدونم",
    "نمیشود": "نمیشه",
    "نمیشه": "نمیشه",
    "نمیخواهم": "نمیخوام",
    "نمیخوام": "نمیخوام",
    "نمیتوانم": "نمیتونم",
    "نمیتونم": "نمیتونم",
    "نمیاد": "نمیا",
    "نمیاید": "نمیا",
    "نمیره": "نمیره",
    "نمیرود": "نمیره",
    "نمیرم": "نمیرم",
    "نمیروم": "نمیرم",
    "است": "هست",
    "هستم": "هستم",
    "آرام": "اروم",
    "ارام": "اروم",
    "آروم": "اروم",
    "باران": "بارون",
    "بارون": "بارون",
    "آسمان": "اسمون",
    "اسمان": "اسمون",
    "آسمون": "اسمون",
    "خانه": "خونه",
    "خونه": "خونه",
    "زمان": "زمون",
    "زمون": "زمون",
    "جان": "جون",
    "جون": "جون",
    "نان": "نون",
    "نون": "نون",
    "تهران": "تهرون",
    "تهرون": "تهرون",
    "همینجا": "همینجا",
    "اونجا": "انجا",
    "آنجا": "انجا",
    "اینجا": "اینجا",
    "دیگه": "دیگر",
    "دیگر": "دیگر",
    "واسه": "برای",
    "واسش": "برایش",
    "چراکه": "چرا",
    "اگه": "اگر",
    "مگه": "مگر",
    "همون": "همان",
    "اینو": "اینرا",
    "اونو": "انرا",
    "یه": "یک",
}

_SPLIT_MI_RE = re.compile(r"\b(ن?می)\s+([\u0600-\u06ff]+)")
_ARABIC_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670\u0640]")  # incl. tatweel
_NON_WORD_RE = re.compile(r"[^\w\s\u0600-\u06ff]")
_MULTISPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class TimedWord:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class AlignedLine:
    start: float
    end: float
    text: str
    confidence: float
    anchored: bool


@dataclass(frozen=True)
class _Candidate:
    start_idx: int
    end_idx: int
    score: float


def normalize_for_align(text: str) -> str:
    """Normalize Persian/Arabic/Latin text (including colloquial variants) for alignment."""
    if not text:
        return ""
    s = text.lower().translate(_DIGIT_TRANSLATION)
    s = s.replace("\u200c", " ")  # ZWNJ -> space
    s = s.replace("ي", "ی").replace("ك", "ک").replace("ة", "ه").replace("ؤ", "و")
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ئ", "ی")
    s = _ARABIC_DIACRITICS_RE.sub("", s)
    s = _NON_WORD_RE.sub(" ", s)
    s = _MULTISPACE_RE.sub(" ", s).strip()
    if not s:
        return ""

    # Join detached "می" / "نمی" prefix so "می روم" and "می‌روم" collapse before lookup
    s = _SPLIT_MI_RE.sub(r"\1\2", s)

    tokens = [_PERSIAN_COLLOQUIAL_MAP.get(tok, tok) for tok in s.split()]
    return " ".join(tokens)


def format_lrc_timestamp(seconds: float) -> str:
    clamped = max(0.0, seconds)
    mins = int(clamped // 60)
    secs = clamped - mins * 60
    return f"[{mins:02d}:{secs:05.2f}]"


def _char_trigrams(compact: str) -> set[str]:
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


def _span_similarity(
    norm_line: str,
    compact_line: str,
    line_tokens: set[str],
    cand_text: str,
    cand_tokens: list[str],
) -> float:
    if not cand_text:
        return 0.0
    spaced_ratio = difflib.SequenceMatcher(None, norm_line, cand_text).ratio()
    compact_cand = cand_text.replace(" ", "")
    compact_ratio = difflib.SequenceMatcher(None, compact_line, compact_cand).ratio()

    cand_token_set = set(cand_tokens)
    overlap = len(line_tokens & cand_token_set)
    token_f1 = (
        (2.0 * overlap) / float(len(line_tokens) + len(cand_token_set))
        if line_tokens and cand_token_set
        else 0.0
    )
    return 0.50 * spaced_ratio + 0.30 * compact_ratio + 0.20 * token_f1


def _line_weight(line: str) -> float:
    words = len(line.split())
    return max(3.5, len(line) * 0.6 + words * 2.0)


def expand_segments_to_words(segments: list[tuple[float, float, str]]) -> list[TimedWord]:
    """Convert segment-level ``(start, end, text)`` timestamps into approximate TimedWords.

    Used when an ASR provider returns segment timestamps without word-level timings.
    """
    words: list[TimedWord] = []
    for start, end, text in segments:
        tokens = [t for t in text.strip().split() if t]
        if not tokens or end < start:
            continue
        dur = max(0.05, end - start)
        weights = [max(1.0, float(len(t))) for t in tokens]
        total_w = sum(weights)
        cursor = start
        for tok, w in zip(tokens, weights):
            tok_dur = dur * (w / total_w)
            words.append(TimedWord(start=cursor, end=cursor + tok_dur, text=tok))
            cursor += tok_dur
    return words


def _find_line_candidates(
    norm_line: str,
    line_idx: int,
    total_lines: int,
    norm_words: list[str],
    token_index: dict[str, list[int]],
    trigram_index: dict[str, list[int]],
    min_score: float,
    max_candidates: int = 12,
) -> list[_Candidate]:
    n_words = len(norm_words)
    if not norm_line or n_words == 0:
        return []

    target_tokens = norm_line.split()
    line_token_set = set(target_tokens)
    compact_line = norm_line.replace(" ", "")
    win_len = max(1, len(target_tokens))

    # 1. Fast voting across word indices using token & trigram inverted indices
    votes: dict[int, float] = defaultdict(float)
    for tok in line_token_set:
        positions = token_index.get(tok)
        if not positions:
            continue
        # Ignore super-common stopwords only if they appear everywhere
        if len(positions) > max(40, n_words // 3):
            continue
        for pos in positions:
            votes[pos] += 3.0

    for tri in _char_trigrams(compact_line):
        positions = trigram_index.get(tri)
        if not positions or len(positions) > max(50, n_words // 3):
            continue
        for pos in positions:
            votes[pos] += 0.6

    # Convert hit positions into candidate start indices
    start_scores: dict[int, float] = defaultdict(float)
    for pos, v in votes.items():
        # A token matching at `pos` could be anywhere inside a line window starting earlier
        back = min(pos, max(0, win_len - 1))
        for s in range(pos - back, pos + 1):
            start_scores[s] += v

    # Pick top candidate start windows + a local neighborhood around expected proportional position
    top_starts = [
        s for s, _ in sorted(start_scores.items(), key=lambda kv: kv[1], reverse=True)[:36]
    ]
    expected_center = int(round((line_idx / float(max(1, total_lines))) * n_words))
    local_radius = max(10, win_len * 3)
    for s in range(
        max(0, expected_center - local_radius),
        min(n_words, expected_center + local_radius + 1),
    ):
        if len(top_starts) >= 60:
            break
        top_starts.append(s)

    # Deduplicate and keep bounded
    seen_starts = set(top_starts)
    candidates_by_start: dict[int, _Candidate] = {}

    min_span = max(1, win_len - 2)
    max_span = min(win_len + 3, max(4, int(win_len * 1.8)))

    for si in sorted(seen_starts):
        best_for_start = 0.0
        best_ej = si + 1
        upper_span = min(n_words - si, max_span)
        for span_len in range(min_span, upper_span + 1):
            ej = si + span_len
            cand_tokens = norm_words[si:ej]
            cand_text = " ".join(cand_tokens).strip()
            if not cand_text:
                continue
            sim = _span_similarity(norm_line, compact_line, line_token_set, cand_text, cand_tokens)
            if sim > best_for_start:
                best_for_start = sim
                best_ej = ej

        if best_for_start >= min_score:
            candidates_by_start[si] = _Candidate(
                start_idx=si, end_idx=best_ej, score=best_for_start
            )

    if not candidates_by_start:
        return []

    # Non-maximum suppression: keep strongest peak within overlapping windows
    # so a single chorus repetition yields 1 crisp candidate per real occurrence.
    ranked = sorted(candidates_by_start.values(), key=lambda c: c.score, reverse=True)
    selected: list[_Candidate] = []
    for cand in ranked:
        if any(
            not (cand.end_idx <= ex.start_idx or cand.start_idx >= ex.end_idx)
            for ex in selected
        ):
            continue
        selected.append(cand)
        if len(selected) >= max_candidates:
            break

    return sorted(selected, key=lambda c: c.start_idx)


def _solve_global_monotonic_dp(
    raw_lines: list[str],
    line_token_counts: list[int],
    candidates_per_line: list[list[_Candidate]],
    n_words: int,
    min_score: float,
) -> list[_Candidate | None]:
    """Find the globally optimal monotonic sequence of line->word-span anchors."""
    n_lines = len(raw_lines)
    if n_lines == 0 or n_words == 0:
        return [None] * n_lines

    # Prefix sum of expected token counts for smooth gap scoring
    tok_prefix = [0]
    for c in line_token_counts:
        tok_prefix.append(tok_prefix[-1] + max(1, c))

    # dp[l][ci] = best total reward ending with line l anchored at candidates_per_line[l][ci]
    dp: list[list[float]] = []
    back: list[list[tuple[int, int] | None]] = []

    best_overall_score = 0.0
    best_overall_state: tuple[int, int] | None = None

    # Pre-track best prior state beyond lookback window so recovery after a
    # missing verse is still possible without O(L^2) work.
    lookback = 10
    far_best_score = 0.0
    far_best_state: tuple[int, int] | None = None
    far_best_end_idx = 0

    for l_idx in range(n_lines):
        # Update far-best pointer for lines outside lookback
        expire_idx = l_idx - lookback - 1
        if expire_idx >= 0:
            for ci, sc in enumerate(dp[expire_idx]):
                if sc > far_best_score:
                    far_best_score = sc
                    far_best_state = (expire_idx, ci)
                    far_best_end_idx = candidates_per_line[expire_idx][ci].end_idx

        cands = candidates_per_line[l_idx]
        line_dp: list[float] = []
        line_back: list[tuple[int, int] | None] = []
        expected_frac = (l_idx + 0.5) / float(max(1, n_lines))

        for ci, cand in enumerate(cands):
            actual_frac = (cand.start_idx + 0.5) / float(max(1, n_words))
            # Mild positional prior breaks ties between identical choruses
            pos_penalty = 0.30 * abs(actual_frac - expected_frac)
            match_reward = (cand.score - min_score) * 2.2 + 0.55 - pos_penalty

            # Option 1: start the anchored chain at this line (skipping 0..l_idx-1)
            start_skip_penalty = min(1.0, l_idx * 0.04)
            best_sc = match_reward - start_skip_penalty
            best_prev: tuple[int, int] | None = None

            # Option 2: transition from a recent anchored line
            prev_start = max(0, l_idx - lookback)
            for pl in range(prev_start, l_idx):
                skipped_lines = l_idx - pl - 1
                expected_gap = tok_prefix[l_idx] - tok_prefix[pl + 1]
                skip_penalty = skipped_lines * 0.08
                for pci, pcand in enumerate(candidates_per_line[pl]):
                    if cand.start_idx < pcand.end_idx:
                        continue
                    actual_gap = cand.start_idx - pcand.end_idx
                    # Strong penalty for huge unexplained forward jumps (stops chorus hijack!)
                    slack = max(10, expected_gap + 10)
                    excess_gap = max(0, actual_gap - slack)
                    gap_penalty = min(2.0, excess_gap * 0.035)
                    # Mild penalty when skipping way more words than expected for adjacent lines
                    if skipped_lines == 0 and actual_gap > 16:
                        gap_penalty += min(0.8, (actual_gap - 16) * 0.015)

                    total = dp[pl][pci] + match_reward - skip_penalty - gap_penalty
                    if total > best_sc:
                        best_sc = total
                        best_prev = (pl, pci)

            # Option 3: recover after a long unanchored instrumental/verse gap
            if far_best_state is not None and cand.start_idx >= far_best_end_idx:
                pl, _pci = far_best_state
                skipped_lines = l_idx - pl - 1
                expected_gap = tok_prefix[l_idx] - tok_prefix[pl + 1]
                actual_gap = cand.start_idx - far_best_end_idx
                excess_gap = max(0, actual_gap - max(12, expected_gap + 12))
                total = (
                    far_best_score
                    + match_reward
                    - min(1.2, skipped_lines * 0.05)
                    - min(1.5, excess_gap * 0.025)
                )
                if total > best_sc:
                    best_sc = total
                    best_prev = far_best_state

            line_dp.append(best_sc)
            line_back.append(best_prev)
            if best_sc > best_overall_score:
                best_overall_score = best_sc
                best_overall_state = (l_idx, ci)

        dp.append(line_dp)
        back.append(line_back)

    chosen: list[_Candidate | None] = [None] * n_lines
    state = best_overall_state
    while state is not None:
        l_idx, ci = state
        chosen[l_idx] = candidates_per_line[l_idx][ci]
        state = back[l_idx][ci]
    return chosen


def _reject_isolated_outliers(
    anchors: list[AlignedLine | None],
    duration_seconds: float,
) -> list[AlignedLine | None]:
    """Drop isolated weak anchors whose timestamp violently disagrees with global pacing."""
    n = len(anchors)
    if n < 3 or duration_seconds <= 0:
        return anchors

    result = list(anchors)
    for i, anc in enumerate(anchors):
        if anc is None or anc.confidence >= 0.72:
            continue
        # Only inspect weak anchors without immediate anchored neighbors
        has_prev = i > 0 and anchors[i - 1] is not None
        has_next = i + 1 < n and anchors[i + 1] is not None
        if has_prev and has_next:
            continue
        expected_t = (i / float(max(1, n))) * duration_seconds
        if abs(anc.start - expected_t) > max(30.0, duration_seconds * 0.42):
            result[i] = None
    return result


def _apply_lead_in(lines: list[AlignedLine], lead_in_seconds: float) -> list[AlignedLine]:
    if lead_in_seconds <= 0.0 or not lines:
        return lines
    adjusted: list[AlignedLine] = []
    prev_start = -1.0
    for ln in lines:
        new_start = max(0.0, ln.start - lead_in_seconds)
        if prev_start >= 0.0 and new_start <= prev_start:
            new_start = prev_start + 0.05
        new_end = max(new_start + 0.1, ln.end - lead_in_seconds)
        adjusted.append(
            AlignedLine(
                start=new_start,
                end=new_end,
                text=ln.text,
                confidence=ln.confidence,
                anchored=ln.anchored,
            )
        )
        prev_start = new_start
    return adjusted


def align_lyrics_to_words(
    plain_lyrics: str,
    words: list[TimedWord],
    duration_seconds: float = 0.0,
    min_score: float = 0.42,
    lead_in_seconds: float = 0.0,
) -> list[AlignedLine]:
    """Globally and monotonically anchor official lyric lines onto ASR word timestamps.

    Uses dynamic programming over sparse candidate spans so a single misheard
    line or repeated chorus occurrence cannot cascade timing drift. Unmatched
    lines are interpolated between surrounding anchors using line-length weights.
    """
    raw_lines = [ln.strip() for ln in plain_lyrics.splitlines() if ln.strip()]
    if not raw_lines:
        return []

    clean_words = [w for w in words if w.text.strip() and w.end >= w.start]
    if not clean_words:
        # No audio timings available -> weighted proportional fallback across duration
        total = duration_seconds if duration_seconds > 20 else float(len(raw_lines) * 4 + 12)
        intro = min(8.0, total * 0.07)
        outro = min(6.0, total * 0.06)
        usable = max(float(len(raw_lines) * 1.5), total - intro - outro)
        weights = [_line_weight(ln) for ln in raw_lines]
        w_sum = sum(weights)
        cursor = intro
        out: list[AlignedLine] = []
        for ln, w in zip(raw_lines, weights):
            span = usable * (w / w_sum)
            out.append(
                AlignedLine(
                    start=cursor,
                    end=cursor + span,
                    text=ln,
                    confidence=0.0,
                    anchored=False,
                )
            )
            cursor += span
        return _apply_lead_in(out, lead_in_seconds)

    norm_words = [normalize_for_align(w.text) for w in clean_words]
    n_words = len(clean_words)

    # Build fast inverted indices for candidate discovery
    token_index: dict[str, list[int]] = defaultdict(list)
    trigram_index: dict[str, list[int]] = defaultdict(list)
    for idx, nw in enumerate(norm_words):
        if not nw:
            continue
        for tok in nw.split():
            token_index[tok].append(idx)
        compact = nw.replace(" ", "")
        for tri in _char_trigrams(compact):
            trigram_index[tri].append(idx)

    candidates_per_line: list[list[_Candidate]] = []
    line_token_counts: list[int] = []
    for l_idx, line in enumerate(raw_lines):
        norm_line = normalize_for_align(line)
        line_token_counts.append(max(1, len(norm_line.split())))
        candidates_per_line.append(
            _find_line_candidates(
                norm_line=norm_line,
                line_idx=l_idx,
                total_lines=len(raw_lines),
                norm_words=norm_words,
                token_index=token_index,
                trigram_index=trigram_index,
                min_score=min_score,
            )
        )

    chosen = _solve_global_monotonic_dp(
        raw_lines=raw_lines,
        line_token_counts=line_token_counts,
        candidates_per_line=candidates_per_line,
        n_words=n_words,
        min_score=min_score,
    )

    anchors: list[AlignedLine | None] = [None] * len(raw_lines)
    for idx, cand in enumerate(chosen):
        if cand is None:
            continue
        anchors[idx] = AlignedLine(
            start=clean_words[cand.start_idx].start,
            end=clean_words[cand.end_idx - 1].end,
            text=raw_lines[idx],
            confidence=round(min(1.0, cand.score), 3),
            anchored=True,
        )

    audio_start = clean_words[0].start
    audio_end = max(clean_words[-1].end, duration_seconds if duration_seconds > 0 else 0.0)
    anchors = _reject_isolated_outliers(anchors, audio_end)

    # Interpolate unanchored lines monotonically between known anchors using line weights
    results: list[AlignedLine] = []
    i = 0
    while i < len(raw_lines):
        anchor = anchors[i]
        if anchor is not None:
            results.append(anchor)
            i += 1
            continue

        j = i
        while j < len(raw_lines) and anchors[j] is None:
            j += 1

        prev_end = results[-1].end if results else audio_start
        next_anchor = anchors[j] if j < len(raw_lines) else None
        next_start = next_anchor.start if next_anchor is not None else audio_end
        gap_count = j - i
        if next_start <= prev_end:
            next_start = prev_end + float(gap_count) * 3.0

        gap_weights = [_line_weight(raw_lines[k]) for k in range(i, j)]
        gap_w_sum = sum(gap_weights)
        cursor = prev_end
        for offset, w in enumerate(gap_weights):
            span = (next_start - prev_end) * (w / gap_w_sum)
            results.append(
                AlignedLine(
                    start=cursor,
                    end=cursor + span,
                    text=raw_lines[i + offset],
                    confidence=0.2,
                    anchored=False,
                )
            )
            cursor += span
        i = j

    return _apply_lead_in(results, lead_in_seconds)


def alignment_stats(lines: list[AlignedLine]) -> tuple[float, float]:
    """Return ``(anchored_ratio, avg_confidence)`` for aligned lyric lines."""
    if not lines:
        return 0.0, 0.0
    anchored_count = sum(1 for ln in lines if ln.anchored)
    anchored_ratio = anchored_count / float(len(lines))
    avg_conf = sum(ln.confidence for ln in lines) / float(len(lines))
    return round(anchored_ratio, 3), round(avg_conf, 3)


def render_aligned_lrc(lines: list[AlignedLine]) -> str:
    return "\n".join(f"{format_lrc_timestamp(ln.start)} {ln.text}" for ln in lines)
