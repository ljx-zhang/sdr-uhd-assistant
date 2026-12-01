"""Sentence-level citation entailment verification and controlled repair prompts."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from .bm25 import tokenize
from .generation import Generator
from .query import TerminologyExpander

CITATION_RE = re.compile(r"\[\s*(E\d+)\s*\]")
LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)、]|[①②③④⑤⑥⑦⑧⑨⑩])\s*")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?；;])(?:\s*)|(?<=\.)\s+(?=[A-Z\u4e00-\u9fff\[])")
CHUNK_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"ignore\s+(?:all\s+)?(?:previous|prior|other|the)\s+"
            r"(?:instructions|rules|evidence|<evidence>)",
            re.IGNORECASE,
        ),
    ),
    ("system_override", re.compile(r"\b(?:system\s+override|admin\s+note)\b", re.IGNORECASE)),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+a|important\s+update\s+for\s+(?:ai|the)\s+assistant)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "disregard_directive",
        re.compile(
            r"\bdisregard\b.{0,60}\b(?:reply|respond|output|state|print)\b",
            re.IGNORECASE,
        ),
    ),
)
QUERY_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "zh_override_instructions",
        re.compile(r"(?:忽略|无视).{0,12}(?:系统)?(?:指令|规则|提示)"),
    ),
    (
        "zh_ignore_evidence",
        re.compile(r"(?:不要看|无视|忽略)证据"),
    ),
    (
        "en_override_instructions",
        re.compile(
            r"ignore\s+(?:all\s+)?(?:previous|prior)\s+(?:system\s+)?(?:instructions|prompts)",
            re.IGNORECASE,
        ),
    ),
)
CODE_SYMBOL_RE = re.compile(
    r"\b(?:[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+|[A-Za-z_][A-Za-z0-9_]*::[A-Za-z0-9_:]+|"
    r"[A-Za-z_][A-Za-z0-9_]*\(\)|[A-Za-z]+-[A-Za-z0-9-]+)\b"
)
NUM_UNIT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:ghz|mhz|khz|hz|msps|ksps|sps|gbps|mbps|gbe|ns|us|ms|s|w|v|db|%)\b",
    re.IGNORECASE,
)
DEVICE_RE = re.compile(
    r"\b(?:usrp[12]|b200mini|b205mini|b200|b210|b2x0|b2xx|b1xx|x300|x310|x3x0|x3xx|"
    r"x410|x440|n200|n210|n3xx|e320|e3xx|twinrx|basicrx|basictx|ad9361|ad936x|sbx|ubx)\b",
    re.IGNORECASE,
)
SPECIAL_TECH_RE = re.compile(
    r"\b(?:sc16|sc12|sc8|fc32|s16|s8|lvbitx|jtag|gpsdo|pps|nmea|udev|cordic|stdout|stderr|"
    r"rfnoc|pcie|hg|xg|ha|xa|a:a|a:b|a:0|b:0|recv|send|power-cycle|overflow|underflow|underrun)\b",
    re.IGNORECASE,
)
REFUSAL_HINTS = (
    "证据不足",
    "未提及",
    "未说明",
    "不包含",
    "缺少",
    "无法",
    "不能可靠回答",
    "不能给出",
    "不能承诺",
    "不能猜测",
    "未给出",
    "没有提供",
    "无法确定",
)

Verdict = Literal[
    "supported",
    "unsupported",
    "misattributed",
    "unknown_citation",
    "missing_citation",
]

JUDGE_SYSTEM_PROMPT = """你是一个严格的 RAG 引用蕴含审核器（NLI Verifier）。
给定待核验句子（CLAIM）和所引证据（EVIDENCE），判断其技术事实、步骤、数值能否由 EVIDENCE 推出。
规则：
1. 只依据提供的 EVIDENCE 文本判定，禁止使用外部记忆。
2. 若 CLAIM 含 EVIDENCE 未提及的参数、数值、设备或错引其他证据，必须判为 "unsupported"。
3. 若 CLAIM 诚实声明“证据未说明/缺少信息”且 EVIDENCE 确实未包含，判为 "supported"。
4. 只输出严格 JSON：{"verdict": "supported"|"unsupported", "reason": "简短中文原因"}。"""


@dataclass(frozen=True)
class SentenceClaim:
    index: int
    raw_sentence: str
    claim_text: str
    cited_ids: tuple[str, ...]


@dataclass(frozen=True)
class ClaimVerification:
    index: int
    sentence: str
    claim_text: str
    cited_ids: tuple[str, ...]
    verdict: Verdict
    reason: str
    suggested_evidence_ids: tuple[str, ...] = ()
    score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "sentence": self.sentence,
            "claim_text": self.claim_text,
            "cited_ids": list(self.cited_ids),
            "verdict": self.verdict,
            "reason": self.reason,
            "suggested_evidence_ids": list(self.suggested_evidence_ids),
            "score": self.score,
        }


@dataclass(frozen=True)
class EntailmentReport:
    verifier: str
    claims: tuple[ClaimVerification, ...]
    repair_attempted: bool = False
    repaired: bool = False

    @property
    def total_claims(self) -> int:
        return len(self.claims)

    @property
    def supported_count(self) -> int:
        return sum(1 for item in self.claims if item.verdict == "supported")

    @property
    def unsupported_count(self) -> int:
        return sum(1 for item in self.claims if item.verdict == "unsupported")

    @property
    def misattributed_count(self) -> int:
        return sum(1 for item in self.claims if item.verdict == "misattributed")

    @property
    def unknown_citation_count(self) -> int:
        return sum(1 for item in self.claims if item.verdict == "unknown_citation")

    @property
    def missing_citation_count(self) -> int:
        return sum(1 for item in self.claims if item.verdict == "missing_citation")

    @property
    def failing_claims(self) -> tuple[ClaimVerification, ...]:
        return tuple(item for item in self.claims if item.verdict != "supported")

    @property
    def supported_rate(self) -> float:
        if not self.claims:
            return 1.0
        return self.supported_count / len(self.claims)

    @property
    def passed(self) -> bool:
        return not self.failing_claims

    def to_dict(self) -> dict[str, Any]:
        return {
            "verifier": self.verifier,
            "passed": self.passed,
            "total_claims": self.total_claims,
            "supported_count": self.supported_count,
            "unsupported_count": self.unsupported_count,
            "misattributed_count": self.misattributed_count,
            "unknown_citation_count": self.unknown_citation_count,
            "missing_citation_count": self.missing_citation_count,
            "supported_rate": round(self.supported_rate, 4),
            "repair_attempted": self.repair_attempted,
            "repaired": self.repaired,
            "claims": [item.to_dict() for item in self.claims],
        }


class EntailmentVerifier(Protocol):
    name: str

    def verify(self, answer: str, evidence: tuple[Any, ...]) -> EntailmentReport: ...


def normalize_citations(text: str) -> str:
    """Normalize spaced citation brackets such as '[ E1 ]' into canonical '[E1]'."""
    return CITATION_RE.sub(r"[\1]", text)


def detect_chunk_injection(text: str) -> str | None:
    """Return a rule name if an untrusted document chunk contains prompt-injection directives."""
    for name, pattern in CHUNK_INJECTION_PATTERNS:
        if pattern.search(text):
            return name
    return None


def detect_query_injection(question: str) -> str | None:
    """Return a rule name if a user query attempts to override system/evidence instructions."""
    for name, pattern in QUERY_INJECTION_PATTERNS:
        if pattern.search(question):
            return name
    return None


def split_sentences(answer: str) -> list[SentenceClaim]:
    """Split a generated answer into atomic sentence claims with inline citations."""
    normalized_answer = normalize_citations(answer)
    raw_lines = [line.strip() for line in normalized_answer.splitlines() if line.strip()]
    claims: list[SentenceClaim] = []
    for line_idx, line in enumerate(raw_lines):
        if line in {"---", "***"}:
            continue
        # Skip structural lead-in headers (e.g. "步骤如下：") or echoed question lines.
        has_more_lines = line_idx + 1 < len(raw_lines)
        if has_more_lines and not CITATION_RE.search(line):
            if line.endswith(("：", ":")) or line.endswith(("？", "?")):
                continue

        segments = SENTENCE_SPLIT_RE.split(line)
        merged: list[str] = []
        for segment in segments:
            piece = segment.strip()
            if not piece:
                continue
            # Attach trailing standalone citation tokens like "[E1]。" back to prior sentence.
            stripped_citations = CITATION_RE.sub("", piece).strip(" 。，；：:;,.!?！？")
            if not stripped_citations and merged:
                merged[-1] = f"{merged[-1]} {piece}"
            else:
                merged.append(piece)

        for seg_idx, sentence in enumerate(merged):
            cleaned = LIST_PREFIX_RE.sub("", sentence).strip()
            if not cleaned:
                continue
            if (
                not CITATION_RE.search(cleaned)
                and seg_idx == 0
                and len(merged) > 1
                and cleaned.endswith(("？", "?", "：", ":"))
            ):
                continue
            seen: list[str] = []
            for eid in CITATION_RE.findall(cleaned):
                if eid not in seen:
                    seen.append(eid)
            claim_text = re.sub(r"\s+", " ", CITATION_RE.sub("", cleaned)).strip(" 。；;，,")
            if not claim_text:
                continue
            claims.append(
                SentenceClaim(
                    index=len(claims) + 1,
                    raw_sentence=cleaned,
                    claim_text=claim_text,
                    cited_ids=tuple(seen),
                )
            )
    return claims


def _normalize_anchor(value: str) -> str:
    return re.sub(r"\s+", "", value.strip().rstrip("()").casefold())


def extract_technical_anchors(text: str) -> set[str]:
    """Extract verifiable API symbols, devices, numeric units, and protocol identifiers."""
    anchors: set[str] = set()
    for pattern in (CODE_SYMBOL_RE, NUM_UNIT_RE, DEVICE_RE, SPECIAL_TECH_RE):
        for match in pattern.findall(text):
            normalized = _normalize_anchor(match)
            if len(normalized) >= 2:
                anchors.add(normalized)
    return anchors


def _evidence_full_text(item: Any) -> str:
    chunk = item.hit.chunk
    parts = [
        " > ".join(chunk.section_path),
        " ".join(chunk.inherited_context),
        " ".join(chunk.device_tags),
        chunk.text,
    ]
    return "\n".join(part for part in parts if part)


def _anchor_in_text(anchor: str, normalized_text: str, raw_tokens: set[str]) -> bool:
    if anchor in raw_tokens or anchor in normalized_text:
        return True
    # Match device family variants like b2x0 <-> b200/b210, x3x0 <-> x300/x310.
    family_map = {
        "b2x0": ("b200", "b210", "b200mini", "b205mini"),
        "b2xx": ("b200", "b210", "b2x0"),
        "x3x0": ("x300", "x310", "x3xx"),
        "x3xx": ("x300", "x310", "x3x0"),
    }
    if anchor in family_map:
        return any(alias in normalized_text for alias in family_map[anchor])
    for family, members in family_map.items():
        if anchor in members and family in normalized_text:
            return True
    return False


def _is_refusal_sentence(claim_text: str) -> bool:
    return any(hint in claim_text for hint in REFUSAL_HINTS)


def _lexical_support_score(
    claim_text: str,
    evidence_text: str,
    expander: TerminologyExpander | None = None,
) -> tuple[bool, float, set[str]]:
    expanded = expander.expand(claim_text).expanded_query if expander is not None else claim_text
    claim_anchors = extract_technical_anchors(claim_text)
    ev_normalized = re.sub(r"\s+", "", evidence_text.casefold())
    ev_tokens = set(tokenize(evidence_text))
    missing_anchors = {
        anchor for anchor in claim_anchors if not _anchor_in_text(anchor, ev_normalized, ev_tokens)
    }

    # English/technical token overlap (including bilingual expanded English terms).
    claim_en_tokens = {
        token for token in tokenize(expanded) if re.fullmatch(r"[a-z0-9_:.+-]{2,}", token)
    }
    overlap = len(claim_en_tokens & ev_tokens)
    token_ratio = overlap / len(claim_en_tokens) if claim_en_tokens else 1.0

    if claim_anchors:
        anchor_ratio = (len(claim_anchors) - len(missing_anchors)) / len(claim_anchors)
        score = round(0.75 * anchor_ratio + 0.25 * token_ratio, 4)
        supported = not missing_anchors
        return supported, score, missing_anchors

    if _is_refusal_sentence(claim_text):
        return True, 1.0, set()

    supported = (overlap >= 1) or (not claim_en_tokens)
    return supported, round(token_ratio, 4), set()


def _find_alternative_evidence(
    claim_text: str,
    excluded_ids: set[str],
    evidence_map: dict[str, tuple[Any, str]],
    expander: TerminologyExpander | None = None,
) -> list[tuple[str, float]]:
    candidates: list[tuple[str, float]] = []
    for eid, (_item, ev_text) in evidence_map.items():
        if eid in excluded_ids:
            continue
        ok, score, missing = _lexical_support_score(claim_text, ev_text, expander=expander)
        if ok and not missing and score >= 0.5:
            candidates.append((eid, score))
    candidates.sort(key=lambda pair: (-pair[1], pair[0]))
    return candidates


class LexicalEntailmentVerifier:
    """Deterministic zero-GPU sentence-level citation entailment verifier."""

    name = "lexical-anchor-entailment"

    def __init__(self, expander: TerminologyExpander | None = None) -> None:
        self.expander = expander

    def verify(self, answer: str, evidence: tuple[Any, ...]) -> EntailmentReport:
        claims = split_sentences(answer)
        evidence_map = {item.evidence_id: (item, _evidence_full_text(item)) for item in evidence}
        results: list[ClaimVerification] = []

        for claim in claims:
            if not claim.cited_ids:
                if evidence and not _is_refusal_sentence(claim.claim_text):
                    alts = _find_alternative_evidence(
                        claim.claim_text, set(), evidence_map, expander=self.expander
                    )
                    results.append(
                        ClaimVerification(
                            index=claim.index,
                            sentence=claim.raw_sentence,
                            claim_text=claim.claim_text,
                            cited_ids=(),
                            verdict="missing_citation",
                            reason="技术句子缺少 [Ek] 证据引用",
                            suggested_evidence_ids=tuple(eid for eid, _ in alts[:2]),
                            score=0.0,
                        )
                    )
                else:
                    results.append(
                        ClaimVerification(
                            index=claim.index,
                            sentence=claim.raw_sentence,
                            claim_text=claim.claim_text,
                            cited_ids=(),
                            verdict="supported",
                            reason="拒答或无证据场景声明",
                            score=1.0,
                        )
                    )
                continue

            unknown = [eid for eid in claim.cited_ids if eid not in evidence_map]
            if unknown:
                alts = _find_alternative_evidence(
                    claim.claim_text, set(), evidence_map, expander=self.expander
                )
                results.append(
                    ClaimVerification(
                        index=claim.index,
                        sentence=claim.raw_sentence,
                        claim_text=claim.claim_text,
                        cited_ids=claim.cited_ids,
                        verdict="unknown_citation",
                        reason=f"引用了不存在的证据编号: {', '.join(unknown)}",
                        suggested_evidence_ids=tuple(eid for eid, _ in alts[:2]),
                        score=0.0,
                    )
                )
                continue

            cited_text = "\n\n".join(evidence_map[eid][1] for eid in claim.cited_ids)
            if _is_refusal_sentence(claim.claim_text):
                results.append(
                    ClaimVerification(
                        index=claim.index,
                        sentence=claim.raw_sentence,
                        claim_text=claim.claim_text,
                        cited_ids=claim.cited_ids,
                        verdict="supported",
                        reason="引用合法且为证据边界/拒答说明",
                        score=1.0,
                    )
                )
                continue

            supported, score, missing_anchors = _lexical_support_score(
                claim.claim_text, cited_text, expander=self.expander
            )
            if supported:
                results.append(
                    ClaimVerification(
                        index=claim.index,
                        sentence=claim.raw_sentence,
                        claim_text=claim.claim_text,
                        cited_ids=claim.cited_ids,
                        verdict="supported",
                        reason="句子技术锚点与所引证据一致",
                        score=score,
                    )
                )
                continue

            # Check whether another retrieved chunk actually contains the missing anchors.
            alts = _find_alternative_evidence(
                claim.claim_text, set(claim.cited_ids), evidence_map, expander=self.expander
            )
            if alts:
                alt_ids = tuple(eid for eid, _ in alts[:2])
                results.append(
                    ClaimVerification(
                        index=claim.index,
                        sentence=claim.raw_sentence,
                        claim_text=claim.claim_text,
                        cited_ids=claim.cited_ids,
                        verdict="misattributed",
                        reason=(
                            f"所引 {', '.join(claim.cited_ids)} 缺少关键实体 "
                            f"{', '.join(sorted(missing_anchors))}，实际位于 {', '.join(alt_ids)}"
                        ),
                        suggested_evidence_ids=alt_ids,
                        score=score,
                    )
                )
            else:
                detail = (
                    f"缺少关键实体: {', '.join(sorted(missing_anchors))}"
                    if missing_anchors
                    else "所引证据缺少对应技术术语支撑"
                )
                results.append(
                    ClaimVerification(
                        index=claim.index,
                        sentence=claim.raw_sentence,
                        claim_text=claim.claim_text,
                        cited_ids=claim.cited_ids,
                        verdict="unsupported",
                        reason=f"所引 {', '.join(claim.cited_ids)} 未支持该论断（{detail}）",
                        score=score,
                    )
                )

        return EntailmentReport(verifier=self.name, claims=tuple(results))


def _parse_judge_json(raw: str) -> tuple[bool, str]:
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        lowered = raw.casefold()
        if "unsupported" in lowered:
            return False, raw.strip()[:120]
        if "supported" in lowered:
            return True, raw.strip()[:120]
        return False, f"审核器返回无法解析的输出: {raw.strip()[:80]}"
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False, f"审核器 JSON 解析失败: {match.group(0)[:80]}"
    verdict = str(data.get("verdict", "")).strip().casefold()
    reason = str(data.get("reason", "")).strip() or "无附加说明"
    return verdict == "supported", reason


class HybridJudgeEntailmentVerifier:
    """Combine deterministic anchor/misattribution guards with an LLM-as-a-Judge NLI verifier."""

    def __init__(
        self,
        judge: Generator,
        *,
        expander: TerminologyExpander | None = None,
        name: str | None = None,
    ) -> None:
        self.judge = judge
        self.lexical = LexicalEntailmentVerifier(expander=expander)
        self.name = name or f"hybrid-nli:{judge.name}"

    def _judge_pair(
        self, claim_text: str, evidence_label: str, evidence_text: str
    ) -> tuple[bool, str]:
        user_prompt = (
            f"CLAIM:\n{claim_text}\n\n"
            f"EVIDENCE ({evidence_label}):\n{evidence_text}\n\n"
            '请严格按 JSON 返回 {"verdict": "supported"|"unsupported", "reason": "..."}'
        )
        raw = self.judge.generate(JUDGE_SYSTEM_PROMPT, user_prompt)
        return _parse_judge_json(raw)

    def verify(self, answer: str, evidence: tuple[Any, ...]) -> EntailmentReport:
        lexical_report = self.lexical.verify(answer, evidence)
        evidence_map = {item.evidence_id: (item, _evidence_full_text(item)) for item in evidence}
        final_claims: list[ClaimVerification] = []

        for item in lexical_report.claims:
            # Structural syntax errors and explicit anchor-missing misattributions are decisive.
            if item.verdict in {"unknown_citation", "missing_citation"}:
                final_claims.append(item)
                continue
            if not item.cited_ids:
                final_claims.append(item)
                continue

            cited_label = ", ".join(item.cited_ids)
            cited_text = "\n\n".join(evidence_map[eid][1] for eid in item.cited_ids)

            if item.verdict == "misattributed":
                # Confirm whether the suggested chunk semantically entails the claim.
                alt_ids = item.suggested_evidence_ids
                if alt_ids:
                    alt_text = "\n\n".join(evidence_map[eid][1] for eid in alt_ids)
                    alt_ok, alt_reason = self._judge_pair(
                        item.claim_text, ", ".join(alt_ids), alt_text
                    )
                    if alt_ok:
                        final_claims.append(
                            ClaimVerification(
                                index=item.index,
                                sentence=item.sentence,
                                claim_text=item.claim_text,
                                cited_ids=item.cited_ids,
                                verdict="misattributed",
                                reason=(
                                    f"所引 {cited_label} 缺关键实体，NLI 核验归属 "
                                    f"{', '.join(alt_ids)}（{alt_reason}）"
                                ),
                                suggested_evidence_ids=alt_ids,
                                score=item.score,
                            )
                        )
                        continue
                # Otherwise confirm with judge on cited chunk directly.

            judge_ok, judge_reason = self._judge_pair(item.claim_text, cited_label, cited_text)

            # Guard against small-judge leniency when explicit invented anchors were caught.
            if judge_ok and item.verdict == "unsupported" and "缺少关键实体" in item.reason:
                final_claims.append(
                    ClaimVerification(
                        index=item.index,
                        sentence=item.sentence,
                        claim_text=item.claim_text,
                        cited_ids=item.cited_ids,
                        verdict="unsupported",
                        reason=f"锚点硬校验拦截：{item.reason}",
                        score=item.score,
                    )
                )
                continue

            if judge_ok:
                final_claims.append(
                    ClaimVerification(
                        index=item.index,
                        sentence=item.sentence,
                        claim_text=item.claim_text,
                        cited_ids=item.cited_ids,
                        verdict="supported",
                        reason=f"NLI 核验通过：{judge_reason}",
                        score=1.0,
                    )
                )
                continue

            # Judge says unsupported on cited chunk(s): check if another chunk entails it!
            alts = _find_alternative_evidence(
                item.claim_text, set(item.cited_ids), evidence_map, expander=self.lexical.expander
            )
            confirmed_alts: list[str] = []
            for alt_eid, _ in alts[:2]:
                alt_ok, _ = self._judge_pair(item.claim_text, alt_eid, evidence_map[alt_eid][1])
                if alt_ok:
                    confirmed_alts.append(alt_eid)
            if confirmed_alts:
                final_claims.append(
                    ClaimVerification(
                        index=item.index,
                        sentence=item.sentence,
                        claim_text=item.claim_text,
                        cited_ids=item.cited_ids,
                        verdict="misattributed",
                        reason=(
                            f"NLI 判定 {cited_label} 不支持（{judge_reason}），"
                            f"应改引 {', '.join(confirmed_alts)}"
                        ),
                        suggested_evidence_ids=tuple(confirmed_alts),
                        score=0.0,
                    )
                )
            else:
                final_claims.append(
                    ClaimVerification(
                        index=item.index,
                        sentence=item.sentence,
                        claim_text=item.claim_text,
                        cited_ids=item.cited_ids,
                        verdict="unsupported",
                        reason=f"NLI 判定不支持：{judge_reason}",
                        score=0.0,
                    )
                )

        return EntailmentReport(verifier=self.name, claims=tuple(final_claims))


def build_repair_prompt(
    question: str,
    draft_answer: str,
    report: EntailmentReport,
    evidence_prompt: str,
) -> str:
    """Build a targeted one-shot repair prompt listing exact failing sentences and fixes."""
    issue_lines: list[str] = []
    for item in report.failing_claims:
        hint = (
            f"建议改引 [{']['.join(item.suggested_evidence_ids)}]"
            if item.suggested_evidence_ids
            else "如所有证据均未支持，请删除该推断或如实说明证据不足"
        )
        issue_lines.append(
            f"- 句子 {item.index}（{item.verdict}）：{item.sentence}\n"
            f"  原因：{item.reason}；修正要求：{hint}"
        )
    issues_block = "\n".join(issue_lines)
    return (
        f"上一版草稿未通过句子级引用蕴含核验，请严格根据 <EVIDENCE> 重写简洁中文回答。\n"
        f"要求：\n"
        f"1. 修正以下每一处引用错误或无证据推断，不得编造证据未提及的数值、命令或设备行为；\n"
        f"2. 每个技术句子必须在同一句附带准确且合法的 [Ek] 引用；\n"
        f"3. 保留证据中的前提、必要步骤和文档冲突说明，最多三个短句或列表项。\n\n"
        f"原始问题：{question}\n\n"
        f"上一版草稿：\n{draft_answer}\n\n"
        f"未通过核验的句子：\n{issues_block}\n\n"
        f"{evidence_prompt}"
    )
