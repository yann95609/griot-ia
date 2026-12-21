"""Découpage de textes, proposition de questions-réponses (F3) et séparation train/test (F4)."""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from griot_ia.data_prep import IngestReport

VALID_STATUSES = {"pending", "approved", "rejected"}


class DatasetSplitError(ValueError):
    """Erreur levée lors de la préparation ou séparation du jeu de données."""


@dataclass
class QAItem:
    """Paire question-réponse soumise à validation humaine (F3)."""

    id: str
    question: str
    answer: str
    source: str
    status: str = "pending"

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class DatasetSplit:
    """Séparation stricte entre exemples d'entraînement et jeu de test (F4)."""

    train: list[QAItem]
    test: list[QAItem]
    seed: int
    test_ratio: float


def chunk_text(
    text: str,
    max_chars: int = 700,
    overlap_lines: int = 1,
) -> list[str]:
    """Découpe un texte nettoyé en segments de taille bornée sans couper les phrases en plein milieu."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for line in lines:
        added_len = len(line) + (1 if current else 0)
        if current and current_len + added_len > max_chars:
            chunks.append("\n".join(current))
            carry = current[-overlap_lines:] if overlap_lines > 0 else []
            current = list(carry)
            current_len = sum(len(x) for x in current) + max(0, len(current) - 1)
        current.append(line)
        current_len += added_len

    if current:
        chunks.append("\n".join(current))
    return chunks


def _extract_topic_cue(chunk: str) -> str:
    first_line = chunk.splitlines()[0].strip()
    # Retire une numérotation éventuelle (ex. "1. ", "- ")
    cleaned = re.sub(r"^(?:[-*•]|\d+[.)])\s*", "", first_line).strip(" :.-")
    if len(cleaned) > 90:
        cleaned = cleaned[:87].rsplit(" ", 1)[0] + "..."
    return cleaned


def _build_question_from_chunk(chunk: str, domain: str) -> str:
    cue = _extract_topic_cue(chunk)
    domain_suffix = f" ({domain.strip()})" if domain.strip() else ""
    if cue.endswith("?"):
        return cue
    if len(cue.split()) <= 6:
        return f"Que faut-il retenir à propos de « {cue} »{domain_suffix} ?"
    return f"Quelles sont les bonnes pratiques expliquées ici concernant : « {cue} »{domain_suffix} ?"


def propose_qa_from_documents(
    report: IngestReport,
    domain: str = "",
    max_chunk_chars: int = 700,
    overlap_lines: int = 1,
) -> list[QAItem]:
    """Propose des paires question-réponse à valider par l'utilisateur (F3)."""
    items: list[QAItem] = []
    seen_questions: set[str] = set()
    counter = 1

    for raw_qa in report.pre_existing_qa:
        q_norm = raw_qa.question.strip().casefold()
        if q_norm in seen_questions:
            continue
        seen_questions.add(q_norm)
        items.append(
            QAItem(
                id=f"qa-{counter:04d}",
                question=raw_qa.question.strip(),
                answer=raw_qa.answer.strip(),
                source=raw_qa.source,
                status="pending",
            )
        )
        counter += 1

    for doc in report.documents:
        chunks = chunk_text(doc.text, max_chars=max_chunk_chars, overlap_lines=overlap_lines)
        # Si le document est court et tient en un seul bloc mais contient plusieurs lignes/phrases,
        # on le découpe par ligne ou groupe de phrases pour produire plusieurs Q/R exploitables.
        if len(chunks) == 1 and len(doc.text.splitlines()) >= 2:
            line_candidates = [ln.strip() for ln in doc.text.splitlines() if len(ln.strip()) >= 35]
            if len(line_candidates) >= 2:
                chunks = line_candidates

        for chunk in chunks:
            if len(chunk) < 25:
                continue
            question = _build_question_from_chunk(chunk, domain=domain)
            q_norm = question.casefold()
            if q_norm in seen_questions:
                continue
            seen_questions.add(q_norm)
            items.append(
                QAItem(
                    id=f"qa-{counter:04d}",
                    question=question,
                    answer=chunk,
                    source=doc.source,
                    status="pending",
                )
            )
            counter += 1

    return items


def split_train_test(
    items: Iterable[QAItem],
    test_ratio: float = 0.15,
    seed: int = 42,
    only_approved: bool = True,
) -> DatasetSplit:
    """Réserve 10 à 20 % des exemples pour le test, strictement séparés de l'entraînement (F4)."""
    if not (0.10 <= test_ratio <= 0.20):
        raise DatasetSplitError(
            "La proportion du jeu de test doit être comprise entre 10 % (0.10) et 20 % (0.20)."
        )

    pool: list[QAItem] = []
    seen_questions: set[str] = set()
    for item in items:
        if only_approved and item.status != "approved":
            continue
        q_key = item.question.strip().casefold()
        if not q_key or not item.answer.strip() or q_key in seen_questions:
            continue
        seen_questions.add(q_key)
        pool.append(item)

    if len(pool) < 2:
        raise DatasetSplitError(
            "Il faut au moins 2 exemples validés pour séparer entraînement et jeu de test."
        )

    shuffled = list(pool)
    random.Random(seed).shuffle(shuffled)

    test_count = max(1, round(len(shuffled) * test_ratio))
    if test_count >= len(shuffled):
        test_count = len(shuffled) - 1

    test_items = shuffled[:test_count]
    train_items = shuffled[test_count:]

    return DatasetSplit(
        train=train_items,
        test=test_items,
        seed=seed,
        test_ratio=test_ratio,
    )


def save_qa_jsonl(items: Iterable[QAItem], path: Path) -> Path:
    """Enregistre une liste de QAItem au format JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(item.to_dict(), ensure_ascii=False) for item in items]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def load_qa_jsonl(path: Path) -> list[QAItem]:
    """Recharge des QAItem depuis un fichier JSONL."""
    items: list[QAItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        data = json.loads(line)
        status = data.get("status", "pending")
        if status not in VALID_STATUSES:
            status = "pending"
        items.append(
            QAItem(
                id=str(data["id"]),
                question=str(data["question"]),
                answer=str(data["answer"]),
                source=str(data.get("source", "")),
                status=status,
            )
        )
    return items


def export_sft_jsonl(
    items: Iterable[QAItem],
    path: Path,
    system_prompt: str = "Tu es un assistant spécialisé. Réponds de manière claire, précise et en français.",
) -> Path:
    """Exporte des exemples au format conversationnel prêt pour Unsloth."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for item in items:
        record = {
            "id": item.id,
            "source": item.source,
            "instruction": item.question,
            "output": item.answer,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": item.question},
                {"role": "assistant", "content": item.answer},
            ],
        }
        lines.append(json.dumps(record, ensure_ascii=False))
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path
