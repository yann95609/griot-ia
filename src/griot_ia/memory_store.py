"""Mode mémoire (memory.md) pour les modèles fermés accessibles par API (F12, F13)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from griot_ia.evaluator import token_f1_score

VALID_MEMORY_STATUSES = {"en attente", "validée", "rejetée"}

_ENTRY_HEADER_RE = re.compile(r"^###\s+(mem-\d+)\s+\|\s+(.+?)\s+\|\s+statut:\s*(.+)$")


@dataclass
class MemoryEntry:
    """Entrée structurée du fichier memory.md (section 9 du cahier des charges)."""

    entry_id: str
    date: str
    question: str
    wrong_answer: str
    correction: str
    source: str
    status: str = "en attente"


def _sanitize_field(value: str) -> str:
    return " ".join(value.replace("\r", " ").replace("\n", " ").split())


def load_memory_entries(memory_path: Path) -> tuple[str, list[MemoryEntry]]:
    """Lit le résumé consolidé et les entrées d'un fichier memory.md."""
    if not memory_path.is_file():
        return "", []

    content = memory_path.read_text(encoding="utf-8")
    summary_lines: list[str] = []
    entries: list[MemoryEntry] = []

    in_summary = False
    current: dict[str, str] | None = None

    def _flush_current() -> None:
        nonlocal current
        if current and current.get("question") and current.get("correction"):
            status = current.get("status", "en attente").strip().lower()
            if status not in VALID_MEMORY_STATUSES:
                status = "en attente"
            entries.append(
                MemoryEntry(
                    entry_id=current["id"],
                    date=current["date"],
                    question=current["question"],
                    wrong_answer=current.get("wrong_answer", ""),
                    correction=current["correction"],
                    source=current.get("source", ""),
                    status=status,
                )
            )
        current = None

    for raw_line in content.splitlines():
        line = raw_line.strip()
        if line == "## Résumé consolidé":
            _flush_current()
            in_summary = True
            continue
        if line == "## Entrées":
            in_summary = False
            continue

        match = _ENTRY_HEADER_RE.match(line)
        if match:
            in_summary = False
            _flush_current()
            current = {
                "id": match.group(1).strip(),
                "date": match.group(2).strip(),
                "status": match.group(3).strip().lower(),
            }
            continue

        if in_summary:
            if line:
                summary_lines.append(line)
            continue

        if current is not None:
            if line.startswith("- **Question :**"):
                current["question"] = line.split(":**", 1)[1].strip()
            elif line.startswith("- **Réponse fautive :**"):
                current["wrong_answer"] = line.split(":**", 1)[1].strip()
            elif line.startswith("- **Correction :**"):
                current["correction"] = line.split(":**", 1)[1].strip()
            elif line.startswith("- **Source :**"):
                current["source"] = line.split(":**", 1)[1].strip()

    _flush_current()
    return "\n".join(summary_lines).strip(), entries


def save_memory_file(
    memory_path: Path,
    entries: list[MemoryEntry],
    summary: str = "",
) -> Path:
    """Écrit le fichier memory.md dans un format clair, lisible et sans secrets."""
    memory_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Mémoire Griot IA (`memory.md`)",
        "",
        "_Seules les entrées au statut `validée` sont réutilisées dans le contexte du modèle._",
        "",
    ]

    if summary.strip():
        lines.extend(["## Résumé consolidé", "", summary.strip(), ""])

    lines.extend(["## Entrées", ""])
    for entry in entries:
        status = entry.status if entry.status in VALID_MEMORY_STATUSES else "en attente"
        lines.extend(
            [
                f"### {entry.entry_id} | {entry.date} | statut: {status}",
                f"- **Question :** {_sanitize_field(entry.question)}",
                f"- **Réponse fautive :** {_sanitize_field(entry.wrong_answer)}",
                f"- **Correction :** {_sanitize_field(entry.correction)}",
                f"- **Source :** {_sanitize_field(entry.source or 'validation_humaine')}",
                "",
            ]
        )

    memory_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return memory_path


def add_memory_entry(
    memory_path: Path,
    question: str,
    wrong_answer: str,
    correction: str,
    source: str = "validation_humaine",
    auto_validate: bool = False,
) -> MemoryEntry:
    """Ajoute une nouvelle correction dans memory.md (F12)."""
    if not question.strip() or not correction.strip():
        raise ValueError("La question et la correction sont obligatoires.")

    summary, entries = load_memory_entries(memory_path)
    next_num = len(entries) + 1
    existing_ids = {e.entry_id for e in entries}
    while f"mem-{next_num:04d}" in existing_ids:
        next_num += 1

    entry = MemoryEntry(
        entry_id=f"mem-{next_num:04d}",
        date=datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        question=_sanitize_field(question),
        wrong_answer=_sanitize_field(wrong_answer),
        correction=_sanitize_field(correction),
        source=_sanitize_field(source or "validation_humaine"),
        status="validée" if auto_validate else "en attente",
    )
    entries.append(entry)
    save_memory_file(memory_path, entries, summary=summary)
    return entry


def set_memory_status(memory_path: Path, entry_id: str, new_status: str) -> MemoryEntry:
    """Valide ou rejette une entrée existante de memory.md (F12)."""
    normalized = new_status.strip().lower()
    if normalized not in VALID_MEMORY_STATUSES:
        raise ValueError(f"Statut invalide : {new_status}")

    summary, entries = load_memory_entries(memory_path)
    for entry in entries:
        if entry.entry_id == entry_id:
            entry.status = normalized
            save_memory_file(memory_path, entries, summary=summary)
            return entry
    raise KeyError(f"Entrée introuvable : {entry_id}")


def retrieve_relevant_entries(
    memory_path: Path,
    question: str,
    top_k: int = 3,
    min_score: float = 0.08,
) -> tuple[str, list[MemoryEntry]]:
    """Recharge uniquement les entrées validées utiles pour la question (F13)."""
    summary, entries = load_memory_entries(memory_path)
    validated = [e for e in entries if e.status == "validée"]
    scored: list[tuple[float, MemoryEntry]] = []
    for entry in validated:
        score = max(
            token_f1_score(question, entry.question),
            token_f1_score(question, entry.correction),
        )
        if score >= min_score:
            scored.append((score, entry))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return summary, [entry for _, entry in scored[:top_k]]


def summarize_memory_if_needed(
    memory_path: Path,
    max_entries: int = 12,
    keep_recent: int = 6,
) -> tuple[bool, int]:
    """Résume les anciennes entrées validées quand memory.md grossit (F13)."""
    summary, entries = load_memory_entries(memory_path)
    if len(entries) <= max_entries:
        return False, len(entries)

    older = entries[:-keep_recent]
    recent = entries[-keep_recent:]

    bullet_lines = [line for line in summary.splitlines() if line.strip()]
    archived_count = 0
    for entry in older:
        if entry.status == "validée":
            bullet_lines.append(f"- {entry.question} -> {entry.correction} ({entry.source})")
            archived_count += 1

    # Déduplique tout en conservant l'ordre
    dedup_lines = list(dict.fromkeys(bullet_lines))
    new_summary = "\n".join(dedup_lines)
    save_memory_file(memory_path, recent, summary=new_summary)
    return True, archived_count
