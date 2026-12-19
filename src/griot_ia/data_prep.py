"""Import, validation de format, nettoyage et filtrage de confidentialité des documents (F2)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from griot_ia.config import mask_secret

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".jsonl"}

_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("adresse e-mail", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    (
        "numéro de téléphone",
        re.compile(r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\d[\s.-]?){8,13}\d(?!\d)"),
    ),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,26}\b")),
    ("numéro de carte bancaire", re.compile(r"\b(?:\d{4}[\s-]?){3}\d{4}\b")),
]


class DataPrepError(RuntimeError):
    """Erreur lisible lors de la préparation des documents."""


class SensitiveDataError(DataPrepError):
    """Erreur levée lorsque des données personnelles sensibles sont détectées."""

    def __init__(self, findings: list["SensitiveDataMatch"]) -> None:
        self.findings = findings
        details = ", ".join(f"{f.kind} ({f.count})" for f in findings)
        super().__init__(
            "Données personnelles sensibles détectées et refusées par défaut : "
            f"{details}. Retirez ces informations avant l'envoi sur Kaggle."
        )


@dataclass(frozen=True)
class SensitiveDataMatch:
    """Résumé anonymisé d'un motif sensible détecté."""

    kind: str
    count: int
    masked_example: str


@dataclass(frozen=True)
class RawQAPair:
    """Paire question-réponse déjà présente dans un JSONL importé."""

    question: str
    answer: str
    source: str


@dataclass(frozen=True)
class CleanedDocument:
    """Document nettoyé prêt pour le découpage et la génération de Q/R."""

    source: str
    text: str
    removed_empty_lines: int
    removed_duplicate_lines: int


@dataclass
class IngestReport:
    """Résultat complet de l'import d'un lot de documents."""

    documents: list[CleanedDocument] = field(default_factory=list)
    pre_existing_qa: list[RawQAPair] = field(default_factory=list)
    sensitive_findings: list[SensitiveDataMatch] = field(default_factory=list)
    total_removed_empty_lines: int = 0
    total_removed_duplicate_lines: int = 0


def detect_sensitive_data(text: str) -> list[SensitiveDataMatch]:
    """Détecte les données personnelles courantes sans exposer leurs valeurs brutes."""
    findings: list[SensitiveDataMatch] = []
    for kind, pattern in _PII_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            sample = matches[0] if isinstance(matches[0], str) else "".join(matches[0])
            findings.append(
                SensitiveDataMatch(
                    kind=kind,
                    count=len(matches),
                    masked_example=mask_secret(sample.strip()),
                )
            )
    return findings


def clean_text_lines(
    raw_text: str,
    seen_global: set[str] | None = None,
) -> tuple[str, int, int]:
    """Supprime les lignes vides et les doublons exacts en conservant l'ordre."""
    seen = seen_global if seen_global is not None else set()
    kept: list[str] = []
    removed_empty = 0
    removed_dup = 0

    for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        normalized = " ".join(line.split())
        if not normalized:
            removed_empty += 1
            continue
        key = normalized.casefold()
        if key in seen:
            removed_dup += 1
            continue
        seen.add(key)
        kept.append(normalized)

    return "\n".join(kept), removed_empty, removed_dup


def _read_text_with_fallback(path: Path) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise DataPrepError(f"Encodage texte non pris en charge pour le fichier : {path.name}")


def _extract_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DataPrepError(
            "La bibliothèque 'pypdf' est requise pour lire les PDF. "
            "Exécutez : pip install -r requirements.txt"
        ) from exc

    try:
        reader = PdfReader(str(path))
    except Exception as exc:  # noqa: BLE001
        raise DataPrepError(f"Impossible d'ouvrir le PDF '{path.name}' : {exc}") from exc

    pages_text = [(page.extract_text() or "").strip() for page in reader.pages]
    joined = "\n".join(part for part in pages_text if part)
    if not joined.strip():
        raise DataPrepError(
            f"Le PDF '{path.name}' ne contient aucun texte extractible "
            "(PDF scanné ? L'OCR n'est pas pris en charge en V1)."
        )
    return joined


def _extract_docx_text(path: Path) -> str:
    try:
        from docx import Document
    except ImportError as exc:
        raise DataPrepError(
            "La bibliothèque 'python-docx' est requise pour lire les fichiers Word (.docx)."
        ) from exc

    try:
        doc = Document(str(path))
    except Exception as exc:  # noqa: BLE001
        raise DataPrepError(f"Impossible d'ouvrir le document Word '{path.name}' : {exc}") from exc

    blocks = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [" ".join(c.text.split()) for c in row.cells if c.text.strip()]
            if cells:
                blocks.append(" | ".join(cells))
    joined = "\n".join(blocks)
    if not joined.strip():
        raise DataPrepError(f"Le document Word '{path.name}' est vide.")
    return joined


def _extract_jsonl(path: Path) -> tuple[str, list[RawQAPair]]:
    raw = _read_text_with_fallback(path)
    text_lines: list[str] = []
    qa_pairs: list[RawQAPair] = []

    for idx, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise DataPrepError(
                f"Ligne {idx} invalide dans '{path.name}' (JSON attendu) : {exc.msg}"
            ) from exc

        if not isinstance(obj, dict):
            raise DataPrepError(
                f"Ligne {idx} invalide dans '{path.name}' : chaque ligne doit être un objet JSON."
            )

        q = obj.get("question") or obj.get("instruction") or obj.get("prompt")
        a = obj.get("answer") or obj.get("output") or obj.get("response")
        if isinstance(q, str) and isinstance(a, str) and q.strip() and a.strip():
            qa_pairs.append(RawQAPair(question=q.strip(), answer=a.strip(), source=path.name))
            continue

        messages = obj.get("messages")
        if isinstance(messages, list):
            user_msg = next((m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "user"), "")
            asst_msg = next((m.get("content", "") for m in messages if isinstance(m, dict) and m.get("role") == "assistant"), "")
            if isinstance(user_msg, str) and isinstance(asst_msg, str) and user_msg.strip() and asst_msg.strip():
                qa_pairs.append(RawQAPair(question=user_msg.strip(), answer=asst_msg.strip(), source=path.name))
                continue

        txt = obj.get("text") or obj.get("content")
        if isinstance(txt, str) and txt.strip():
            text_lines.append(txt.strip())

    if not text_lines and not qa_pairs:
        raise DataPrepError(f"Aucune donnée exploitable trouvée dans '{path.name}'.")
    return "\n".join(text_lines), qa_pairs


def ingest_documents(
    paths: Iterable[Path],
    allow_sensitive: bool = False,
) -> IngestReport:
    """Importe, valide, nettoie et contrôle la confidentialité d'une liste de fichiers."""
    report = IngestReport()
    seen_lines: set[str] = set()
    file_list = [Path(p) for p in paths]
    if not file_list:
        raise DataPrepError("Aucun fichier fourni pour l'import.")

    for path in file_list:
        if not path.is_file():
            raise DataPrepError(f"Fichier introuvable : {path}")

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise DataPrepError(
                f"Format non pris en charge pour '{path.name}' ({ext}). "
                f"Formats acceptés : {supported}."
            )

        qa_from_file: list[RawQAPair] = []
        if ext == ".pdf":
            raw_text = _extract_pdf_text(path)
        elif ext == ".docx":
            raw_text = _extract_docx_text(path)
        elif ext == ".jsonl":
            raw_text, qa_from_file = _extract_jsonl(path)
        else:
            raw_text = _read_text_with_fallback(path)

        # Contrôle de confidentialité sur le texte brut et les Q/R éventuelles
        combined_for_pii = raw_text + "\n" + "\n".join(f"{qa.question}\n{qa.answer}" for qa in qa_from_file)
        findings = detect_sensitive_data(combined_for_pii)
        if findings:
            report.sensitive_findings.extend(findings)
            if not allow_sensitive:
                raise SensitiveDataError(findings)

        cleaned, rem_empty, rem_dup = clean_text_lines(raw_text, seen_global=seen_lines)
        report.total_removed_empty_lines += rem_empty
        report.total_removed_duplicate_lines += rem_dup

        if cleaned:
            report.documents.append(
                CleanedDocument(
                    source=path.name,
                    text=cleaned,
                    removed_empty_lines=rem_empty,
                    removed_duplicate_lines=rem_dup,
                )
            )
        report.pre_existing_qa.extend(qa_from_file)

    if not report.documents and not report.pre_existing_qa:
        raise DataPrepError("Les documents importés ne contiennent aucun contenu exploitable après nettoyage.")
    return report
