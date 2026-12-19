"""Tests unitaires pour l'import, le nettoyage et la confidentialité (F2)."""

from pathlib import Path

import pytest
from docx import Document

from griot_ia.data_prep import (
    DataPrepError,
    SensitiveDataError,
    clean_text_lines,
    ingest_documents,
)


def _write_minimal_text_pdf(path: Path, text: str) -> None:
    """Écrit un petit PDF textuel valide sans dépendance externe."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii") + stream + b"\nendstream endobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    header = b"%PDF-1.4\n"
    offsets = []
    body = bytearray(header)
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)
    xref_pos = len(body)
    body.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets:
        body.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(f"trailer << /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    path.write_bytes(bytes(body))


def test_clean_text_lines_removes_blanks_and_duplicates():
    raw = "Ligne A\n\n  Ligne   B \nligne a\n\nLigne C\n"
    cleaned, empty_count, dup_count = clean_text_lines(raw)
    assert cleaned == "Ligne A\nLigne B\nLigne C"
    assert empty_count == 3
    assert dup_count == 1


def test_ingest_txt_docx_pdf_and_jsonl(tmp_path: Path):
    txt_file = tmp_path / "guide.txt"
    txt_file.write_text("Bonne pratique 1.\n\nBonne pratique 1.\nBonne pratique 2.\n", encoding="utf-8")

    docx_file = tmp_path / "fiche.docx"
    doc = Document()
    doc.add_paragraph("Activer la double authentification protège votre compte.")
    doc.save(str(docx_file))

    pdf_file = tmp_path / "memo.pdf"
    _write_minimal_text_pdf(pdf_file, "Ne cliquez jamais sur un lien suspect recu par SMS.")

    jsonl_file = tmp_path / "qa.jsonl"
    jsonl_file.write_text(
        '{"question": "Que faire face a un SMS suspect ?", "answer": "Ne pas cliquer."}\n',
        encoding="utf-8",
    )

    report = ingest_documents([txt_file, docx_file, pdf_file, jsonl_file])
    assert len(report.documents) == 3
    assert len(report.pre_existing_qa) == 1
    assert report.total_removed_empty_lines >= 1
    assert report.total_removed_duplicate_lines >= 1
    assert any("double authentification" in d.text for d in report.documents)
    assert any("lien suspect" in d.text for d in report.documents)


def test_ingest_rejects_sensitive_data_by_default(tmp_path: Path):
    txt_file = tmp_path / "perso.txt"
    txt_file.write_text(
        "Contactez Jean Dupont au +226 70 12 34 56 ou jean.dupont@example.org.",
        encoding="utf-8",
    )

    with pytest.raises(SensitiveDataError, match="Données personnelles sensibles"):
        ingest_documents([txt_file])

    # Avec confirmation explicite, l'utilisateur peut passer outre
    report = ingest_documents([txt_file], allow_sensitive=True)
    assert len(report.sensitive_findings) >= 2


def test_ingest_rejects_unsupported_extension(tmp_path: Path):
    bad = tmp_path / "image.png"
    bad.write_bytes(b"png")
    with pytest.raises(DataPrepError, match="Format non pris en charge"):
        ingest_documents([bad])
