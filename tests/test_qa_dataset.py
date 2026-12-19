"""Tests unitaires pour la génération de Q/R (F3) et la séparation train/test (F4)."""

from pathlib import Path

import pytest

from griot_ia.data_prep import CleanedDocument, IngestReport, RawQAPair
from griot_ia.qa_dataset import (
    DatasetSplitError,
    QAItem,
    export_sft_jsonl,
    load_qa_jsonl,
    propose_qa_from_documents,
    save_qa_jsonl,
    split_train_test,
)


def test_propose_qa_and_persistence_roundtrip(tmp_path: Path):
    report = IngestReport(
        documents=[
            CleanedDocument(
                source="cyber.txt",
                text=(
                    "Hameçonnage\n"
                    "Un message d'hameçonnage imite un organisme connu pour voler vos identifiants.\n"
                    "Vérifiez toujours l'adresse de l'expéditeur avant de cliquer."
                ),
                removed_empty_lines=0,
                removed_duplicate_lines=0,
            )
        ],
        pre_existing_qa=[
            RawQAPair(
                question="Pourquoi utiliser un mot de passe unique ?",
                answer="Pour éviter qu'une fuite ne compromette tous vos comptes.",
                source="existant.jsonl",
            )
        ],
    )

    items = propose_qa_from_documents(report, domain="sensibilisation cybersécurité")
    assert len(items) == 2
    assert all(item.status == "pending" for item in items)

    saved_path = save_qa_jsonl(items, tmp_path / "qa_review.jsonl")
    reloaded = load_qa_jsonl(saved_path)
    assert [x.question for x in reloaded] == [x.question for x in items]


def test_split_train_test_is_disjoint_and_respects_ratio(tmp_path: Path):
    items = [
        QAItem(
            id=f"qa-{i:02d}",
            question=f"Question test {i} ?",
            answer=f"Réponse détaillée {i}.",
            source="doc.txt",
            status="approved" if i < 20 else "rejected",
        )
        for i in range(22)
    ]

    split = split_train_test(items, test_ratio=0.15, seed=42)
    assert len(split.test) == 3  # 15 % de 20 exemples approuvés
    assert len(split.train) == 17

    train_ids = {x.id for x in split.train}
    test_ids = {x.id for x in split.test}
    assert train_ids.isdisjoint(test_ids)
    assert "qa-20" not in train_ids and "qa-20" not in test_ids

    sft_path = export_sft_jsonl(split.train, tmp_path / "train.jsonl")
    assert len(sft_path.read_text(encoding="utf-8").splitlines()) == 17


def test_split_rejects_invalid_ratio():
    items = [
        QAItem(id="1", question="Q1 ?", answer="A1", source="s", status="approved"),
        QAItem(id="2", question="Q2 ?", answer="A2", source="s", status="approved"),
    ]
    with pytest.raises(DatasetSplitError, match="10 %"):
        split_train_test(items, test_ratio=0.50)
