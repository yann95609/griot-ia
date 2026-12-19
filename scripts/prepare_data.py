"""CLI locale pour importer des documents, proposer des Q/R et préparer train/test (F2, F3, F4)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from griot_ia.data_prep import DataPrepError, ingest_documents
from griot_ia.qa_dataset import (
    DatasetSplitError,
    export_sft_jsonl,
    propose_qa_from_documents,
    save_qa_jsonl,
    split_train_test,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Griot IA — Préparation locale des documents et génération de Q/R."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Chemins vers les fichiers à importer (.pdf, .docx, .txt, .md, .jsonl).",
    )
    parser.add_argument(
        "--domain",
        default="",
        help="Description courte du domaine (ex. 'sensibilisation à la cybersécurité').",
    )
    parser.add_argument(
        "--out-dir",
        default="data/prepared",
        help="Dossier de sortie pour les Q/R proposées (défaut : data/prepared).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Part réservée au jeu de test entre 0.10 et 0.20 (défaut : 0.15).",
    )
    parser.add_argument(
        "--auto-approve",
        action="store_true",
        help="Approuve automatiquement les Q/R pour générer tout de suite train.jsonl et test.jsonl.",
    )
    parser.add_argument(
        "--allow-sensitive",
        action="store_true",
        help="Autorise l'import malgré la détection de données personnelles sensibles.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    paths = [Path(p) for p in args.inputs]
    out_dir = Path(args.out_dir)

    try:
        report = ingest_documents(paths, allow_sensitive=args.allow_sensitive)
        proposals = propose_qa_from_documents(report, domain=args.domain)
        if args.auto_approve:
            for item in proposals:
                item.status = "approved"

        review_path = save_qa_jsonl(proposals, out_dir / "qa_proposals.jsonl")
        print(
            f"Import réussi : {len(report.documents)} document(s), "
            f"{report.total_removed_empty_lines} ligne(s) vide(s) supprimée(s), "
            f"{report.total_removed_duplicate_lines} doublon(s) retiré(s)."
        )
        print(f"{len(proposals)} question(s)-réponse(s) enregistrée(s) dans : {review_path}")

        if args.auto_approve and len(proposals) >= 2:
            split = split_train_test(proposals, test_ratio=args.test_ratio, only_approved=True)
            train_path = export_sft_jsonl(split.train, out_dir / "train.jsonl")
            test_path = save_qa_jsonl(split.test, out_dir / "test.jsonl")
            print(
                f"Séparation effectuée : {len(split.train)} entraînement ({train_path}), "
                f"{len(split.test)} test ({test_path})."
            )
    except (DataPrepError, DatasetSplitError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
