"""Point d'entrée CLI pour la Phase 1 (Preuve de concept Kaggle + Unsloth)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from griot_ia.config import AppConfig
from griot_ia.kaggle_runner import (
    DEFAULT_KERNEL_SLUG,
    KaggleRunnerError,
    download_kernel_output,
    get_kernel_status,
    push_notebook,
    wait_for_completion,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Griot IA — Lancement et suivi du POC Unsloth sur Kaggle."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Vérifie les variables d'environnement sans exposer les secrets.",
    )
    parser.add_argument(
        "--push",
        action="store_true",
        help="Envoie et lance le notebook POC sur Kaggle.",
    )
    parser.add_argument(
        "--wait",
        action="store_true",
        help="Suit l'exécution jusqu'à la fin et télécharge les résultats.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Affiche le statut actuel du notebook POC sur Kaggle.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Télécharge les fichiers de sortie du notebook POC.",
    )
    parser.add_argument(
        "--slug",
        default=DEFAULT_KERNEL_SLUG,
        help=f"Identifiant du notebook Kaggle (défaut : {DEFAULT_KERNEL_SLUG}).",
    )
    parser.add_argument(
        "--poll-seconds",
        type=int,
        default=20,
        help="Intervalle d'interrogation du statut Kaggle en secondes (défaut : 20).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = AppConfig.from_env()

    if args.check or not any([args.push, args.wait, args.status, args.download]):
        print("=== Vérification de la configuration Griot IA ===")
        for key, state in config.status_report().items():
            print(f"  - {key}: {state}")
        if not config.has_kaggle_credentials:
            print(
                "\nAction requise : renseignez KAGGLE_USERNAME et KAGGLE_API_TOKEN "
                "(ou KAGGLE_KEY) dans le fichier .env."
            )
            return 1 if args.check else 0
        print("\nConfiguration Kaggle prête pour le POC.")
        if not any([args.push, args.wait, args.status, args.download]):
            return 0

    project_root = Path(__file__).resolve().parent.parent
    notebook_path = project_root / "notebooks" / "poc_unsloth_train.ipynb"
    staging_dir = project_root / "poc_work" / "staging"
    output_dir = project_root / "poc_work" / "outputs"

    try:
        kernel_ref = (
            f"{config.kaggle_username}/{args.slug}"
            if config.kaggle_username
            else ""
        )

        if args.push:
            print(f"Envoi du notebook {notebook_path.name} vers Kaggle...")
            kernel_ref = push_notebook(
                config=config,
                notebook_path=notebook_path,
                staging_dir=staging_dir,
                slug=args.slug,
            )
            print(f"Notebook envoyé et démarré : {kernel_ref}")

        if args.status and not args.wait:
            status = get_kernel_status(config, kernel_ref)
            print(f"Statut actuel ({kernel_ref}) : {status}")

        if args.wait:
            wait_for_completion(
                config=config,
                kernel_ref=kernel_ref,
                poll_seconds=args.poll_seconds,
            )
            dest = download_kernel_output(config, kernel_ref, output_dir)
            print(f"Résultats téléchargés dans : {dest}")
        elif args.download:
            dest = download_kernel_output(config, kernel_ref, output_dir)
            print(f"Résultats téléchargés dans : {dest}")

    except KaggleRunnerError as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
