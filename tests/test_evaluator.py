"""Tests unitaires pour l'évaluation avant/après et le rapport lisible (F10)."""

from pathlib import Path

import pytest

from griot_ia.evaluator import (
    EvalSample,
    EvaluationError,
    evaluate_before_after,
    render_markdown_report,
    save_evaluation_report,
)


def test_evaluation_detects_improvement_and_includes_failures(tmp_path: Path):
    samples = [
        EvalSample(
            question="Qu'est-ce que la 2FA ?",
            reference_answer="La double authentification ajoute un code temporaire au mot de passe.",
            before_answer="Je ne sais pas exactement.",
            after_answer="La double authentification ajoute un code temporaire en plus du mot de passe.",
        ),
        EvalSample(
            question="Comment réagir à un rançongiciel ?",
            reference_answer="Déconnecter immédiatement le poste du réseau et prévenir l'équipe informatique.",
            before_answer="Redémarrer votre ordinateur.",
            after_answer="Payer la rançon rapidement.",
        ),
    ]

    report = evaluate_before_after(samples, pass_threshold=0.40)
    assert report.verdict == "amelioration"
    assert report.after_score_pct > report.before_score_pct

    md = render_markdown_report(report)
    assert "Exemples d'amélioration" in md
    assert "Exemples d'échecs ou de baisses à corriger" in md
    assert "Payer la rançon rapidement." in md

    json_p, md_p = save_evaluation_report(report, tmp_path / "eval.json", tmp_path / "eval.md")
    assert json_p.is_file() and md_p.is_file()


def test_evaluation_announces_degradation_and_no_gain_clearly():
    no_gain = evaluate_before_after(
        [
            EvalSample(
                question="Q1",
                reference_answer="Activer le pare-feu et les mises à jour.",
                before_answer="Activer les mises à jour.",
                after_answer="Activer les mises à jour.",
            )
        ]
    )
    assert no_gain.verdict == "aucun_gain"
    assert "Aucun gain significatif" in no_gain.headline

    degradation = evaluate_before_after(
        [
            EvalSample(
                question="Q1",
                reference_answer="Activer le pare-feu et les mises à jour automatiques.",
                before_answer="Activer le pare-feu et les mises à jour automatiques.",
                after_answer="Réponse hors sujet.",
            )
        ]
    )
    assert degradation.verdict == "degradation"
    assert "dégradation détectée" in degradation.headline


def test_evaluation_rejects_empty_test_set():
    with pytest.raises(EvaluationError, match="vide"):
        evaluate_before_after([])
