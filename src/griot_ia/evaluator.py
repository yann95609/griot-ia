"""Évaluation avant/après sur le jeu de test et génération de rapport lisible (F10)."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


class EvaluationError(ValueError):
    """Erreur levée si l'évaluation ne peut pas être calculée."""


@dataclass(frozen=True)
class EvalSample:
    """Comparaison d'une question du jeu de test avant et après entraînement."""

    question: str
    reference_answer: str
    before_answer: str
    after_answer: str


@dataclass(frozen=True)
class EvaluatedExample:
    """Détail noté pour un exemple du jeu de test."""

    question: str
    reference_answer: str
    before_answer: str
    after_answer: str
    before_score: float
    after_score: float
    delta: float
    outcome: str  # "ameliore", "stable", "degrade", "echec"


@dataclass(frozen=True)
class EvaluationReport:
    """Bilan global avant/après conforme aux critères de recette (section 10)."""

    total_questions: int
    before_score_pct: float
    after_score_pct: float
    delta_pct: float
    before_pass_rate_pct: float
    after_pass_rate_pct: float
    pass_threshold_pct: float
    verdict: str  # "amelioration", "aucun_gain", "degradation"
    headline: str
    examples: list[EvaluatedExample]

    def to_dict(self) -> dict:
        return asdict(self)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def normalize_tokens(text: str) -> list[str]:
    """Découpe un texte en mots normalisés (minuscules, sans accents ni ponctuation)."""
    ascii_text = _strip_accents(text.casefold())
    return re.findall(r"[a-z0-9]+", ascii_text)


def token_f1_score(prediction: str, reference: str) -> float:
    """Calcule le score F1 lexical entre une réponse prédite et la réponse attendue."""
    pred_tokens = normalize_tokens(prediction)
    ref_tokens = normalize_tokens(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def evaluate_before_after(
    samples: Iterable[EvalSample],
    pass_threshold: float = 0.40,
    min_gain_pct: float = 1.0,
) -> EvaluationReport:
    """Compare les réponses avant et après entraînement sur l'ensemble du jeu de test."""
    sample_list = list(samples)
    if not sample_list:
        raise EvaluationError("Le jeu de test est vide : impossible de produire un rapport.")

    evaluated: list[EvaluatedExample] = []
    for sample in sample_list:
        before = round(token_f1_score(sample.before_answer, sample.reference_answer) * 100, 1)
        after = round(token_f1_score(sample.after_answer, sample.reference_answer) * 100, 1)
        delta = round(after - before, 1)

        if after < pass_threshold * 100 and after <= before:
            outcome = "echec"
        elif delta >= min_gain_pct:
            outcome = "ameliore"
        elif delta <= -min_gain_pct:
            outcome = "degrade"
        else:
            outcome = "stable"

        evaluated.append(
            EvaluatedExample(
                question=sample.question,
                reference_answer=sample.reference_answer,
                before_answer=sample.before_answer,
                after_answer=sample.after_answer,
                before_score=before,
                after_score=after,
                delta=delta,
                outcome=outcome,
            )
        )

    n = len(evaluated)
    before_avg = round(sum(e.before_score for e in evaluated) / n, 1)
    after_avg = round(sum(e.after_score for e in evaluated) / n, 1)
    delta_avg = round(after_avg - before_avg, 1)
    threshold_pct = round(pass_threshold * 100, 1)

    before_pass = round(sum(1 for e in evaluated if e.before_score >= threshold_pct) / n * 100, 1)
    after_pass = round(sum(1 for e in evaluated if e.after_score >= threshold_pct) / n * 100, 1)

    if delta_avg <= -min_gain_pct:
        verdict = "degradation"
        headline = (
            f"Attention : dégradation détectée ({before_avg} % avant -> {after_avg} % après, "
            f"soit {delta_avg:+.1f} points). Il est déconseillé d'utiliser ce modèle tel quel."
        )
    elif delta_avg < min_gain_pct:
        verdict = "aucun_gain"
        headline = (
            f"Aucun gain significatif constaté ({before_avg} % avant -> {after_avg} % après, "
            f"soit {delta_avg:+.1f} points). Ajoutez davantage d'exemples validés ou prolongez l'essai."
        )
    else:
        verdict = "amelioration"
        headline = (
            f"Amélioration mesurée : {before_avg} % avant -> {after_avg} % après "
            f"({delta_avg:+.1f} points sur {n} questions de test)."
        )

    return EvaluationReport(
        total_questions=n,
        before_score_pct=before_avg,
        after_score_pct=after_avg,
        delta_pct=delta_avg,
        before_pass_rate_pct=before_pass,
        after_pass_rate_pct=after_pass,
        pass_threshold_pct=threshold_pct,
        verdict=verdict,
        headline=headline,
        examples=evaluated,
    )


def render_markdown_report(report: EvaluationReport, max_examples: int = 5) -> str:
    """Produit un rapport clair en français, incluant progrès et échecs (F10)."""
    lines = [
        "# Rapport d'évaluation avant / après",
        "",
        f"**Verdict :** {report.headline}",
        "",
        "| Indicateur | Avant entraînement | Après entraînement | Écart |",
        "| --- | ---: | ---: | ---: |",
        f"| Score moyen sur le jeu de test ({report.total_questions} questions) | {report.before_score_pct} % | {report.after_score_pct} % | {report.delta_pct:+.1f} pts |",
        f"| Réponses satisfaisantes (≥ {report.pass_threshold_pct} %) | {report.before_pass_rate_pct} % | {report.after_pass_rate_pct} % | {round(report.after_pass_rate_pct - report.before_pass_rate_pct, 1):+.1f} pts |",
        "",
    ]

    improvements = [e for e in report.examples if e.delta > 0]
    improvements.sort(key=lambda e: e.delta, reverse=True)

    failures = [e for e in report.examples if e.outcome in {"echec", "degrade"} or e.after_score < report.pass_threshold_pct]
    failures.sort(key=lambda e: e.after_score)

    lines.append("## Exemples d'amélioration")
    if not improvements:
        lines.append("_Aucune amélioration notable sur les exemples de ce jeu de test._")
    else:
        for ex in improvements[:max_examples]:
            lines.extend(
                [
                    f"- **Question :** {ex.question}",
                    f"  - *Avant ({ex.before_score} %) :* {ex.before_answer}",
                    f"  - *Après ({ex.after_score} %, {ex.delta:+.1f} pts) :* {ex.after_answer}",
                ]
            )

    lines.append("")
    lines.append("## Exemples d'échecs ou de baisses à corriger")
    if not failures:
        lines.append("_Aucun échec relevé sous le seuil fixé sur ce jeu de test._")
    else:
        for ex in failures[:max_examples]:
            lines.extend(
                [
                    f"- **Question :** {ex.question}",
                    f"  - *Réponse attendue :* {ex.reference_answer}",
                    f"  - *Avant ({ex.before_score} %) :* {ex.before_answer}",
                    f"  - *Après ({ex.after_score} %, {ex.delta:+.1f} pts) :* {ex.after_answer}",
                ]
            )

    return "\n".join(lines) + "\n"


def save_evaluation_report(
    report: EvaluationReport,
    json_path: Path,
    md_path: Path,
) -> tuple[Path, Path]:
    """Sauvegarde le rapport d'évaluation aux formats JSON et Markdown."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return json_path, md_path
