"""Tests unitaires pour le mode mémoire memory.md (F12, F13)."""

from pathlib import Path

from griot_ia.memory_store import (
    add_memory_entry,
    load_memory_entries,
    retrieve_relevant_entries,
    set_memory_status,
    summarize_memory_if_needed,
)


def test_memory_only_reuses_validated_entries(tmp_path: Path):
    mem_file = tmp_path / "memory.md"
    e1 = add_memory_entry(
        mem_file,
        question="Que faire face à un SMS bancaire urgent ?",
        wrong_answer="Cliquer sur le lien.",
        correction="Ne jamais cliquer sur le lien ; ouvrir l'application officielle de la banque.",
        source="expert_cyber",
        auto_validate=False,
    )
    # Tant qu'elle est en attente, elle n'est pas réutilisée
    _, hits_before = retrieve_relevant_entries(mem_file, "SMS bancaire urgent")
    assert hits_before == []

    # Après validation humaine, la correction est réutilisée
    set_memory_status(mem_file, e1.entry_id, "validée")
    _, hits_after = retrieve_relevant_entries(mem_file, "SMS bancaire urgent")
    assert len(hits_after) == 1
    assert "application officielle" in hits_after[0].correction


def test_memory_summarizes_when_growing(tmp_path: Path):
    mem_file = tmp_path / "memory.md"
    for i in range(8):
        add_memory_entry(
            mem_file,
            question=f"Question cybersécurité {i} ?",
            wrong_answer="Mauvaise réponse.",
            correction=f"Bonne pratique validée numéro {i}.",
            source="demo",
            auto_validate=True,
        )

    did_compact, archived = summarize_memory_if_needed(mem_file, max_entries=5, keep_recent=3)
    assert did_compact is True
    assert archived == 5

    summary, recent = load_memory_entries(mem_file)
    assert len(recent) == 3
    assert "Bonne pratique validée numéro 0" in summary
