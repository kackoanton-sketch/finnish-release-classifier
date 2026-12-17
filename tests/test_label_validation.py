"""A teacher label is accepted only when every field follows the rubric and its evidence is quoted from the packet."""
from release_labels.label_validation import problems

PACKET = {"title": "Talenom cuts its guidance for 2023", "text": "Talenom now expects net sales of EUR 125-130 million."}
LABEL = {"document_id": "cn:1", "event_tags": ["profit_warning"], "category": "guidance", "direction": {"value": -2, "state": "SCORED"},
         "materiality": {"value": None, "state": "UNKNOWN"}, "guidance": "lowered", "uncertainty": "LOW",
         "evidence": "Talenom cuts its   guidance for 2023", "rationale": "Guidance cut."}


def test_a_label_that_follows_the_rubric_has_no_problems():
    assert problems(LABEL, PACKET) == []


def test_paraphrased_evidence_unknown_tags_and_unscored_values_are_problems():
    bad = LABEL | {"event_tags": ["dividend"], "direction": {"value": 5, "state": "SCORED"}, "materiality": {"value": 2, "state": "UNKNOWN"},
                   "evidence": "Talenom lowered its outlook"}
    assert problems(bad, PACKET) == ["unknown event tags ['dividend']", "direction {'value': 5, 'state': 'SCORED'}",
                                     "materiality {'value': 2, 'state': 'UNKNOWN'}",
                                     "evidence is not an exact quote of the title or text, up to 300 characters"]
