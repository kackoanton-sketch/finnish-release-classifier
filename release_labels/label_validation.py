"""Checks that an LLM-written label follows the rubric: known tags, allowed values, and evidence quoted verbatim.

Extracted from the private pipeline; problems() is unchanged.
"""
from __future__ import annotations

from release_labels import title_tags as et

STRATA = {"report": 0.35, "tagged news": 0.35, "other news": 0.30}  # share of the pilot
CATEGORIES = {"results", "guidance", "demand", "pricing", "costs", "capacity", "operations", "contract", "financing", "capital_allocation",
              "acquisition_disposal", "regulation", "litigation", "governance", "industry", "routine", "other"}
STATES = {"SCORED", "MIXED", "AMBIGUOUS", "UNKNOWN"}
GUIDANCE = {"raised", "lowered", "changed", "reiterated", "new", "withdrawn", "none"}
UNCERTAINTY = {"LOW", "MEDIUM", "HIGH"}


def problems(label: dict, packet: dict) -> list[str]:
    """What is wrong with one label, by the rubric. An empty list means it is valid."""
    found = []
    if set(label.get("event_tags", [])) - set(et.EVENTS):
        found.append(f"unknown event tags {sorted(set(label['event_tags']) - set(et.EVENTS))}")
    if label.get("category") not in CATEGORIES:
        found.append(f"category {label.get('category')!r}")
    for dim, low, high in (("direction", -3, 3), ("materiality", 0, 4)):
        d = label.get(dim) or {}
        if d.get("state") not in STATES or (d.get("state") == "SCORED") != isinstance(d.get("value"), int) \
                or (isinstance(d.get("value"), int) and not low <= d["value"] <= high):
            found.append(f"{dim} {d}")
    if label.get("guidance") not in GUIDANCE:
        found.append(f"guidance {label.get('guidance')!r}")
    if label.get("uncertainty") not in UNCERTAINTY:
        found.append(f"uncertainty {label.get('uncertainty')!r}")
    evidence = " ".join(str(label.get("evidence", "")).split())
    if not evidence or len(evidence) > 300 or evidence not in f"{packet['title']} {packet['text']}":
        found.append("evidence is not an exact quote of the title or text, up to 300 characters")
    return found

