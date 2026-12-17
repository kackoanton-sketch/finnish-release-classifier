"""Precision rules: rubric boundaries applied on top of the model, so a label is dropped where the text rules it out.

Extracted from the private pipeline; amounts() and drop() are unchanged.
"""
from __future__ import annotations

import re

UNIT = (r"(?:million|millions|mn|m|mln|billion|bn|miljoonaa|miljoonan|milj\.?|miljardia|miljardin|mrd|miljoner|miljon|"
        r"miljarder|mkr|msek|meur|musd|mnok|mdkk)")
CUR = r"(?:eur|euro|euros|euroa|usd|dollars?|sek|kronor|nok|dkk|gbp|cad|aud|chf|cny|rmb|inr|jpy|€|\$|£)"
NUM = r"(\d{1,3}(?:[  .,]\d{3})*(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
MONEY = [re.compile(p, re.I) for p in (
    rf"{CUR}\s*{NUM}\s*{UNIT}\b",              # EUR 25 million, € 25m
    rf"{NUM}\s*{UNIT}\s*{CUR}",                 # 25 miljoonaa euroa, 25 million euros
    rf"\b(?:meur|musd|msek|m€)\s*{NUM}",        # MEUR 25
    rf"{NUM}\s*(?:meur|musd|msek|m€|mkr)\b")]   # 25 MEUR
BILLION = re.compile(r"billion|bn|miljardi|mrd|miljard", re.I)
FRAMEWORK = re.compile(r"framework|frame agreement|frame contract|puite|raamisopimu|ramavtal|ramaftal|rammeavtal", re.I)
MERGER = re.compile(r"merg|sulaut|fuusio|yhdisty|fusion|samgående|sammanslagning|combination|combine", re.I)
# a later step of a merger already agreed: approvals, reviews, updates, registration, talks still going on
MERGER_STEP = re.compile(r"approv|hyväksy|godkän|review|käsittel|granskn|update|päivity|uppdater|proceed|etene|regist|"
                         r"rekisteröi|negotiat|neuvottel|förhandl|extension|jatkoaika|postpone|siirty", re.I)
COMPLETED = re.compile(r"has been completed|was completed|were completed|has completed|have completed|completed the acquisition|"
                       r"closed today|was closed|has been closed|has closed|closing took place|on toteutunut|toteutui|"
                       r"toteutettiin|on toteuttanut|saatettiin päätökseen|on saattanut päätökseen|slutfördes|har slutförts|"
                       r"genomfördes|har genomförts|tillträd|has acquired|have acquired|has today acquired|on ostanut|"
                       r"har förvärvat|har köpt", re.I)
PENDING = re.compile(r"expected to (?:be )?(?:complet|clos|final)|subject to|conditional|condition precedent|edellyt|"
                     r"odotetaan|arvioidaan toteutuvan|förväntas|villkor|competition authorit|kilpailuviranom|"
                     r"konkurrensverk|will be completed|toteutuu arviolta|is planned to", re.I)
WARNINGS = ("profit_warning", "positive_profit_warning")


def number(s: str) -> float:
    s = s.replace(" ", " ").strip()
    if re.fullmatch(r"\d{1,3}(?:[ .,]\d{3})+", s):  # thousands separators only
        return float(re.sub(r"[ .,]", "", s))
    head, sep, tail = s.replace(" ", "").replace(",", ".").rpartition(".")  # the last separator is the decimal point
    return float(head.replace(".", "") + sep + tail) if sep else float(tail)


def amounts(text: str) -> list[float]:
    """Money amounts the text states, in millions of any currency at plain size (ruling 27)."""
    out = []
    for p in MONEY:
        for m in p.finditer(text):
            try:
                v = number(m.group(1))
            except ValueError:
                continue
            out.append(v * 1000 if BILLION.search(m.group(0)) else v)
    return out


def drop(label: str, sentences: list[str], kind: str) -> bool:
    """True when the rubric rules out this call on this release."""
    text = " ".join(sentences)
    if label == "major_order":
        return max(amounts(text), default=0) < 20
    if label == "framework_agreement":
        return not FRAMEWORK.search(text)
    if label == "merger_agreed":  # news only: the merger in the title and not a later step of it
        title = sentences[0] if sentences else ""
        return kind == "report" or not MERGER.search(title) or bool(MERGER_STEP.search(title))
    if label in WARNINGS:
        return kind == "report"
    if label == "acquisition_agreed":  # a news release stating the deal closed, and no closing still pending
        return kind != "report" and bool(COMPLETED.search(text)) and not PENDING.search(text)
    return False


