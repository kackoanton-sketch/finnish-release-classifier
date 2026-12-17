"""Event types read from release titles in Finnish, Swedish and English: the rule-based first layer of labels.

Tags read the title alone. A title can carry several tags. Extracted from the private pipeline; the regular
expressions and the tags() function are unchanged.
"""
from __future__ import annotations

import re


GAP = r"\W+(?:\w+\W+){0,4}?"  # up to four words between a verb and what it acts on
GUIDANCE = (r"(?:guidance|outlook|forecasts?|estimates?|financial targets?|prognos\w*|utsikt\w*|\w*ohjeistu\w*|\w*näkym\w*|\w*ennust\w*"
            r"|\w*arvio\w*|\w*odotu\w*)")
UP = r"(?:\brais(?:e|es|ed|ing)\b|upwards?|ylöspäin|uppåt|upgrad\w*|increas\w*|improv\w*|lift\w*|nost\w*|paran\w*|korott\w*|höj\w*|förbättr\w*)"
DOWN = (r"(?:lower\w*|cut\w*|downwards?|alaspäin|nedåt|downgrad\w*|reduc\w*|decreas\w*|weaken\w*|\blask(?:ee|evat|i|ivat|ea|enut|eneet|ettu|evan)\b"
        r"|heiken\w*|heikkene\w*|alent\w*|alenn\w*|madalt\w*|sänk\w*|försämr\w*)")
CHANGE = r"(?:chang\w*|updat\w*|revis\w*|specif\w*|adjust\w*|withdr\w*|tarken\w*|muut\w*|päivit\w*|peru\w*|ändr\w*|uppdater\w*|juster\w*|precis\w*)"
WARNING = r"(?:profit warning|tulosvaroitu\w*|vinstvarning\w*)"
GUIDANCE_UP = rf"positi\w* {WARNING}|{UP}{GAP}{GUIDANCE}|{GUIDANCE}{GAP}{UP}"
GUIDANCE_DOWN = rf"{WARNING}|{DOWN}{GAP}{GUIDANCE}|{GUIDANCE}{GAP}{DOWN}"
UNCHANGED = r"unchanged|ennallaan|oförändr\w*|reiterat\w*|toista\w*|confirm\w*|vahvista\w*|maintain\w*|bekräft\w*"
RATING = r"luottoluokitu\w*|credit rating|\bratings?\b|kreditbetyg\w*|Moody|Standard & Poor|\bS&P\b|Fitch"  # an agency's outlook is not guidance
CEO = r"(?:\bCEO\b|chief executive|managing director|\btoimitusjohtaj\w*|\bvd\b|verkställande direktör\w*|koncernchef\w*)"
CEO_ROLE = r"(?:\bCEO\b|chief executive|managing director|\btoimitusjohtaja(?:n|nsa|mme)?\b|\bvd\b|verkställande direktör\w*|koncernchef\w*)"
# a subsidiary's or a portfolio company's chief, not the issuer's
SUBSIDIARY = r"deputy|vice|ställföreträd\w*|\bsijai\w*|subsidiar\w*|tytäryhti\w*|dotterbolag\w*|\bOy:n\b|sijoituskohte\w*|portfolio compan\w*|division"
LEAVE = (r"(?:leav\w*|resign\w*|step\w* down|depart\w*|retir\w*|dismiss\w*|terminat\w*|eroa\w*|\bero\b|jättä\w*|lähte\w*|luopu\w*"
         r"|siirty\w*|eläkkeelle|erotta\w*|irtisano\w*|avgå\w*|lämna\w*|pension)")
APPOINT = r"(?:appoint\w*|nam(?:ed|es)\b|nimit\w*|\bvalit\w*|utse\w*|utnäm\w*|\bnew\b|\buusi\b|\buudeksi\b|\bnya?\b|interim|acting|väliaikai\w*)"

# name: (pattern, unless). A title takes the tag when the pattern matches and the unless pattern does not.
EVENTS = {name: (re.compile(pattern, re.I), re.compile(unless, re.I) if unless else None) for name, (pattern, unless) in {
    "profit_warning": (GUIDANCE_DOWN, rf"positi\w* {WARNING}|{UNCHANGED}|{RATING}"),
    "guidance_up": (GUIDANCE_UP, rf"{UNCHANGED}|{RATING}"),
    "guidance_change": (rf"{GUIDANCE}{GAP}{CHANGE}|{CHANGE}{GAP}{GUIDANCE}|{GUIDANCE}-?muutos",
                        rf"{GUIDANCE_UP}|{GUIDANCE_DOWN}|{UNCHANGED}|{RATING}"),
    # leaving names the role ("toimitusjohtaja jättää"), not "toimitusjohtajaksi" (to become CEO), and stops at a comma
    "ceo_leaving": (rf"{CEO_ROLE}[^.;,]{{0,80}}?{LEAVE}|{LEAVE}[^.;,]{{0,40}}?{CEO_ROLE}", SUBSIDIARY),
    "ceo_appointed": (rf"{APPOINT}[^.;]{{0,60}}?{CEO}|{CEO}[^.;]{{0,40}}?(?:appoint\w*|nimit\w*|utse\w*|utnäm\w*)", SUBSIDIARY),
    "layoffs": (r"change negotiations|muutosneuvottel\w*|yt-?neuvottel\w*|co-?operation negotiations|co-?determination negotiations"
                r"|employee negotiations|lay-?offs?\b|cut\w* (?:\w+ ){0,3}jobs|job (?:cuts|reductions)"
                r"|lomaut\w*|irtisano\w*|uppsägning\w*|\bvarsel\w*|personalminskning\w*|redundanc\w*|job cuts|henkilöstövähennyk\w*"
                r"|(?:workforce|headcount|personnel) reduction|reduc\w* (?:its |the )?(?:workforce|personnel|headcount)"
                r"|samarbetsförhandling\w*|omställningsförhandling\w*", CEO),
    "order": (r"\border(?:s|ed)?\b|\btilau\w*|\btilaa\b|beställ\w*|\bcontracts?\b|toimitussopimu\w*|\bawarded\b|to supply|\btoimitta\w*"
              r"|delivery agreement|framework agreement|puitesopimu\w*|ramavtal\w*|leveransavtal\w*|\bwins?\b[^.;]{0,40}(?:tender|deal)",
              r"order intake|order book|backlog|orderingång|orderstock|tilauskan\w*|tilauskertym\w*|saadut tilaukset|in order to|order of"),
    "acquisition": (r"\bacquir\w*|acquisition|\bosta(?:a|vat|minen)\b|yritysost\w*|yrityskaup\w*|\bhankkii\b(?!\W+(?:\w+\W+){0,2}rahoitu)"
                    r"|förvärv\w*|\bköper\b|\bmerger\b|\bmerges?\b|fuusio\w*|sulautu\w*|sammanslagning|combination",
                    r"own shares|omia osakkeit\w*|egna aktier|takaisinost\w*|treasury"),
    "divestment": (r"divest\w*|\bto sell\b|\bsells\b|\bselling\b|disposal|\bmyy\b|myyvät|myymään|\bluopuu\b|luopumi\w*|avyttr\w*"
                   r"|\bsäljer\b|försäljning av|realisoi\w*|carve-?out",
                   rf"tehtäv\w*|hallitu\w*|\bjäsen\w*|position|\bpost\b|own shares|omia osakkeit\w*|record|ennätys\w*|{CEO}"),
    "demerger": (r"demerg\w*|spin-?off|\bjakautu\w*|osittaisjakautu\w*|\bdelning\b|avknopp\w*|separate listing|erillislistau\w*"
                 r"|listaa\W+(?:\w+\W+){0,4}erikseen", None),
    "share_issue": (r"rights (?:issue|offering)|share issue|\w*osakeann?\w*|\w+emission\b|riktad emission|private placement"
                    r"|directed (?:share )?(?:issue|offering)|\bplacing\b|bookbuild\w*|convertible|vaihtovelkakirj\w*|konvertib\w*"
                    r"|share offering|offering of (?:new )?shares|merkintäoikeu\w*|teckningsrätt\w*|\bIPO\b|listautumisann?\w*"
                    r"|initial public offering", r"maksutt?o\w*|bonus issue|fondemission|without (?:payment|consideration)|vastikkeet\w*"
                    r"|split|itselleen|to the company itself"),
    "split_or_consolidation": (r"\bsplit\b|osakesplit\w*|maksutt?o\w* osakeann?\w*|bonus issue|fondemission|aktiesplit|share consolidation"
                               r"|osakkeiden yhdistämi\w*|sammanläggning\w*|consolidation of (?:the )?shares"
                               r"|osakkeiden lukumäärän (?:vähentämi|yhdistämi)\w*",
                               r"itselleen|to the company itself|osakeohjelm\w*|lisäosake\w*|osakepalkki\w*|share.based|incentive"
                               r"|kannustin\w*|share plan|suunnat\w*|directed"),  # a directed free issue pays an incentive plan
    "tender_offer": (r"tender offer|\w*ostotarjou\w*|uppköpserbjudande\w*|takeover|exchange offer\b|vaihtotarjou\w*|offentligt erbjudande"
                     r"|public (?:cash )?offer\b|recommended (?:cash |public )?offer\b|squeeze-?out|lunastusmenettel\w*|tvångsinlös\w*"
                     r"|delist\w*|avnotering\w*|listalta poist\w*",
                     r"\bnotes?\b|bonds?\b|joukkovelkakirj\w*|obligation\w*|capital securities|hybrid|takaisinost\w*|buy-?back|repurchase"
                     r"|girls"),
    "distress": (r"yrityssaneerau\w*|saneerausmenettel\w*|saneerausohjelm\w*|restructuring proceedings|konkurssi\w*|bankrupt\w*|insolven\w*"
                 r"|rekonstruktion\w*|\bkonkurs\w*|going concern|toiminnan jatkuvuu\w*|covenant\w*|kovenant\w*|\bwaiver\b|standstill"
                 r"|selvitystil\w*|liquidation|likvidation\w*|rahoitusneuvottel\w*|financing negotiations|velkojien|creditors?\b",
                 r"climate|ilmasto\w*"),
    "strategic_review": (r"strategic (?:review|options|alternatives|assessment)|strategis\w* (?:vaihtoeh\w*|arvio\w*|selvity\w*)"
                         r"|strategisk (?:översyn|utvärdering)|(?:explor|evaluat|assess|review)\w*\W+(?:\w+\W+){0,3}(?:options|alternatives)"
                         r"|selvittä\w*\W+(?:\w+\W+){0,4}vaihtoeh\w*|utvärdera\w*\W+(?:\w+\W+){0,3}alternativ\w*", None),
    "trial_or_approval": (r"\bphase (?:i{1,3}|[123])\w*|\bvaihe(?:en)? (?:i{1,3}|[123])\b|clinical|kliini\w*|klinisk\w*|\btrials?\b|study results"
                          r"|topline|\bFDA\b|\bEMA\b|\bCHMP\b|marketing authori[sz]ation|myyntilup\w*|regulatory approval"
                          r"|viranomaishyväksyn\w*|\bCE[ -]mark\w*|CE-merk\w*|breakthrough therapy|orphan drug|harvinaislääk\w*",
                          r"field trial|\b(?:LTE|4G|5G|IP|grid)\b|network\w*|exchange offer|tender offer|acquisition|merger|yrityskaup\w*|ostotarjou\w*"),
    "legal": (r"lawsuit|\bcourt\b|tuomioistui\w*|käräjäoikeu\w*|hovioikeu\w*|korkein oikeus|korkeimma\w* oikeu\w*|markkinaoikeu\w*"
              r"|arbitrat\w*|välimies\w*|claims? for damages|damages claim|vahingonkorvau\w*|skadestånd\w*|\bkanne\w*|\bstämning\w*"
              r"|\bfined?\b|\bsakko\w*|seuraamusmaksu\w*|investigation|\btutkinta\w*|esitutkin\w*|dispute|\briita\w*|\btvist\w*"
              r"|competition authorit\w*|kilpailu- ja kuluttajavira\w*|kilpailuvirasto|police|poliisi\w*|\brikos\w*|criminal|syyte\w*"
              r"|prosecut\w*|\båtal\w*|\bverdict\b|\bruling\b", r"strategic|strategis\w*|vaihtoeh\w*|options|alternatives"),
    "writedown": (r"impairment|arvonalentum\w*|write-?downs?|writes? down|alaskirj\w*|nedskrivning\w*"
                  r"|kirjaa\W+(?:\w+\W+){0,4}(?:tappio\w*|kulu\w*|varau\w*|arvonalent\w*|kertaluont\w*)|one-?off|kertaluonteis\w*"
                  r"|non-?recurring|\bprovisions?\b(?! of)|\bvarauks\w*|\bvaraus\b|credit loss\w*|luottotappi\w*|kreditförlust\w*|engångs\w*",
                  # "operating profit excluding non-recurring items" names a measure, not a charge
                  r"(?:excluding|excl\.?|ilman|before|exkl\w*|utan|adjusted for) (?:\w+ ){0,2}(?:non-?recurring|kertaluont\w*|one-?off|engångs\w*)"),
}.items()}


def tags(title: str) -> list[str]:
    """The event tags a release title carries, in the order of EVENTS."""
    return [name for name, (rx, unless) in EVENTS.items() if rx.search(title) and not (unless and unless.search(title))]

