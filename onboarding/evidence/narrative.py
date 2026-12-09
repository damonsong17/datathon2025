"""Deterministic, span-grounded extraction of facts from the client description.

Every sentence family observed in the training descriptions is written as a template. Matching a
template yields a ``Fact`` holding the raw slot strings and the character span inside its section,
so every extracted value can be traced back to the text. Slots that the generator sometimes leaves
empty (inheritance relationship, profession, year) accept the empty string so that a blank can be
reported instead of silently skipped. Text covered by no template is returned as residue.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

MACROS = {
    "P": r"(?:he|she|He|She)",
    "POS": r"(?:his|her|His|Her)",
    "OBJ": r"(?:him|her|he|she)",
    "REFL": r"(?:himself|herself)",
    "KID": r"(?:kids?|child(?:ren)?)",
    "BEFORE": r"(?:Before|Until)",
    "PP": r"(?:he|she|his|her|He|She|His|Her)",
}

_ITEM = r"[^,\n]+? +located +in +[^,\n]+?, +valued +at +approximately +\d[\d,]*(?:\.\d+)? +[^\s,]+?"

_NAMEISH = r"(?:(?!\.\s)[^\n])+?"
SLOTS = {
    "NAME": rf"(?P<name>{_NAMEISH})",
    "FIRST": rf"(?P<first>{_NAMEISH})",
    "SPOUSE": rf"(?P<spouse>{_NAMEISH}|)",
    "AGE": r"(?P<age>\d{1,3})",
    "YEARS": r"(?P<years>\d{1,3})",
    "N": r"(?P<n>\d{1,2})",
    "YEAR": r"(?P<year>\d{4})",
    "YEAR?": r"(?P<year>\d{4}|)",
    "START": r"(?P<start>\d{4})",
    "END": r"(?P<end>\d{4})",
    "AMOUNT": r"(?P<amount>\d[\d,]*(?:\.\d+)?)",
    "CUR": r"(?P<cur>[^\s,]*?)",
    "COUNTRY": r"(?P<country>[^\n]+?)",
    "POSITION": r"(?P<position>[^\n]+?)",
    "COMPANY": r"(?P<company>[^\n]+?)",
    "SCHOOL": r"(?P<school>[^\n]+?)",
    "UNI": r"(?P<uni>[^\n]+?)",
    "STATUS": r"(?P<status>[a-z]+)",
    "PTYPE": r"(?P<ptype>[^\n]*?)",
    "LOC": r"(?P<loc>[^\n]*?)",
    "REL": r"(?P<rel>[^\n,]*?)",
    "PROF": r"(?P<prof>[^\n]*?)",
    "CITY": r"(?P<city>[^\n]+?)",
    "NAMES": r"(?P<names>[^\n]+?)",
    "LOCS": r"(?P<locs>[^\n]+?)",
    "ITEMS": rf"(?P<items>{_ITEM}(?:, +{_ITEM})*)",
    "RANGE": r"from (?P<start>\d{4}) +(?:to +(?P<end>\d{4})|till +(?P<till>now|retirement)|until +(?:(?:his|her) +)?(?P<until>retirement))",
    "RANGE_CAP": r"From (?P<start>\d{4}) +(?:to +(?P<end>\d{4})|till +(?P<till>now|retirement))",
}

TEMPLATES: List[Tuple[str, str]] = [
    # identity, age and career length (Summary Note, Occupation History)
    ("age_country", "{NAME} is a {AGE} year old and comes from {COUNTRY}."),
    ("age_position", "{NAME} is a {AGE} year old {POSITION} from {COUNTRY}."),
    ("age_retired", "{NAME} is a {AGE} year old retired {POSITION} from {COUNTRY}."),
    ("experience", "With a career spanning nearly {YEARS} years, {NAME} has established {REFL} as a key player in the industry."),
    ("experience", "Having worked for over {YEARS} years, {NAME} brings a wealth of experience and expertise to {POS} current role."),
    ("experience", "{NAME} is a seasoned professional with over {YEARS} years of experience."),
    # relationship-manager sentences (name mentions only)
    ("rm", "{NAME} and the RM met at a networking event in {CITY}."),
    ("rm", "{NAME} and the RM were introduced at an art auction in {CITY}."),
    ("rm", "The RM was introduced to {NAME} at a corporate retreat in {CITY}."),
    ("rm", "The RM first encountered {NAME} at a golf tournament in {CITY}."),
    ("rm", "The RM first met {NAME} at a wine tasting event in {CITY}."),
    ("rm", "{NAME} and the RM were introduced at a charity run in {CITY}."),
    ("rm", "The RM first encountered {NAME} on a skiing trip in the {CITY}."),
    ("rm", "{NAME} and the RM crossed paths at a mutual friend's dinner party in {CITY}."),
    ("rm", "{NAME} and the RM were introduced at a gourmet food festival in {CITY}."),
    ("rm", "{NAME} and the RM crossed paths at a tech conference in {CITY}."),
    ("rm", "The RM met {NAME} during a business conference in {CITY}."),
    ("rm", "The RM first met {NAME} at a luxury car show in {CITY}."),
    ("rm", "{NAME} and the RM met at a financial seminar in {CITY}."),
    ("rm", "The RM is {NAME}'s brother-in-law, having married {POS}'s sister."),
    ("rm", "The Relationship Manager (RM) first met {NAME} at a charity gala in {CITY}."),
    ("rm", "The RM met {NAME} at a yacht party in {CITY}."),
    ("rm", "{NAME} and the RM are cousins, having grown up together in {CITY}."),
    ("rm", "{NAME} and the RM are childhood friends, having attended the same schools and shared many life experiences."),
    ("rm", "The RM has known {NAME} since childhood, as their families have been close friends for many years."),
    ("rm", "The RM is a close family friend of {NAME}'s parents, having known {OBJ} since birth."),
    # family
    ("marital", "{NAME} is currently {STATUS}."),
    ("married", "{NAME} is married to {SPOUSE}."),
    ("married", "{NAME} and {SPOUSE} tied the knot in {YEAR}."),
    ("married", "{NAME} and {SPOUSE} have been married since {YEAR}."),
    ("married", "{NAME} has been happily married to {SPOUSE} since {YEAR}."),
    ("children_none", "{P} does not have any children."),
    ("children_none", "They do not have any children."),
    ("children", "{P} has {N} {KID} called {NAMES}."),
    ("children", "They are proud parents of {N} {KID}: {NAMES}."),
    ("children", "Together they have {N} {KID} called {NAMES}."),
    ("children", "{FIRST} and {SPOUSE} have {N} {KID}, named {NAMES}."),
    ("children_one", "(?:Their|His|Her) child is named {NAMES}."),
    ("children_list", "(?:Their|His|Her) children are named {NAMES}."),
    # secondary school
    ("secondary", "In {YEAR}, {FIRST} graduated from {SCHOOL} with a secondary school diploma."),
    ("secondary", "{FIRST} obtained {POS} secondary school diploma from {SCHOOL} in {YEAR}."),
    ("secondary", "{FIRST} completed {POS} secondary education at {SCHOOL} in {YEAR}."),
    ("secondary", "{FIRST} graduated from {SCHOOL} in {YEAR}."),
    ("secondary", "{FIRST} earned {POS} secondary school diploma from {SCHOOL} in {YEAR}."),
    ("secondary", "In {YEAR}, {FIRST} finished {POS} secondary school education at {SCHOOL}."),
    ("secondary", "{FIRST} finished secondary school at {SCHOOL} in {YEAR}."),
    ("secondary", "{FIRST} received {POS} secondary school diploma from {SCHOOL} in {YEAR}."),
    # higher education
    ("degree", "After that, {P} went on to study at {UNI} until {YEAR}."),
    ("degree", "Additionally, {P} went on to study at {UNI} until {YEAR}."),
    ("degree", "{FIRST} attended {UNI} and graduated in {YEAR}."),
    ("degree", "{P} then attended {UNI}, which {P} graduated in {YEAR}."),
    ("degree", "{FIRST} completed {POS} university studies at {UNI} in {YEAR}."),
    ("degree", "{FIRST} received {POS} degree from {UNI} in {YEAR}."),
    ("degree", "{FIRST} graduated from {UNI} in {YEAR}, completing {POS} higher education."),
    ("degree", "{FIRST} finished {POS} studies at {UNI} in {YEAR}."),
    ("degree", "{FIRST} earned {POS} degree from {UNI} in {YEAR}."),
    ("degree", "{FIRST} completed {POS} university education at {UNI} in {YEAR}."),
    ("degree", "In {YEAR}, {FIRST} graduated from {UNI} with a degree."),
    ("degree", "{FIRST} pursued higher education at {UNI}, graduating in {YEAR}."),
    ("degree", "Moreover {P} completed {POS} extra university education at {UNI} in {YEAR}."),
    ("degree", "In {YEAR}, {P} received extra education and graduated from {UNI} with an additional degree."),
    ("degree", "On top of that {P} then attended {UNI}, where {P} graduated in {YEAR}."),
    ("degree", "{FIRST} earned {POS} additionally degree from {UNI} in {YEAR}."),
    ("degree", "{P} also pursued further higher education at {UNI}, graduating in {YEAR}."),
    ("degree", "{P} pursued addtionally further eduaction by attending {UNI} and graduating in {YEAR}."),
    # employment
    ("no_career", "{NAME} did not start {POS} professional career yet."),
    ("job", "In {START}, {NAME} started working as a {POSITION} at {COMPANY}, marking the beginning of {POS} successful career."),
    ("job", "{NAME} began {POS} professional journey as a {POSITION} at {COMPANY} in {START}, laying the foundation for future success."),
    ("job", "{NAME}'s first role was as a {POSITION} at {COMPANY}, where {P} worked diligently {RANGE} to establish a strong reputation."),
    ("job", "At {COMPANY}, {NAME} held the position of {POSITION} {RANGE}, developing essential skills in the field."),
    ("job", "{NAME} launched {POS} career as a {POSITION} at {COMPANY}, where {P} gained valuable experience {RANGE}."),
    ("job", "In {START}, {P} moved to {COMPANY} to work as a {POSITION}, applying {POS} knowledge to achieve outstanding performance."),
    ("job", "After gaining experience, {P} took on the role of {POSITION} at {COMPANY} in {START}, further expanding {POS} skill set."),
    ("job", "{P} then transitioned to {COMPANY} as a {POSITION}, leveraging {POS} expertise to drive results {RANGE}."),
    ("job", "{POS} subsequent role was as a {POSITION} at {COMPANY}, where {P} continued to grow professionally {RANGE}."),
    ("job", "In {START}, {P} joined {COMPANY} as a {POSITION}, taking on new challenges and responsibilities that helped {OBJ} grow both personally and professionally."),
    ("job", "At {COMPANY}, {P} held the position of {POSITION} {RANGE}, making significant contributions to the organization."),
    ("job_duration", "{P} spent {YEARS} years working as a {POSITION} at {COMPANY}, refining {POS} expertise and building a strong network."),
    ("job", "{RANGE_CAP}, {P} served as a {POSITION} at {COMPANY}, solidifying {POS} position as a leader in the industry."),
    ("job", "{POS} tenure as a {POSITION} at {COMPANY} {RANGE} was marked by significant achievements and a deepening understanding of the field."),
    ("job", "{PP} appointment as a {POSITION} at {COMPANY} in {START} marked a significant milestone in {POS} career, as {P} took on increasingly complex challenges and delivered exceptional results."),
    ("job", "At {COMPANY}, {P} worked as a {POSITION} {RANGE}, focusing on strategic initiatives and team collaboration."),
    ("job", "In {START}, {P} transitioned to {COMPANY} to take on the position of {POSITION}, capitalizing on {POS} expertise to propel business growth."),
    ("job_after", "After {YEARS} years of dedication, {P} assumed the role of {POSITION} at {COMPANY} in {START}, spearheading high-profile projects and mentoring junior colleagues."),
    ("job", "{P} worked as a {POSITION} at {COMPANY} {RANGE}, playing a pivotal role in shaping the company's vision and strategy."),
    ("job", "{POS} next role was as a {POSITION} at {COMPANY}, where {P} applied {POS} extensive experience to drive innovation {RANGE}."),
    ("job_since", "Since joining {COMPANY} as a {POSITION} in {START}, {P} has established {REFL} as a respected authority, fostering collaboration and pushing boundaries to achieve groundbreaking results."),
    ("job_since", "Currently, {P} serves as a {POSITION} at {COMPANY}, continuing to make meaningful contributions to the industry since {START}."),
    ("job_since", "{P} has been a {POSITION} at {COMPANY} since {START}, consistently demonstrating {POS} ability to adapt, innovate, and thrive in an ever-changing environment."),
    ("job_since", "{POS} current role as a {POSITION} at {COMPANY}, which {P} has held since {START}, reflects {POS} enduring passion for the field and {POS} unwavering dedication to making a lasting impact."),
    ("job_since", "As a {POSITION} at {COMPANY} since {START}, {P} remains committed to excellence, driving progress and inspiring others through {POS} remarkable leadership."),
    ("job_retired", "{BEFORE} retiring, {NAME} worked as a {POSITION} at {COMPANY} from {START} to {END}."),
    ("job_retired", "{BEFORE} retiring, {NAME} served as a {POSITION} at {COMPANY}, contributing significantly from {START} to {END}."),
    ("job", "{P} held the position of {POSITION} at {COMPANY} {RANGE}."),
    ("job", "{NAME} concluded {POS} career as a {POSITION} at {COMPANY}, where {P} worked {RANGE}."),
    ("job_retired", "{NAME} retired after holding the position of {POSITION} at {COMPANY} from {START} to {END}."),
    # savings
    ("savings", "{P} managed to save approximately {AMOUNT} {CUR} from {POS} earnings at all companies."),
    ("savings", "During {POS} work, {P} focused on financial growth, making diverse investments and ultimately saving {AMOUNT} {CUR}."),
    ("savings", "Throughout {POS} career, {P} saved {AMOUNT} {CUR}, investing in various assets to grow {POS} wealth."),
    ("savings", "While working, {P} saved {AMOUNT} {CUR}, which {P} used to build a diversified investment portfolio."),
    ("savings_none", "{P} did not save any money from {POS} earnings."),
    ("savings_none", "{P} did not manage to save any money during {POS} career."),
    ("savings_none", "{P} did not have any savings to invest in financial markets."),
    # real estate
    ("property", "{P} owns {PTYPE} in {LOC}, where {P} resides. It is worth {AMOUNT} {CUR}."),
    ("property", "{P} has {PTYPE} located in {LOC}, worth {AMOUNT} {CUR}."),
    ("property", "{P} purchased {PTYPE} in {LOC}, where {P} spends {POS} holidays. It is valued at {AMOUNT} {CUR}."),
    ("property", "In addition to {POS} primary residence, {P} owns {PTYPE} in {LOC} worth {AMOUNT} {CUR}."),
    ("property", "On top of that {P} inherited a beautiful {PTYPE} in {LOC}, which could be used as a weekend getaway. It is valued at {AMOUNT} {CUR}."),
    ("property", "Moreover, {P} has invested in additional property in {LOC}, giving possiblity for generating additional income. The {PTYPE} is valued at {AMOUNT} {CUR}."),
    ("property_novalue", "{P} owns {PTYPE} in {LOC}, where {P} resides."),
    ("property_novalue", "{P} purchased {PTYPE} in {LOC}, where {P} spends {POS} holidays."),
    ("property_novalue", "On top of that {P} inherited a beautiful {PTYPE} in {LOC}, which could be used as a weekend getaway."),
    ("property_novalue", "Moreover, {P} has invested in additional property in {LOC}, giving possiblity for generating additional income."),
    ("property_list", "{P} owns {N} exceptional properties: {ITEMS}."),
    ("property_locations", "This impressive collection showcases {POS} flair for luxury living and investment prowess, with a notable presence in {LOCS}."),
    ("property_total", "{P} has invested in several rental properties across various locations, generating additional income. The properties are valued at {AMOUNT} {CUR}."),
    ("property_count", "{POS} remarkable portfolio comprises {N} stunning properties."),
    ("property_locations", "Situated in prime locations across {LOCS}, these assets demonstrate their sophisticated understanding of real estate investments and high-end lifestyle preferences."),
    ("property_none", "Client does not have any properties."),
    # inheritance
    ("inheritance", "In addition to {POS} career success, {P} also received an inheritance of {AMOUNT} {CUR} from {POS} late {REL}, a renowned {PROF}, in {YEAR?}."),
    ("inheritance", "Following the passing of {POS} {REL}, a successful {PROF}, {P} received an inheritance of {AMOUNT} {CUR} in {YEAR?}, which {P} has used to secure {POS} financial future."),
    ("inheritance", "{P} inherited a significant sum of {AMOUNT} {CUR} from {POS} {REL}, a respected {PROF}, in {YEAR?}, which {P} has wisely invested."),
    ("inheritance", "{P} inherited {AMOUNT} {CUR} from {POS} {REL}, a well-known {PROF}, in {YEAR?}, allowing {OBJ} to expand {POS} investment portfolio."),
    ("inheritance", "In {YEAR?}, {P} received an inheritance of {AMOUNT} {CUR} from {POS} late {REL}, who was a prominent {PROF}, and has since invested it in various assets."),
    ("inheritance_none", "{P} does not have any inheritances."),
    # investment attitude statements
    ("attitude:risk_high", "{P} is not pushed back by high-risk investments and is willing to explore them."),
    ("attitude:risk_high", "{P} is not afraid to take risks in pursuit of higher returns."),
    ("attitude:risk_high", "{P} is willing to take calculated risks in pursuit of higher returns."),
    ("attitude:risk_high", "{P} is open to exploring high-risk investment opportunities."),
    ("attitude:risk_low", "{P} has a low risk tolerance and prefers to invest in safer assets."),
    ("attitude:risk_low", "{P} is risk-averse and prefers to invest in safer assets."),
    ("attitude:risk_low", "{P} is cautious about taking risks and prefers to invest in stable assets."),
    ("attitude:experience_low", "{P} is still learning about investment strategies and market dynamics."),
    ("attitude:experience_low", "{P} is still learning about the complexities of financial markets and investment strategies."),
    ("attitude:experience_low", "{P} is cautious about investing and prefers to seek professional advice before making decisions."),
    ("attitude:experience_low", "{P} is not confident in {POS} investment decisions and prefers to seek professional advice."),
    ("attitude:experience_high", "{P} feels confident investing {POS} money and researching financial markets to make informed decisions."),
    ("attitude:experience_high", "{P} takes pride in {POS} ability to analyze market trends and make strategic investment choices."),
    ("attitude:experience_high", "{P} enjoys exploring investment opportunities and feels assured in {POS} ability to grow {POS} wealth."),
    # client summary name mentions
    ("summary_name", "In summary, {FIRST} has demonstrated a strong work ethic and financial acumen, positioning them well for the future."),
    ("summary_name", "The RM is very happy to have {FIRST} as a customer and is looking forward to a long and successful cooperation."),
    ("summary_name", "The RM is committed to helping {FIRST} achieve financial success and security as {P} embarks on {POS} professional journey."),
    ("summary_name", "The RM is excited to help {FIRST} navigate the challenges of starting a career and building a strong financial foundation."),
]

FILLERS = [
    r"{P} is known for {POS} strategic thinking and ability to drive results.",
    r"{P} has a diverse background, having worked in various capacities and gained extensive knowledge in the field.",
    r"(?:They|Their|This) [^\n]*?.",
    r"[^\n]*?Julius Baer[^\n]*?.",
    r"Given the client's impressive career history and financial discipline, we are confident in {POS} ability to achieve financial success and security.",
    r"The RM knows the client very well and is a good friend of the entire family.",
    r"In light of the above, we are optimistic about the client's financial future and career progression and are eager to welcome {OBJ} as a new client.",
    r"Based on the information provided, we are excited about the client's financial journey and look forward to supporting {OBJ} in achieving {POS} financial goals.",
    r"In conclusion, we are confident in the client's financial stability and future prospects.",
    r"The RM is looking forward to supporting the client in building a successful career and achieving financial stability.",
]

_TOKEN = re.compile(r"\{([A-Z_?]+)\}")
_ANCHOR = r"(?:^|(?<=[.\n])[ \t]*)"


def _compile(template: str, filler: bool = False, overrides: Optional[Dict[str, str]] = None) -> re.Pattern:
    parts = []
    pos = 0
    for match in _TOKEN.finditer(template):
        literal = template[pos : match.start()]
        parts.append(_literal(literal, filler))
        token = match.group(1)
        if overrides and token.lower().rstrip("?") in overrides:
            value = overrides[token.lower().rstrip("?")]
            parts.append(re.escape(value).replace(r"\ ", r"\s+").replace(" ", r"\s+"))
        elif token in MACROS:
            parts.append(MACROS[token])
        elif token in SLOTS:
            parts.append(SLOTS[token])
        else:
            raise ValueError(f"unknown token {token} in {template!r}")
        pos = match.end()
    parts.append(_literal(template[pos:], filler))
    body = "".join(parts)
    if filler:
        body = body.replace(r"[^\n]*?", r"(?:(?!\.\s)[^\n])*?")
    if body.endswith(r"\."):
        body = body[: -len(r"\.")] + r"(?<!St)\."
    return re.compile(_ANCHOR + body + r"(?=\s|$|[A-ZÀ-Ý])", re.MULTILINE)


def _literal(text: str, raw: bool) -> str:
    if raw:
        out = text
        if out.endswith("."):
            out = out[:-1] + r"\."
        return out.replace(" ", r"\s+")
    pieces = re.split(r"(\(\?:[^)]*\))", text)
    out = []
    for piece in pieces:
        if piece.startswith("(?:"):
            out.append(piece)
        else:
            out.append(re.escape(piece).replace(r"\ ", r"\s+").replace(" ", r"\s+"))
    return "".join(out)


COMPILED = [(kind, template, _compile(template)) for kind, template in TEMPLATES]
COMPILED_FILLERS = [_compile(f, filler=True) for f in FILLERS]
SPECIFICITY = {template: len(_TOKEN.sub("", template)) for _, template in TEMPLATES}


@dataclass
class Fact:
    kind: str
    section: str
    span: Tuple[int, int]
    text: str
    slots: Dict[str, str]
    template: str

    def slot_span(self, name: str) -> Optional[List[int]]:
        return self._slot_spans.get(name) if hasattr(self, "_slot_spans") else None


@dataclass
class Parsed:
    facts: List[Fact] = field(default_factory=list)
    residue: List[Tuple[str, Tuple[int, int], str]] = field(default_factory=list)
    sections: Dict[str, str] = field(default_factory=dict)

    def of(self, *kinds: str) -> List[Fact]:
        return [f for f in self.facts if f.kind in kinds or any(f.kind.startswith(k + ":") for k in kinds)]


def _select(candidates: List[Tuple[int, int, int, object]]) -> List[Tuple[int, int, int, object]]:
    candidates.sort(key=lambda c: (c[0], -c[2], -(c[1] - c[0])))
    chosen = []
    cursor = -1
    for cand in candidates:
        if cand[0] >= cursor:
            chosen.append(cand)
            cursor = cand[1]
    return chosen


_CACHE: Dict[int, Tuple[Dict[str, str], Parsed]] = {}


def parse_description(description: Dict[str, str]) -> Parsed:
    """Parse once per description object; the cache is keyed by identity and checked for equality."""
    key = id(description)
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is description:
        return hit[1]
    parsed = _parse(description)
    if len(_CACHE) > 50000:
        _CACHE.clear()
    _CACHE[key] = (description, parsed)
    return parsed


def _parse(description: Dict[str, str]) -> Parsed:
    parsed = Parsed(sections=dict(description))
    for section, text in description.items():
        if not isinstance(text, str):
            continue
        candidates = []
        for kind, template, pattern in COMPILED:
            for m in pattern.finditer(text):
                start = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
                candidates.append((start, m.end(), SPECIFICITY[template], (kind, template, m)))
        for pattern in COMPILED_FILLERS:
            for m in pattern.finditer(text):
                start = m.start() + (len(m.group(0)) - len(m.group(0).lstrip()))
                candidates.append((start, m.end(), 0, ("filler", "", m)))
        covered = []
        for start, end, _, (kind, template, m) in _select(candidates):
            covered.append((start, end))
            if kind == "filler":
                continue
            slots = {k: v for k, v in m.groupdict().items() if v is not None}
            fact = Fact(kind=kind, section=section, span=(start, end), text=text[start:end], slots=slots, template=template)
            fact._slot_spans = {k: [m.start(k), m.end(k)] for k, v in m.groupdict().items() if v is not None}
            parsed.facts.append(fact)
        cursor = 0
        for start, end in sorted(covered) + [(len(text), len(text))]:
            gap = text[cursor:start]
            if gap.strip():
                offset = cursor + (len(gap) - len(gap.lstrip()))
                parsed.residue.append((section, (offset, offset + len(gap.strip())), gap.strip()))
            cursor = max(cursor, end)
    return parsed


def verify(fact: "Fact", overrides: Dict[str, str]) -> bool:
    """True when the sentence also matches its template with the given values written into the slots.

    Resolves slot boundaries that a non-greedy slot cannot (for example an employer name that itself
    contains a comma followed by the client's name).
    """
    if not fact.template or any(v in (None, "") for v in overrides.values()):
        return False
    pattern = _compile(fact.template, overrides={k: str(v) for k, v in overrides.items()})
    return pattern.search(fact.text) is not None


PROPERTY_ITEM = re.compile(
    r"(?P<ptype>[^,]+?) located in (?P<loc>[^,]+?), valued at approximately (?P<amount>\d[\d,]*(?:\.\d+)?) (?P<cur>[^\s,]+?)(?=,|\.?$)"
)


def split_property_items(items: str) -> List[Dict[str, str]]:
    return [m.groupdict() for m in PROPERTY_ITEM.finditer(items.strip())]


def split_names(names: str) -> List[str]:
    text = names.strip().rstrip(".")
    parts = re.split(r",\s*|\s+and\s+", text)
    return [p.strip() for p in parts if p.strip()]
