"""Typed checks that turn a client record into evidence items.

Structured checks compare fields across passport, profile and account form, validate formats,
vocabularies and internal sums. Narrative checks compare span-grounded facts from the description
with the profile. Every item names both sources, their normalised values and the comparison used,
and carries one outcome: contradiction, invalid, absent, ambiguous or consistent.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from ..data import ClientRecord
from ..decision import Evidence, Source
from .narrative import Fact, Parsed, parse_description, split_names, split_property_items, verify
from .normalize import age_on, amounts_equal, fold, norm_text, parse_amount, parse_date

PASSPORT_NUMBER_RE = re.compile(r"^[A-Z]{2}\d{7}$")
PASSPORT_LIKE_RE = re.compile(r"^(?=.*\d)[A-Z0-9]{6,}$")
EMAIL_RE = re.compile(r"^[A-Za-z0-9_.+-]+@[A-Za-z0-9-]+\.[A-Za-z0-9-.]+$")
NULLABLE = {"middle_name", "end_year"}
CATEGORICAL_FIELDS = [
    ("passport", "gender"),
    ("client_profile", "gender"),
    ("client_profile", "marital_status"),
    ("client_profile", "investment_risk_profile"),
    ("client_profile", "investment_horizon"),
    ("client_profile", "investment_experience"),
    ("client_profile", "type_of_mandate"),
    ("client_profile", "currency"),
    ("account_form", "currency"),
    ("client_profile", "inheritance_details.relationship"),
    ("client_profile", "real_estate_details[].property type"),
]
ATTITUDE_CUES = [
    ("risk_low", re.compile(r"not comfortable with high[- ]risk|risk[- ]averse|low risk tolerance|(?:safer|safe|stable|low[- ]risk) (?:assets|investments)|cautious about (?:taking )?risks?|avoids? risks?", re.I)),
    ("risk_high", re.compile(r"(?:not afraid|willing|open|eager|keen|happy) to (?:take|explore|exploring)\b.*\brisks?|high[- ]risk (?:investments?|opportunities)|calculated risks|pursuit of higher returns|not pushed back by high[- ]risk", re.I)),
    ("experience_low", re.compile(r"still learning|not confident|lacks? (?:experience|confidence)|seeks? professional advice|prefers to seek (?:professional )?advice|new to investing|limited (?:experience|knowledge)", re.I)),
    ("experience_high", re.compile(r"(?:strong|deep|solid|thorough) understanding of (?:the )?financial markets|confiden(?:t|ce) in (?:managing|investing|making)|feels confident|takes pride in .*ability|analy[sz]e market trends|feels assured|experienced investor", re.I)),
]
RISK_HIGH = {"considerable", "high"}
RISK_LOW = {"low", "moderate"}
EXPERIENCE_HIGH = {"experienced", "expert"}
EXPERIENCE_LOW = {"inexperienced"}


@dataclass
class Fitted:
    reference_date: date = date(2025, 4, 1)
    vocab: Dict[str, List[str]] = field(default_factory=dict)
    country_code: Dict[str, str] = field(default_factory=dict)
    country_nationality: Dict[str, str] = field(default_factory=dict)
    domicile_currency: Dict[str, str] = field(default_factory=dict)
    passport_validity_years: Dict[str, List[int]] = field(default_factory=dict)
    savings_ratio_bound: Optional[float] = None

    @property
    def reference_year(self) -> int:
        return self.reference_date.year

    def as_dict(self) -> Dict:
        return {
            "reference_date": self.reference_date.isoformat(),
            "vocab": self.vocab,
            "country_code": self.country_code,
            "country_nationality": self.country_nationality,
            "domicile_currency": self.domicile_currency,
            "passport_validity_years": self.passport_validity_years,
            "savings_ratio_bound": self.savings_ratio_bound,
        }


SAVINGS_MARGIN = 1.1


def validity_years(issue: Optional[date], expiry: Optional[date]) -> Optional[int]:
    """Whole years N when expiry is exactly N years after issue minus one day, else None."""
    if not issue or not expiry:
        return None
    for years in range(1, 31):
        if _birthday(issue, issue.year + years) - timedelta(days=1) == expiry:
            return years
    return None


def earned_income(cp: dict, reference_year: int) -> Optional[float]:
    total = 0.0
    for job in cp.get("employment_history") or []:
        start, salary = job.get("start_year"), job.get("salary")
        if not isinstance(start, int) or not isinstance(salary, (int, float)):
            return None
        end = job.get("end_year") if isinstance(job.get("end_year"), int) else reference_year
        total += max(end - start, 0) * salary
    return total


def _values(doc: dict, path: str) -> List[Any]:
    if path.endswith("]") or "[]." in path:
        head, tail = path.split("[].", 1)
        return [item.get(tail) for item in doc.get(head) or [] if isinstance(item, dict)]
    if "." in path:
        head, tail = path.split(".", 1)
        sub = doc.get(head)
        return [sub.get(tail)] if isinstance(sub, dict) and tail in sub else []
    return [doc.get(path)] if path in doc else []


def fit_conventions(records: Dict[str, ClientRecord], labels: Dict[str, str], min_count: int = 3) -> Fitted:
    """Learn the narrative reference date (label-free) and controlled vocabularies and lookups (train Accepts)."""
    events: Dict[date, int] = defaultdict(int)
    for rec in records.values():
        birth = parse_date(rec.client_profile.get("birth_date"))
        if not birth:
            continue
        for f in parse_description(rec.client_description).of("age_country", "age_position", "age_retired"):
            age = int(f.slots["age"])
            events[_birthday(birth, birth.year + age)] += 1
            events[_birthday(birth, birth.year + age + 1)] -= 1
    best, best_day, running = -1, date(2025, 4, 1), 0
    for day in sorted(events):
        running += events[day]
        if running > best:
            best, best_day = running, day
    accepts = [records[c] for c, lab in labels.items() if lab == "Accept"]
    vocab = {}
    for doc, path in CATEGORICAL_FIELDS:
        counts = Counter(v for rec in accepts for v in _values(rec.doc(doc), path) if isinstance(v, str) and v)
        vocab[f"{doc}.{path}"] = sorted(v for v, n in counts.items() if n >= min_count)

    def mapping(pairs_iter: Iterable[Tuple[str, str]]) -> Dict[str, str]:
        table: Dict[str, Counter] = defaultdict(Counter)
        for key, value in pairs_iter:
            if key and value:
                table[key][value] += 1
        out = {}
        for key, counts in table.items():
            value, n = counts.most_common(1)[0]
            if n >= min_count and n / sum(counts.values()) >= 0.95:
                out[key] = value
        return out

    validity: Dict[str, Counter] = defaultdict(Counter)
    ratios = []
    for r in accepts:
        years = validity_years(parse_date(r.passport.get("passport_issue_date")), parse_date(r.passport.get("passport_expiry_date")))
        if years and r.passport.get("country"):
            validity[r.passport["country"]][years] += 1
        earned = earned_income(r.client_profile, best_day.year)
        savings = (r.client_profile.get("aum") or {}).get("savings")
        if earned and isinstance(savings, (int, float)):
            ratios.append(savings / earned)
    return Fitted(
        reference_date=best_day,
        vocab=vocab,
        country_code=mapping((r.passport.get("country"), r.passport.get("country_code")) for r in accepts),
        country_nationality=mapping((r.passport.get("country"), r.passport.get("nationality")) for r in accepts),
        domicile_currency=mapping((r.client_profile.get("country_of_domicile"), r.client_profile.get("currency")) for r in accepts),
        passport_validity_years={k: sorted(y for y, n in v.items() if n >= min_count) for k, v in sorted(validity.items())},
        savings_ratio_bound=round(max(ratios) * SAVINGS_MARGIN, 4) if ratios else None,
    )


def _birthday(birth: date, year: int) -> date:
    try:
        return birth.replace(year=year)
    except ValueError:
        return date(year, 3, 1)


def _src(doc: str, path: str, value: Any, normalised: Any = None) -> Source:
    return Source(doc=doc, field=path, value=value, normalised=normalised)


def _nsrc(fact: Fact, slot: str, normalised: Any = None) -> Source:
    spans = getattr(fact, "_slot_spans", {})
    return Source(
        doc="client_description",
        field=f"{fact.section} > {slot}",
        value=fact.slots.get(slot, fact.text if slot == "statement" else None),
        normalised=normalised,
        span=spans.get(slot) or list(fact.span),
    )


class Collector:
    def __init__(self) -> None:
        self.items: List[Evidence] = []

    def add(self, check: str, outcome: str, comparison: str, sources: Sequence[Source], detail: str = "") -> None:
        self.items.append(Evidence(check=check, outcome=outcome, comparison=comparison, sources=list(sources), detail=detail))

    def compare(self, check: str, comparison: str, a: Source, b: Source, equal: Optional[bool], detail: str = "") -> None:
        if equal is None:
            self.add(check, "absent", comparison, [a, b], detail)
        elif not equal and comparison.startswith("amount") and a.normalised in (None, "None"):
            self.add(check, "ambiguous", comparison + "; the stated amount could not be parsed", [a, b], detail)
        else:
            self.add(check, "consistent" if equal else "contradiction", comparison, [a, b], detail)


def _text_equal(a: Any, b: Any) -> Optional[bool]:
    if a in (None, "") or b in (None, ""):
        return None
    return norm_text(a) == norm_text(b)


def _passport_candidates(value: Any) -> Tuple[List[str], bool]:
    items = value if isinstance(value, list) else [value]
    found = [str(v).strip() for v in items if isinstance(v, str) and PASSPORT_LIKE_RE.match(str(v).strip().upper())]
    return found, isinstance(value, list)


def _decode_mrz(lines: Any) -> Optional[Dict[str, str]]:
    if not isinstance(lines, list) or len(lines) != 2 or not all(isinstance(x, str) for x in lines):
        return None
    l1, l2 = lines
    if not l1.startswith("P<") or len(l1) < 5:
        return None
    code = l1[2:5]
    names = l1[5:].rstrip("<")
    last, _, given = names.partition("<<")
    given_parts = [g for g in given.split("<") if g]
    number = l2[:9].rstrip("<")
    return {
        "country_code": code,
        "last_name": last.replace("<", " "),
        "first_name": given_parts[0] if given_parts else "",
        "middle_name": " ".join(given_parts[1:]),
        "passport_number": number,
        "nationality_code": l2[9:12],
        "birth_yymmdd": l2[12:18],
    }


def structured_checks(rec: ClientRecord, fitted: Fitted, c: Collector) -> None:
    p, cp, af = rec.passport, rec.client_profile, rec.account_form

    for doc_name, doc in (("passport", p), ("client_profile", cp), ("account_form", af)):
        for key, value in doc.items():
            if key in NULLABLE:
                continue
            if value is None or (isinstance(value, str) and not value.strip()):
                c.add(f"complete.{doc_name}.{key}", "absent", "mandatory field is empty", [_src(doc_name, key, value)])
            elif isinstance(value, dict):
                for sub, v in value.items():
                    if v is None or (isinstance(v, str) and not v.strip()):
                        c.add(f"complete.{doc_name}.{key}", "absent", "mandatory field is empty", [_src(doc_name, f"{key}.{sub}", v)])
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, dict):
                        for sub, v in item.items():
                            if sub not in NULLABLE and (v is None or (isinstance(v, str) and not v.strip())):
                                c.add(f"complete.{doc_name}.{key}", "absent", "mandatory field is empty", [_src(doc_name, f"{key}[{i}].{sub}", v)])

    numbers = {}
    for doc_name, doc in (("passport", p), ("client_profile", cp), ("account_form", af)):
        found, was_list = _passport_candidates(doc.get("passport_number"))
        numbers[doc_name] = (found[0] if found else None, was_list, doc.get("passport_number"))
    base = numbers["passport"][0]
    for doc_name in ("client_profile", "account_form"):
        value, was_list, raw = numbers[doc_name]
        note = "field holds several values; the passport-like element is compared" if was_list else ""
        c.compare(
            "identity.passport_number",
            "identity: exact passport number",
            _src("passport", "passport_number", numbers["passport"][2], base),
            _src(doc_name, "passport_number", raw, value),
            None if value is None or base is None else value == base,
            note,
        )
    if base is not None and not PASSPORT_NUMBER_RE.match(base):
        c.add("identity.passport_number_format", "invalid", "two letters followed by seven digits", [_src("passport", "passport_number", base)])

    mrz = _decode_mrz(p.get("passport_mrz"))
    if mrz is None:
        c.add("identity.mrz", "invalid", "two MRZ lines starting with P<", [_src("passport", "passport_mrz", p.get("passport_mrz"))])
    else:
        birth = parse_date(p.get("birth_date"))
        expected = {
            "country_code": str(p.get("country_code") or "").upper(),
            "last_name": str(p.get("last_name") or "").upper(),
            "first_name": str(p.get("first_name") or "").upper(),
            "middle_name": str(p.get("middle_name") or "").upper(),
            "passport_number": str(p.get("passport_number") or "").upper(),
            "nationality_code": str(p.get("country_code") or "").upper(),
            "birth_yymmdd": birth.strftime("%y%m%d") if birth else "",
        }
        for key, value in mrz.items():
            c.compare(
                f"identity.mrz.{key}",
                "identity: MRZ component equals the passport field (upper case)",
                _src("passport", f"passport_mrz:{key}", value),
                _src("passport", key if key != "birth_yymmdd" else "birth_date", expected[key]),
                None if expected[key] == "" and value == "" and key != "middle_name" else value == expected[key],
            )

    parts = " ".join(str(af.get(k) or "") for k in ("first_name", "middle_name", "last_name"))
    passport_name = " ".join(str(p.get(k) or "") for k in ("first_name", "middle_name", "last_name"))
    c.compare("identity.name", "identity: full name (case and spacing ignored)", _src("account_form", "name", af.get("name")), _src("account_form", "first_name+middle_name+last_name", parts), _text_equal(af.get("name"), parts))
    c.compare("identity.name", "identity: full name (case and spacing ignored)", _src("account_form", "name", af.get("name")), _src("client_profile", "name", cp.get("name")), _text_equal(af.get("name"), cp.get("name")))
    c.compare("identity.name", "identity: full name (case and spacing ignored)", _src("passport", "first_name+middle_name+last_name", passport_name), _src("client_profile", "name", cp.get("name")), _text_equal(passport_name, cp.get("name")))

    for key, check in (("birth_date", "identity.birth_date"), ("passport_issue_date", "identity.passport_dates"), ("passport_expiry_date", "identity.passport_dates")):
        a, b = p.get(key), cp.get(key)
        c.compare(check, "date equality", _src("passport", key, a, str(parse_date(a) or "")), _src("client_profile", key, b, str(parse_date(b) or "")), None if not parse_date(a) or not parse_date(b) else parse_date(a) == parse_date(b))
    c.compare("identity.gender", "categorical equality", _src("passport", "gender", p.get("gender")), _src("client_profile", "gender", cp.get("gender")), _text_equal(p.get("gender"), cp.get("gender")))
    c.compare("identity.nationality", "categorical equality", _src("passport", "nationality", p.get("nationality")), _src("client_profile", "nationality", cp.get("nationality")), _text_equal(p.get("nationality"), cp.get("nationality")))

    country = p.get("country")
    for table, key, check in ((fitted.country_code, "country_code", "lookup.country_code"), (fitted.country_nationality, "nationality", "lookup.country_nationality")):
        if country in table:
            c.compare(check, "lookup learned from training Accepts", _src("passport", "country", country, table[country]), _src("passport", key, p.get(key)), p.get(key) == table[country])
        elif country:
            c.add(check, "ambiguous", "country not in the lookup learned from training Accepts", [_src("passport", "country", country)])
    domicile = cp.get("country_of_domicile")
    if domicile in fitted.domicile_currency:
        c.compare("lookup.domicile_currency", "lookup learned from training Accepts", _src("client_profile", "country_of_domicile", domicile, fitted.domicile_currency[domicile]), _src("client_profile", "currency", cp.get("currency")), cp.get("currency") == fitted.domicile_currency[domicile])
    elif domicile:
        c.add("lookup.domicile_currency", "ambiguous", "domicile not in the lookup learned from training Accepts", [_src("client_profile", "country_of_domicile", domicile)])

    a_addr, p_addr = af.get("address") or {}, cp.get("address") or {}
    for key in sorted(set(a_addr) | set(p_addr)):
        av, pv = a_addr.get(key), p_addr.get(key)
        if av in (None, "") or pv in (None, ""):
            c.compare("contact.address", "address component equality", _src("account_form", f"address.{key}", av), _src("client_profile", f"address.{key}", pv), None)
        elif type(av) is not type(pv) and str(av).strip() == str(pv).strip():
            c.add("contact.address_type", "ambiguous", "same text, different JSON type", [_src("account_form", f"address.{key}", av), _src("client_profile", f"address.{key}", pv)])
        else:
            c.compare("contact.address", "address component equality", _src("account_form", f"address.{key}", av, norm_text(av)), _src("client_profile", f"address.{key}", pv, norm_text(pv)), norm_text(av) == norm_text(pv))
    c.compare("contact.domicile", "categorical equality", _src("account_form", "country_of_domicile", af.get("country_of_domicile")), _src("client_profile", "country_of_domicile", cp.get("country_of_domicile")), _text_equal(af.get("country_of_domicile"), cp.get("country_of_domicile")))
    c.compare("contact.email", "exact e-mail", _src("account_form", "email_address", af.get("email_address")), _src("client_profile", "email_address", cp.get("email_address")), None if not af.get("email_address") or not cp.get("email_address") else af.get("email_address") == cp.get("email_address"))
    for doc_name, doc in (("account_form", af), ("client_profile", cp)):
        email = doc.get("email_address")
        if isinstance(email, str) and email and not EMAIL_RE.match(email):
            c.add("contact.email_format", "invalid", "e-mail address pattern", [_src(doc_name, "email_address", email)])
    a_ph, p_ph = af.get("phone_number"), cp.get("phone_number")
    a_digits, p_digits = re.sub(r"[^\d+]", "", str(a_ph or "")), re.sub(r"[^\d+]", "", str(p_ph or ""))
    c.compare("contact.phone", "phone number digits", _src("account_form", "phone_number", a_ph, a_digits), _src("client_profile", "phone_number", p_ph, p_digits), None if not a_digits or not p_digits else a_digits == p_digits)
    for doc_name, value, digits in (("account_form", a_ph, a_digits), ("client_profile", p_ph, p_digits)):
        if isinstance(value, str) and value.strip():
            if not re.fullmatch(r"\+?[\d ]+", value.strip()) or not 8 <= len(digits.lstrip("+")) <= 15:
                c.add("contact.phone_format", "invalid", "digits and spaces, 8-15 digits", [_src(doc_name, "phone_number", value, digits)])
    c.compare("account.currency", "categorical equality", _src("account_form", "currency", af.get("currency")), _src("client_profile", "currency", cp.get("currency")), _text_equal(af.get("currency"), cp.get("currency")))

    for doc_name, path in CATEGORICAL_FIELDS:
        allowed = fitted.vocab.get(f"{doc_name}.{path}")
        if not allowed:
            continue
        for value in _values(rec.doc(doc_name), path):
            if isinstance(value, str) and value and value not in allowed:
                c.add(f"vocabulary.{path}", "invalid", f"value outside the vocabulary learned from training Accepts ({', '.join(allowed)})", [_src(doc_name, path, value)])

    details = cp.get("real_estate_details") or []
    aum = cp.get("aum") or {}
    if all(isinstance(d.get("property value"), (int, float)) for d in details) and isinstance(aum.get("real_estate_value"), (int, float)):
        total = sum(d["property value"] for d in details)
        c.compare("internal.real_estate_sum", "sum of property values equals real-estate AUM", _src("client_profile", "real_estate_details[].property value", total), _src("client_profile", "aum.real_estate_value", aum.get("real_estate_value")), total == aum.get("real_estate_value"))

    chronology(rec, fitted, c)
    plausibility(rec, fitted, c)


MIN_AGE = {"secondary_school": 14, "first_job": 15, "degree": 17}


def plausibility(rec: ClientRecord, fitted: Fitted, c: Collector) -> None:
    p, cp = rec.passport, rec.client_profile
    birth = parse_date(cp.get("birth_date"))
    if birth:
        school = (cp.get("secondary_school") or {}).get("graduation_year")
        events = [("secondary_school", "secondary_school.graduation_year", school)]
        events += [("degree", f"higher_education[{i}].graduation_year", d.get("graduation_year")) for i, d in enumerate(cp.get("higher_education") or [])]
        jobs = cp.get("employment_history") or []
        if jobs:
            events.append(("first_job", "employment_history[0].start_year", jobs[0].get("start_year")))
        for kind, path, year in events:
            if isinstance(year, int) and year - birth.year < MIN_AGE[kind]:
                c.add("plausibility.age_at_event", "invalid", f"{kind.replace('_', ' ')} before age {MIN_AGE[kind]} (domain minimum)", [_src("client_profile", "birth_date", cp.get("birth_date")), _src("client_profile", path, year, year - birth.year)])
    for i, job in enumerate(cp.get("employment_history") or []):
        salary = job.get("salary")
        if isinstance(salary, (int, float)) and salary <= 0:
            c.add("plausibility.salary", "invalid", "a recorded job must have a positive salary", [_src("client_profile", f"employment_history[{i}].salary", salary)])
    country = p.get("country")
    allowed = fitted.passport_validity_years.get(country)
    years = validity_years(parse_date(p.get("passport_issue_date")), parse_date(p.get("passport_expiry_date")))
    sources = [_src("passport", "passport_issue_date", p.get("passport_issue_date")), _src("passport", "passport_expiry_date", p.get("passport_expiry_date"), years)]
    if allowed and parse_date(p.get("passport_issue_date")) and parse_date(p.get("passport_expiry_date")):
        c.compare("lookup.passport_validity", f"validity of {country} passports learned from training Accepts: {allowed} years (expiry = issue + N years - 1 day)", sources[0], sources[1], years in allowed)
    savings = (cp.get("aum") or {}).get("savings")
    earned = earned_income(cp, fitted.reference_year)
    bound = fitted.savings_ratio_bound
    if bound is not None and isinstance(savings, (int, float)) and earned is not None and savings > 0:
        ratio = savings / earned if earned else float("inf")
        if ratio > bound:
            c.add(
                "plausibility.savings_ratio",
                "invalid",
                f"savings exceed {bound:.0%} of salary earned to date (training Accept maximum x {SAVINGS_MARGIN})",
                [_src("client_profile", "aum.savings", savings), _src("client_profile", "employment_history (salary x years)", round(earned), round(ratio, 3) if earned else "no salary history")],
            )


def chronology(rec: ClientRecord, fitted: Fitted, c: Collector) -> None:
    cp = rec.client_profile
    birth = parse_date(cp.get("birth_date"))
    issue = parse_date(cp.get("passport_issue_date"))
    expiry = parse_date(cp.get("passport_expiry_date"))
    ref = fitted.reference_date

    def hard(label: str, ok: bool, *sources: Source) -> None:
        if not ok:
            c.add(f"internal.chronology.{label}", "contradiction", "dates must be in logical order", list(sources))

    if birth and issue:
        hard("issue_after_birth", birth < issue, _src("client_profile", "birth_date", str(birth)), _src("client_profile", "passport_issue_date", str(issue)))
    if issue and expiry:
        hard("expiry_after_issue", issue < expiry, _src("client_profile", "passport_issue_date", str(issue)), _src("client_profile", "passport_expiry_date", str(expiry)))
    if issue:
        hard("issued_before_reference", issue <= ref, _src("client_profile", "passport_issue_date", str(issue)))
    if expiry and expiry < ref:
        c.add("internal.passport_expired", "invalid", f"passport expired before the reference date {ref}", [_src("client_profile", "passport_expiry_date", str(expiry))])
    school = (cp.get("secondary_school") or {}).get("graduation_year")
    if birth and isinstance(school, int):
        hard("school_after_birth", school > birth.year, _src("client_profile", "birth_date", str(birth)), _src("client_profile", "secondary_school.graduation_year", school))
    for i, edu in enumerate(cp.get("higher_education") or []):
        year = edu.get("graduation_year")
        if isinstance(year, int) and isinstance(school, int):
            hard("degree_after_school", year >= school, _src("client_profile", f"higher_education[{i}].graduation_year", year), _src("client_profile", "secondary_school.graduation_year", school))
        if isinstance(year, int):
            hard("degree_not_in_future", year <= ref.year, _src("client_profile", f"higher_education[{i}].graduation_year", year))
    jobs = cp.get("employment_history") or []
    for i, job in enumerate(jobs):
        start, end = job.get("start_year"), job.get("end_year")
        if birth and isinstance(start, int):
            hard("job_after_birth", start > birth.year, _src("client_profile", "birth_date", str(birth)), _src("client_profile", f"employment_history[{i}].start_year", start))
        if isinstance(start, int) and isinstance(end, int):
            hard("job_end_after_start", end >= start, _src("client_profile", f"employment_history[{i}].start_year", start), _src("client_profile", f"employment_history[{i}].end_year", end))
        if isinstance(end, int):
            hard("job_not_in_future", end <= ref.year, _src("client_profile", f"employment_history[{i}].end_year", end))
        if i and isinstance(start, int) and isinstance(jobs[i - 1].get("start_year"), int):
            hard("jobs_in_order", start >= jobs[i - 1]["start_year"], _src("client_profile", f"employment_history[{i - 1}].start_year", jobs[i - 1]["start_year"]), _src("client_profile", f"employment_history[{i}].start_year", start))
        if i < len(jobs) - 1 and end is None:
            c.add("internal.chronology.open_job_not_last", "contradiction", "only the last job can be ongoing", [_src("client_profile", f"employment_history[{i}].end_year", None)])


def _job_items(parsed: Parsed) -> List[Fact]:
    return [f for f in parsed.facts if f.section == "Occupation History" and f.kind.startswith("job")]


def _align(narr: List[Any], prof: List[Any], key_n, key_p) -> List[Tuple[Optional[int], Optional[int]]]:
    if len(narr) == len(prof):
        return [(i, i) for i in range(len(narr))]
    used = set()
    pairs = []
    for i, item in enumerate(narr):
        match = next((j for j, other in enumerate(prof) if j not in used and key_n(item) == key_p(other)), None)
        if match is not None:
            used.add(match)
        pairs.append((i, match))
    pairs += [(None, j) for j in range(len(prof)) if j not in used]
    return pairs


def narrative_checks(rec: ClientRecord, parsed: Parsed, fitted: Fitted, c: Collector) -> None:
    cp, p = rec.client_profile, rec.passport
    ref, ref_year = fitted.reference_date, fitted.reference_year
    full = cp.get("name")
    first = p.get("first_name")

    companies = [j.get("company") for j in cp.get("employment_history") or [] if j.get("company")]
    for f in parsed.facts:
        if "name" in f.slots and f.slots["name"].strip():
            slot = f.slots["name"]
            eq = norm_text(slot) == norm_text(full)
            if not eq and full:
                eq = verify(f, {"name": full}) or any(verify(f, {"name": full, "company": co}) for co in companies if "company" in f.slots)
            c.compare("narrative.name", "identity: full name", _nsrc(f, "name", norm_text(slot)), _src("client_profile", "name", full, norm_text(full)), None if not full else eq, f.text)
        if "first" in f.slots and f.slots["first"].strip():
            slot = f.slots["first"]
            c.compare("narrative.first_name", "identity: first name", _nsrc(f, "first", norm_text(slot)), _src("passport", "first_name", first, norm_text(first)), None if not first else norm_text(slot) == norm_text(first), f.text)

    birth = parse_date(cp.get("birth_date"))
    jobs = cp.get("employment_history") or []
    for f in parsed.of("age_country", "age_position", "age_retired"):
        stated = int(f.slots["age"])
        expected = age_on(birth, ref) if birth else None
        c.compare("narrative.age", f"integer age on {ref}", _nsrc(f, "age", stated), _src("client_profile", "birth_date", cp.get("birth_date"), expected), None if expected is None else stated == expected, f.text)
        c.compare("narrative.country", "identity: country of domicile", _nsrc(f, "country", norm_text(f.slots["country"])), _src("client_profile", "country_of_domicile", cp.get("country_of_domicile")), _text_equal(f.slots["country"], cp.get("country_of_domicile")), f.text)
        if f.kind in ("age_position", "age_retired"):
            last = jobs[-1].get("position") if jobs else None
            c.compare("narrative.current_position", "identity: latest job position", _nsrc(f, "position", norm_text(f.slots["position"])), _src("client_profile", "employment_history[-1].position", last), _text_equal(f.slots["position"], last) if jobs else False, f.text)
        if f.kind == "age_retired" and jobs:
            c.compare("narrative.retired", "retired implies the latest job has ended", _nsrc(f, "position"), _src("client_profile", "employment_history[-1].end_year", jobs[-1].get("end_year")), jobs[-1].get("end_year") is not None, f.text)
    for f in parsed.of("experience"):
        stated = int(f.slots["years"])
        expected = ref_year - jobs[0]["start_year"] if jobs and isinstance(jobs[0].get("start_year"), int) else None
        c.compare("narrative.experience_years", f"integer years: {ref_year} minus first job start", _nsrc(f, "years", stated), _src("client_profile", "employment_history[0].start_year", jobs[0].get("start_year") if jobs else None, expected), None if expected is None else stated == expected, f.text)

    status = norm_text(cp.get("marital_status"))
    for f in parsed.of("marital", "married"):
        stated = norm_text(f.slots["status"]) if f.kind == "marital" else "married"
        c.compare("narrative.marital_status", "categorical marital status", _nsrc(f, "status" if f.kind == "marital" else "statement", stated), _src("client_profile", "marital_status", cp.get("marital_status"), status), None if not status else stated == status, f.text)
    for f in parsed.of("children", "children_one"):
        names = split_names(f.slots.get("names", ""))
        stated = int(f.slots["n"]) if "n" in f.slots else 1
        if names:
            c.compare("narrative.children_count", "integer: stated number of children equals the names listed", _nsrc(f, "n" if "n" in f.slots else "names", stated), _nsrc(f, "names", len(names)), stated == len(names), f.text)

    education_checks(cp, parsed, c)
    employment_checks(cp, parsed, fitted, c)
    wealth_checks(cp, parsed, c)
    attitude_checks(cp, parsed, c)
    for section, span, text in parsed.residue:
        dimension = next((d for d, cue in ATTITUDE_CUES if cue.search(text)), None)
        if dimension:
            fact = Fact(kind=f"attitude:{dimension}", section=section, span=span, text=text, slots={}, template="")
            attitude_checks(cp, Parsed(facts=[fact]), c, via="cue lexicon on a sentence outside the templates")
        else:
            c.add("narrative.unparsed", "ambiguous", "text matched no known sentence template", [Source("client_description", section, text, span=list(span))])


def education_checks(cp: dict, parsed: Parsed, c: Collector) -> None:
    school = cp.get("secondary_school") or {}
    secondary = parsed.of("secondary")
    if not secondary and school.get("name"):
        c.add("narrative.absent.secondary_school", "absent", "profile school not mentioned in the description", [_src("client_profile", "secondary_school.name", school.get("name"))])
    for f in secondary:
        c.compare("narrative.secondary.name", "identity: school name", _nsrc(f, "school", norm_text(f.slots["school"])), _src("client_profile", "secondary_school.name", school.get("name"), norm_text(school.get("name"))), _text_equal(f.slots["school"], school.get("name")), f.text)
        c.compare("narrative.secondary.year", "integer year", _nsrc(f, "year", int(f.slots["year"])), _src("client_profile", "secondary_school.graduation_year", school.get("graduation_year")), None if not isinstance(school.get("graduation_year"), int) else int(f.slots["year"]) == school.get("graduation_year"), f.text)
    degrees = parsed.of("degree")
    profile = cp.get("higher_education") or []
    pairs = _align(degrees, profile, lambda f: norm_text(f.slots["uni"]), lambda d: norm_text(d.get("university")))
    for i, j in pairs:
        if i is None:
            c.add("narrative.degree.missing", "absent", "profile degree not mentioned in the description", [_src("client_profile", f"higher_education[{j}]", profile[j])])
        elif j is None:
            f = degrees[i]
            c.add("narrative.degree.extra", "contradiction", "description degree not in the profile", [_nsrc(f, "uni", norm_text(f.slots["uni"])), _src("client_profile", "higher_education", [d.get("university") for d in profile])], f.text)
        else:
            f, d = degrees[i], profile[j]
            c.compare("narrative.degree.name", "identity: university name", _nsrc(f, "uni", norm_text(f.slots["uni"])), _src("client_profile", f"higher_education[{j}].university", d.get("university"), norm_text(d.get("university"))), _text_equal(f.slots["uni"], d.get("university")), f.text)
            c.compare("narrative.degree.year", "integer year", _nsrc(f, "year", int(f.slots["year"])), _src("client_profile", f"higher_education[{j}].graduation_year", d.get("graduation_year")), None if not isinstance(d.get("graduation_year"), int) else int(f.slots["year"]) == d.get("graduation_year"), f.text)


def employment_checks(cp: dict, parsed: Parsed, fitted: Fitted, c: Collector) -> None:
    jobs = cp.get("employment_history") or []
    items = _job_items(parsed)
    ref_year = fitted.reference_year
    for f in parsed.of("no_career"):
        c.compare("narrative.no_career", "no employment history", _nsrc(f, "name"), _src("client_profile", "employment_history", f"{len(jobs)} jobs"), not jobs, f.text)
    pairs = _align(items, jobs, lambda f: (norm_text(f.slots.get("company")), norm_text(f.slots.get("position"))), lambda j: (norm_text(j.get("company")), norm_text(j.get("position"))))
    for i, j in pairs:
        if i is None:
            c.add("narrative.job.missing", "absent", "profile job not mentioned in the description", [_src("client_profile", f"employment_history[{j}]", jobs[j])])
            continue
        f = items[i]
        if j is None:
            c.add("narrative.job.extra", "contradiction", "description job not in the profile", [_nsrc(f, "company", norm_text(f.slots.get("company"))), _src("client_profile", "employment_history", [x.get("company") for x in jobs])], f.text)
            continue
        job = jobs[j]
        here = f"employment_history[{j}]"
        guided = {k: v for k, v in (("company", job.get("company")), ("position", job.get("position")), ("name", cp.get("name"))) if v}
        boundary_ok = verify(f, guided) if guided else False
        for slot, key, check, comparison in (("position", "position", "narrative.job.position", "identity: job title"), ("company", "company", "narrative.job.company", "identity: employer")):
            equal = _text_equal(f.slots.get(slot), job.get(key))
            if equal is False and boundary_ok:
                equal = True
            c.compare(check, comparison, _nsrc(f, slot, norm_text(f.slots.get(slot))), _src("client_profile", f"{here}.{key}", job.get(key), norm_text(job.get(key))), equal, f.text)
        start, end = job.get("start_year"), job.get("end_year")
        if "start" in f.slots:
            c.compare("narrative.job.start", "integer year", _nsrc(f, "start", int(f.slots["start"])), _src("client_profile", f"{here}.start_year", start), None if not isinstance(start, int) else int(f.slots["start"]) == start, f.text)
        if f.slots.get("end"):
            c.compare("narrative.job.end", "integer year", _nsrc(f, "end", int(f.slots["end"])), _src("client_profile", f"{here}.end_year", end), int(f.slots["end"]) == end, f.text)
        word = f.slots.get("till") or f.slots.get("until")
        if word == "now":
            c.compare("narrative.job.end", "ongoing job has no end year", _nsrc(f, "till", "ongoing"), _src("client_profile", f"{here}.end_year", end), end is None, f.text)
        if word == "retirement":
            c.compare("narrative.job.end", "job ended at retirement", _nsrc(f, "till" if f.slots.get("till") else "until", "ended"), _src("client_profile", f"{here}.end_year", end), end is not None, f.text)
        if f.kind == "job_duration" and isinstance(start, int):
            expected = (end if isinstance(end, int) else ref_year) - start
            c.compare("narrative.job.duration", f"integer years: end (or {ref_year}) minus start", _nsrc(f, "years", int(f.slots["years"])), _src("client_profile", f"{here}.start_year/end_year", f"{start}-{end}", expected), int(f.slots["years"]) == expected, f.text)
        if f.kind == "job_after" and j > 0 and isinstance(jobs[j - 1].get("end_year"), int) and isinstance(jobs[0].get("start_year"), int):
            expected = jobs[j - 1]["end_year"] - jobs[0]["start_year"]
            c.compare("narrative.job.prior_years", "integer years: previous job end minus first job start", _nsrc(f, "years", int(f.slots["years"])), _src("client_profile", "employment_history", f"{jobs[0]['start_year']}..{jobs[j - 1]['end_year']}", expected), int(f.slots["years"]) == expected, f.text)


def _currency(c: Collector, f: Fact, cp: dict) -> None:
    if "cur" in f.slots:
        c.compare("narrative.currency", "currency code", _nsrc(f, "cur", f.slots["cur"]), _src("client_profile", "currency", cp.get("currency")), None if not cp.get("currency") else f.slots["cur"] == cp.get("currency"), f.text)


def wealth_checks(cp: dict, parsed: Parsed, c: Collector) -> None:
    aum = cp.get("aum") or {}
    savings = aum.get("savings")
    s_facts = parsed.of("savings", "savings_none")
    if not s_facts:
        c.add("narrative.absent.savings", "absent", "no savings statement in the description", [_src("client_profile", "aum.savings", savings)])
    for f in s_facts:
        if f.kind == "savings_none":
            c.compare("narrative.savings", "amount: no savings means zero", _nsrc(f, "statement", 0), _src("client_profile", "aum.savings", savings), savings == 0, f.text)
        else:
            amount = parse_amount(f.slots["amount"])
            c.compare("narrative.savings", "amount (decimal, formatting ignored)", _nsrc(f, "amount", str(amount)), _src("client_profile", "aum.savings", savings), amounts_equal(amount, savings), f.text)
            _currency(c, f, cp)

    details = cp.get("real_estate_details") or []
    total = aum.get("real_estate_value")
    p_facts = parsed.of("property", "property_novalue", "property_list", "property_total", "property_count", "property_locations", "property_none")
    if details and not p_facts:
        c.add("narrative.absent.properties", "absent", "profile properties not mentioned in the description", [_src("client_profile", "real_estate_details", len(details))])
    described = []
    for f in p_facts:
        if f.kind == "property_none":
            c.compare("narrative.property.none", "no properties", _nsrc(f, "statement", 0), _src("client_profile", "real_estate_details", len(details)), not details and not total, f.text)
        elif f.kind in ("property", "property_novalue"):
            described.append((f, f.slots))
        elif f.kind == "property_list":
            items = split_property_items(f.slots["items"])
            c.compare("narrative.property.count", "integer count", _nsrc(f, "n", int(f.slots["n"])), _src("client_profile", "real_estate_details", len(details)), int(f.slots["n"]) == len(details), f.text)
            if len(items) != int(f.slots["n"]):
                c.add("narrative.property.count", "contradiction", "stated count equals listed items", [_nsrc(f, "n", int(f.slots["n"])), _nsrc(f, "items", len(items))], f.text)
            described += [(f, item) for item in items]
        elif f.kind == "property_total":
            amount = parse_amount(f.slots["amount"])
            c.compare("narrative.property.total", "amount (decimal, formatting ignored)", _nsrc(f, "amount", str(amount)), _src("client_profile", "aum.real_estate_value", total), amounts_equal(amount, total), f.text)
            _currency(c, f, cp)
        elif f.kind == "property_count":
            c.compare("narrative.property.count", "integer count", _nsrc(f, "n", int(f.slots["n"])), _src("client_profile", "real_estate_details", len(details)), int(f.slots["n"]) == len(details), f.text)
        elif f.kind == "property_locations":
            locs = sorted({norm_text(x) for x in split_names(f.slots["locs"])})
            prof = sorted({norm_text(d.get("property location")) for d in details})
            c.compare("narrative.property.locations", "set of distinct locations", _nsrc(f, "locs", locs), _src("client_profile", "real_estate_details[].property location", prof), locs == prof, f.text)
    if described:
        remaining = list(range(len(details)))
        for f, slots in described:
            loc, ptype = norm_text(slots.get("loc")), norm_text(slots.get("ptype"))
            match = next((k for k in remaining if norm_text(details[k].get("property location")) == loc and norm_text(details[k].get("property type")) == ptype), None)
            if match is None:
                match = next((k for k in remaining if norm_text(details[k].get("property location")) == loc), None)
            if match is None:
                c.add("narrative.property.extra", "contradiction", "described property not in the profile", [_src("client_description", f"{f.section} > property", f"{slots.get('ptype')} in {slots.get('loc')}"), _src("client_profile", "real_estate_details", [(d.get("property type"), d.get("property location")) for d in details])], f.text)
                continue
            remaining.remove(match)
            d = details[match]
            c.compare("narrative.property.type", "identity: property type", _src("client_description", f"{f.section} > ptype", slots.get("ptype"), ptype), _src("client_profile", f"real_estate_details[{match}].property type", d.get("property type")), ptype == norm_text(d.get("property type")), f.text)
            if slots.get("amount"):
                amount = parse_amount(slots["amount"])
                c.compare("narrative.property.value", "amount (decimal, formatting ignored)", _src("client_description", f"{f.section} > amount", slots["amount"], str(amount)), _src("client_profile", f"real_estate_details[{match}].property value", d.get("property value")), amounts_equal(amount, d.get("property value")), f.text)
                if slots.get("cur"):
                    c.compare("narrative.currency", "currency code", _src("client_description", f"{f.section} > cur", slots["cur"]), _src("client_profile", "currency", cp.get("currency")), slots["cur"] == cp.get("currency"), f.text)
        all_individual = not parsed.of("property_total", "property_count", "property_locations")
        if all_individual and remaining:
            c.add("narrative.property.missing", "absent", "profile property not described", [_src("client_profile", f"real_estate_details[{k}]", details[k]) for k in remaining])

    inheritance = aum.get("inheritance")
    info = cp.get("inheritance_details") or {}
    i_facts = parsed.of("inheritance", "inheritance_none")
    if isinstance(inheritance, (int, float)) and inheritance > 0 and not i_facts:
        c.add("narrative.absent.inheritance", "absent", "profile inheritance not mentioned in the description", [_src("client_profile", "aum.inheritance", inheritance)])
    for f in i_facts:
        if f.kind == "inheritance_none":
            c.compare("narrative.inheritance.none", "amount: no inheritance means zero", _nsrc(f, "statement", 0), _src("client_profile", "aum.inheritance", inheritance), inheritance == 0, f.text)
            continue
        amount = parse_amount(f.slots["amount"])
        c.compare("narrative.inheritance.amount", "amount (decimal, formatting ignored)", _nsrc(f, "amount", str(amount)), _src("client_profile", "aum.inheritance", inheritance), amounts_equal(amount, inheritance), f.text)
        _currency(c, f, cp)
        for slot, key, check, comparison in (
            ("rel", "relationship", "narrative.inheritance.relationship", "identity: relationship"),
            ("prof", "profession", "narrative.inheritance.profession", "identity: profession"),
            ("year", "inheritance year", "narrative.inheritance.year", "integer year"),
        ):
            stated = f.slots.get(slot, "").strip()
            profile_value = info.get(key)
            if not stated:
                c.add(f"{check}", "absent", "description slot left blank", [_nsrc(f, slot, ""), _src("client_profile", f"inheritance_details.{key}", profile_value)], f.text)
            elif slot == "year":
                c.compare(check, comparison, _nsrc(f, slot, int(stated)), _src("client_profile", f"inheritance_details.{key}", profile_value), None if not isinstance(profile_value, int) else int(stated) == profile_value, f.text)
            else:
                c.compare(check, comparison, _nsrc(f, slot, norm_text(stated)), _src("client_profile", f"inheritance_details.{key}", profile_value, norm_text(profile_value)), _text_equal(stated, profile_value), f.text)


def attitude_checks(cp: dict, parsed: Parsed, c: Collector, via: str = "sentence template") -> None:
    risk = norm_text(cp.get("investment_risk_profile"))
    experience = norm_text(cp.get("investment_experience"))
    for f in parsed.facts:
        if not f.kind.startswith("attitude:"):
            continue
        dimension = f.kind.split(":", 1)[1]
        if dimension.startswith("risk"):
            profile_value, field_name = risk, "investment_risk_profile"
            clash = (dimension == "risk_high" and risk in RISK_LOW) or (dimension == "risk_low" and risk in RISK_HIGH)
            known = risk in RISK_LOW | RISK_HIGH
        else:
            profile_value, field_name = experience, "investment_experience"
            clash = (dimension == "experience_high" and experience in EXPERIENCE_LOW) or (dimension == "experience_low" and experience in EXPERIENCE_HIGH)
            known = experience in EXPERIENCE_LOW | EXPERIENCE_HIGH
        sources = [Source("client_description", f"{f.section} > statement", f.text, dimension, span=list(f.span)), _src("client_profile", field_name, cp.get(field_name), profile_value)]
        if not known:
            c.add(f"narrative.attitude.{dimension.split('_')[0]}", "ambiguous", f"statement ({via}) compared with a value outside the risk/experience scale", sources, f.text)
        else:
            c.add(f"narrative.attitude.{dimension.split('_')[0]}", "contradiction" if clash else "consistent", f"statement polarity ({via}) versus profile scale (Low/Moderate vs Considerable/High; Inexperienced vs Experienced/Expert)", sources, f.text)


def collect_evidence(rec: ClientRecord, fitted: Fitted, structured: bool = True, narrative: bool = True) -> List[Evidence]:
    c = Collector()
    if structured:
        structured_checks(rec, fitted, c)
    if narrative:
        narrative_checks(rec, parse_description(rec.client_description), fitted, c)
    return c.items
