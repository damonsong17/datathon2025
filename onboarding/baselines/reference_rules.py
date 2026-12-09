"""Independent reimplementation of the runnable subset of the challenge winner's rule cascade.

The reference cascade checks 22 active rules in a fixed order and rejects on the first that fires.
Five of them need country, currency or nationality lookup tables that are not in the reference
repository, so they are listed here as unavailable and skipped; the other 17 keep their reference
order. As in the reference loader, list-valued passport numbers in the profile and account form are
replaced by their first element before the rules run. The reference date checks use the fixed date
2025-04-01. A rule that would raise an exception in the reference code is reported as ``error``
and counted as firing.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ..data import ClientRecord
from ..decision import Decision, Evidence, Method, Source

TODAY_STR = "2025-04-01"
TODAY = date(2025, 4, 1)
NULLABLE_LEAVES = ("end_year", "middle_name")
EMAIL_RE = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
DATE_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$")

Docs = Tuple[dict, dict, dict, dict]
RuleResult = Optional[Tuple[str, List[Source]]]


def _prepare(record: ClientRecord) -> Docs:
    def first_passport(doc: dict) -> dict:
        number = doc.get("passport_number")
        if isinstance(number, list):
            doc = dict(doc)
            doc["passport_number"] = number[0]
        return doc

    return (
        record.passport,
        first_passport(record.client_profile),
        first_passport(record.account_form),
        record.client_description,
    )


def _paths(obj: Any, path: str = "") -> Iterator[Tuple[str, Any]]:
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield from _paths(value, f"{path}.{key}" if path else key)
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            yield from _paths(item, f"{path}[{i}]")
    else:
        yield path, obj


def _squash(value: str) -> str:
    return value.lower().replace(" ", "")


def rule_missing_values(p, cp, af, cd) -> RuleResult:
    for doc_name, data in (("client_profile", cp), ("client_description", cd), ("passport", p)):
        for path, value in _paths(data):
            if path.split(".")[-1] in NULLABLE_LEAVES:
                continue
            if value is None or value == "":
                return "empty required value", [Source(doc_name, path, value)]
    return None


def rule_name_integrity(p, cp, af, cd) -> RuleResult:
    name = _squash(af["name"])
    parts = _squash(af["first_name"]) + _squash(af["middle_name"]) + _squash(af["last_name"])
    if name != parts:
        return "account name differs from its name parts", [
            Source("account_form", "name", af["name"], name),
            Source("account_form", "first_name+middle_name+last_name", parts, parts),
        ]
    if name != _squash(cp["name"]):
        return "account name differs from profile name", [
            Source("account_form", "name", af["name"], name),
            Source("client_profile", "name", cp["name"], _squash(cp["name"])),
        ]
    return None


def rule_verify_email(p, cp, af, cd) -> RuleResult:
    if af["email_address"] != cp["email_address"]:
        return "e-mail differs", [
            Source("account_form", "email_address", af["email_address"]),
            Source("client_profile", "email_address", cp["email_address"]),
        ]
    if not EMAIL_RE.match(af["email_address"]):
        return "e-mail format", [Source("account_form", "email_address", af["email_address"])]
    return None


def rule_phone(p, cp, af, cd) -> RuleResult:
    phone = af["phone_number"].replace(" ", "")
    if phone != cp["phone_number"].replace(" ", ""):
        return "phone differs", [
            Source("account_form", "phone_number", af["phone_number"], phone),
            Source("client_profile", "phone_number", cp["phone_number"], cp["phone_number"].replace(" ", "")),
        ]
    if not re.match(r"^\+?\d+$", phone):
        return "phone format", [Source("account_form", "phone_number", af["phone_number"], phone)]
    if len(phone) > 15 or len(phone) < 8:
        return "phone length", [Source("account_form", "phone_number", af["phone_number"], phone)]
    return None


def rule_address(p, cp, af, cd) -> RuleResult:
    if af["address"] != cp["address"]:
        return "address differs", [
            Source("account_form", "address", af["address"]),
            Source("client_profile", "address", cp["address"]),
        ]
    return None


def rule_country(p, cp, af, cd) -> RuleResult:
    found = rule_address(p, cp, af, cd)
    if found:
        return found
    if af["country_of_domicile"] != cp["country_of_domicile"]:
        return "domicile differs", [
            Source("account_form", "country_of_domicile", af["country_of_domicile"]),
            Source("client_profile", "country_of_domicile", cp["country_of_domicile"]),
        ]
    return None


def reference_mrz(p: dict) -> Tuple[str, str]:
    given = f"{p['first_name']}<{p['middle_name'].upper()}"
    if p["middle_name"] == "":
        given = p["first_name"]
    line1 = f"P<{p['country_code']}{p['last_name'].upper()}<<{given}".ljust(45, "<")
    birth = datetime.strptime(p["birth_date"], "%Y-%m-%d").strftime("%y%m%d")
    line2 = f"{p['passport_number'].upper()}{p['country_code']}{birth}".ljust(45, "<")
    return line1.upper(), line2.upper()


def rule_passport(p, cp, af, cd) -> RuleResult:
    if not (cp["passport_number"] == af["passport_number"] == p["passport_number"]):
        return "passport numbers differ", [
            Source("client_profile", "passport_number", cp["passport_number"]),
            Source("account_form", "passport_number", af["passport_number"]),
            Source("passport", "passport_number", p["passport_number"]),
        ]
    if len(p["passport_mrz"]) != 2:
        return "MRZ line count", [Source("passport", "passport_mrz", p["passport_mrz"])]
    expected = reference_mrz(p)
    if tuple(p["passport_mrz"]) != expected:
        return "MRZ differs from passport fields", [
            Source("passport", "passport_mrz", p["passport_mrz"]),
            Source("passport", "fields rendered as MRZ", list(expected)),
        ]
    if not re.match(r"\w\w\d{7}", p["passport_number"]):
        return "passport number format", [Source("passport", "passport_number", p["passport_number"])]
    return None


def rule_wealth(p, cp, af, cd) -> RuleResult:
    total = sum(x["property value"] for x in cp["real_estate_details"])
    if total != cp["aum"]["real_estate_value"]:
        return "property values do not sum to real estate AUM", [
            Source("client_profile", "real_estate_details[].property value", total),
            Source("client_profile", "aum.real_estate_value", cp["aum"]["real_estate_value"]),
        ]
    return None


def rule_dates(p, cp, af, cd) -> RuleResult:
    issue = cp["passport_issue_date"]
    if issue != p["passport_issue_date"]:
        return "issue date differs", [
            Source("client_profile", "passport_issue_date", issue),
            Source("passport", "passport_issue_date", p["passport_issue_date"]),
        ]
    if not DATE_RE.match(issue):
        return "issue date format", [Source("client_profile", "passport_issue_date", issue)]
    if issue < cp["birth_date"]:
        return "issued before birth", [Source("client_profile", "passport_issue_date", issue)]
    if issue > TODAY_STR:
        return "issued after 2025-04-01", [Source("client_profile", "passport_issue_date", issue)]
    if cp["birth_date"] > TODAY_STR:
        return "born after 2025-04-01", [Source("client_profile", "birth_date", cp["birth_date"])]
    higher = cp["higher_education"]
    if higher and higher[0]["graduation_year"] < cp["secondary_school"]["graduation_year"] + 2:
        return "first degree within two years of school", [
            Source("client_profile", "higher_education[0].graduation_year", higher[0]["graduation_year"]),
            Source("client_profile", "secondary_school.graduation_year", cp["secondary_school"]["graduation_year"]),
        ]
    return None


def rule_date_consistencies(p, cp, af, cd) -> RuleResult:
    for key in ("birth_date", "passport_issue_date", "passport_expiry_date", "passport_number"):
        if p[key] != cp[key]:
            return f"{key} differs", [Source("passport", key, p[key]), Source("client_profile", key, cp[key])]
    birth = datetime.strptime(cp["birth_date"], "%Y-%m-%d").date()
    issue = datetime.strptime(cp["passport_issue_date"], "%Y-%m-%d").date()
    expiry = datetime.strptime(cp["passport_expiry_date"], "%Y-%m-%d").date()
    school = cp["secondary_school"]["graduation_year"]
    degrees = [e["graduation_year"] for e in cp["higher_education"]]
    jobs = [(e["start_year"], e["end_year"]) for e in cp["employment_history"]]
    checks = [
        ("birth < issue < expiry", lambda: birth < issue < expiry),
        ("issue before 2025-04-01", lambda: issue < TODAY),
        ("first job after age 16", lambda: birth.year + 16 < jobs[0][0] if jobs else True),
        ("school after age 12", lambda: birth.year + 12 < school),
        ("age under 120", lambda: TODAY.year - birth.year < 120),
        ("school year within life", lambda: birth < date(school, 1, 1) <= TODAY),
        ("degrees after school", lambda: all(date(school, 1, 1) <= date(y, 1, 1) <= TODAY for y in degrees)),
        (
            "jobs within life",
            lambda: all(birth < date(s, 1, 1) <= (date(e, 1, 1) if e else TODAY) <= TODAY for s, e in jobs),
        ),
    ]
    for label, ok in checks:
        if not ok():
            return f"chronology: {label}", [Source("client_profile", "dates", None)]
    return None


def rule_currencies_match(p, cp, af, cd) -> RuleResult:
    if cp["currency"] != af["currency"]:
        return "currency differs", [
            Source("client_profile", "currency", cp["currency"]),
            Source("account_form", "currency", af["currency"]),
        ]
    return None


def rule_savings(p, cp, af, cd) -> RuleResult:
    earned = sum(((e["end_year"] or 2025) - e["start_year"]) * e["salary"] for e in cp["employment_history"])
    income = earned + cp["aum"]["inheritance"]
    if income < cp["aum"]["savings"]:
        return "savings exceed salary history plus inheritance", [
            Source("client_profile", "aum.savings", cp["aum"]["savings"]),
            Source("client_profile", "employment_history+aum.inheritance", income),
        ]
    return None


def rule_gender(p, cp, af, cd) -> RuleResult:
    if p["gender"] != cp["gender"]:
        return "gender differs", [Source("passport", "gender", p["gender"]), Source("client_profile", "gender", cp["gender"])]
    return None


def rule_experience_gaps(p, cp, af, cd) -> RuleResult:
    jobs = cp["employment_history"]
    if not jobs:
        return None
    prev = jobs[0]["end_year"]
    for job in jobs[1:]:
        if job["start_year"] - prev > 2:
            return "employment gap over two years", [Source("client_profile", "employment_history", None)]
        prev = job["end_year"]
    return None


def rule_investment_horizon(p, cp, af, cd) -> RuleResult:
    horizon = cp["investment_horizon"].lower()
    if "month" in horizon or "week" in horizon or "day" in horizon:
        return "horizon in days/weeks/months", [Source("client_profile", "investment_horizon", cp["investment_horizon"])]
    return None


def rule_type_of_mandate(p, cp, af, cd) -> RuleResult:
    if cp["type_of_mandate"] in ("Execution-only", "Hybrid"):
        return "mandate value", [Source("client_profile", "type_of_mandate", cp["type_of_mandate"])]
    return None


def rule_investment_risk_profile(p, cp, af, cd) -> RuleResult:
    if cp["investment_risk_profile"] in ("Aggressive", "Balanced", "Conservative"):
        return "risk profile value", [
            Source("client_profile", "investment_risk_profile", cp["investment_risk_profile"])
        ]
    return None


UNAVAILABLE = None

REFERENCE_ORDER: List[Tuple[str, Optional[Callable]]] = [
    ("missing_values", rule_missing_values),
    ("name_integrity", rule_name_integrity),
    ("verify_email", rule_verify_email),
    ("phone", rule_phone),
    ("address", rule_address),
    ("country", rule_country),
    ("passport", rule_passport),
    ("wealth", rule_wealth),
    ("dates", rule_dates),
    ("date_consistencies", rule_date_consistencies),
    ("country_exist", UNAVAILABLE),
    ("currency_exist", UNAVAILABLE),
    ("currencies_match", rule_currencies_match),
    ("nationality", UNAVAILABLE),
    ("country_matches_code", UNAVAILABLE),
    ("currency_matches_country", UNAVAILABLE),
    ("savings", rule_savings),
    ("gender", rule_gender),
    ("experience_gaps", rule_experience_gaps),
    ("investment_horizon", rule_investment_horizon),
    ("type_of_mandate", rule_type_of_mandate),
    ("investment_risk_profile", rule_investment_risk_profile),
]
UNAVAILABLE_RULES = {
    "country_exist": "country_codes.csv",
    "currency_exist": "countries_currencies.csv",
    "nationality": "nationalities.csv",
    "country_matches_code": "nationalities.csv",
    "currency_matches_country": "countries_currencies.csv",
}
RUNNABLE_RULES = [name for name, fn in REFERENCE_ORDER if fn is not None]


def evaluate_rules(record: ClientRecord, stop_at_first: bool = True) -> List[Evidence]:
    docs = _prepare(record)
    fired: List[Evidence] = []
    for name, fn in REFERENCE_ORDER:
        if fn is None:
            continue
        try:
            result = fn(*docs)
        except Exception as exc:  # the reference code would raise here
            result = (f"reference code raises {type(exc).__name__}: {exc}", [])
            outcome = "error"
        else:
            outcome = "contradiction"
        if result:
            detail, sources = result
            fired.append(Evidence(check=f"reference.{name}", outcome=outcome, comparison=detail, sources=sources))
            if stop_at_first:
                break
    return fired


class ReferenceRuleSubset(Method):
    name = "reference_rules_17"
    description = "Runnable 17-rule subset of the challenge winner's rule cascade, reference order; otherwise Accept."

    def decide(self, record: ClientRecord) -> Decision:
        fired = evaluate_rules(record)
        if fired:
            return Decision("Reject", "reject", fired[0].check, fired)
        return Decision("Accept", "default", "no_rule_fired")
