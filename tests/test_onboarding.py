"""Offline tests: python -m unittest discover -s tests"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from datetime import date
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from onboarding.data import ClientRecord, Dataset, load_inference_inputs, load_labelled_dataset  # noqa: E402
from onboarding.evidence.checks import Fitted, collect_evidence  # noqa: E402
from onboarding.evidence.narrative import parse_description  # noqa: E402
from onboarding.evidence.normalize import amounts_equal, parse_amount  # noqa: E402
from onboarding.export import validate_export, write_predictions  # noqa: E402
from onboarding.split import build_manifest, split_ids  # noqa: E402

SYNTHETIC = ROOT / "examples" / "synthetic_clients"
FITTED = Fitted(
    reference_date=date(2025, 4, 1),
    country_code={"Switzerland": "CHE"},
    country_nationality={"Switzerland": "Swiss"},
    domicile_currency={"Switzerland": "CHF"},
    passport_validity_years={"Switzerland": [10]},
    savings_ratio_bound=0.35,
)


class NarrativeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = load_inference_inputs(SYNTHETIC)

    def test_facts_point_to_spans(self) -> None:
        parsed = parse_description(self.records["client_9000001"].client_description)
        degree = parsed.of("degree")[0]
        start, end = degree._slot_spans["year"]
        self.assertEqual(parsed.sections[degree.section][start:end], "2012")
        self.assertEqual(degree.slots["uni"], "Universitaet Beispiel")
        self.assertFalse(parsed.residue)

    def test_blank_slot_is_kept(self) -> None:
        parsed = parse_description(self.records["client_9000001"].client_description)
        inheritance = parsed.of("inheritance")[0]
        self.assertEqual(inheritance.slots["prof"].strip(), "")
        self.assertEqual(inheritance.slots["year"], "2018")


class TypedComparisonTests(unittest.TestCase):
    def test_amount_formats(self) -> None:
        self.assertEqual(parse_amount("2,670,000.00"), Decimal("2670000.00"))
        self.assertTrue(amounts_equal(parse_amount("150,000.00"), 150000))
        self.assertFalse(amounts_equal(parse_amount("150,000.50"), 150000))
        self.assertIsNone(parse_amount("1.2.3"))


class EvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.records = load_inference_inputs(SYNTHETIC)

    def outcomes(self, cid):
        return {(e.check, e.outcome) for e in collect_evidence(self.records[cid], FITTED)}

    def test_inconsistent_client_has_typed_evidence(self) -> None:
        found = self.outcomes("client_9000001")
        self.assertIn(("narrative.marital_status", "contradiction"), found)
        self.assertIn(("narrative.degree.year", "contradiction"), found)
        self.assertIn(("narrative.inheritance.profession", "absent"), found)
        self.assertIn(("narrative.savings", "consistent"), found)

    def test_consistent_client_has_no_flags(self) -> None:
        flagged = [o for o in self.outcomes("client_9000002") if o[1] != "consistent"]
        self.assertEqual(flagged, [])


class ExportTests(unittest.TestCase):
    def test_round_trip_and_failures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.csv"
            write_predictions(path, {"client_2": "Reject", "client_10": "Accept"})
            self.assertTrue(validate_export(path, ["client_2", "client_10"])["valid"])
            self.assertFalse(validate_export(path, ["client_2", "client_10", "client_3"])["valid"])
            path.write_bytes(b"client_2;Reject\r\nclient_2;Accept\r\n")
            report = validate_export(path, ["client_2"])
            self.assertFalse(report["valid"])
            self.assertTrue(any("duplicated" in p for p in report["problems"]))


class SplitTests(unittest.TestCase):
    def test_deterministic_and_grouped(self) -> None:
        base = load_inference_inputs(SYNTHETIC)["client_9000002"]
        records, labels = {}, {}
        for i in range(40):
            p = dict(base.passport, passport_number=f"XB{i:07d}", birth_date=f"19{60 + i % 30}-01-0{1 + i % 9}")
            cp = dict(base.client_profile, passport_number=f"XB{i:07d}", email_address=f"c{i // 2}@example.ch", phone_number=f"+41 44 000 {i:04d}")
            af = dict(base.account_form, passport_number=f"XB{i:07d}", email_address=cp["email_address"], phone_number=cp["phone_number"])
            records[f"client_{i}"] = ClientRecord(p, cp, af, base.client_description)
            labels[f"client_{i}"] = "Accept" if i % 3 else "Reject"
        ds = Dataset(records=records, labels=labels)
        first, second = build_manifest(ds, 7), build_manifest(ds, 7)
        self.assertEqual(json.dumps(first, sort_keys=True), json.dumps(second, sort_keys=True))
        self.assertEqual(first["overlap_checks"]["groups_spanning_splits"], 0)
        self.assertEqual(sum(len(v) for v in split_ids(first).values()), 40)


class LabelSeparationTests(unittest.TestCase):
    def test_records_carry_no_label(self) -> None:
        record = load_inference_inputs(SYNTHETIC)["client_9000001"]
        self.assertFalse(hasattr(record, "label"))
        self.assertEqual(set(record.__dataclass_fields__), {"passport", "client_profile", "account_form", "client_description"})


class DatasetTests(unittest.TestCase):
    def test_archives_and_ids(self) -> None:
        try:
            ds = load_labelled_dataset()
        except Exception as exc:  # archives unavailable on this machine
            self.skipTest(f"labelled archives not available: {exc}")
        self.assertEqual(len(ds.records), 10000)
        self.assertEqual(set(ds.records), set(ds.labels))
        self.assertTrue(all(a.matches_reference for a in ds.archives))


if __name__ == "__main__":
    unittest.main()
