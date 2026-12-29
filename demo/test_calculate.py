"""Offline tests for the public Space's calculator."""
from decimal import Inexact, ROUND_DOWN, localcontext
from unittest import TestCase

from demo.space import calculate


class Calculate(TestCase):
    def test_arithmetic_precedence_and_decimal_input(self):
        cases = {
            "2 + 3 * (4 - 1)": "11",
            "−2^2 + 10 ÷ 2 × 3": "11",
            "3**-2": "0.1111111111111111111111111111",
            "5 % 2": "1",
            "0.1 + .2": "0.3",
            "1e-3 + .002": "0.003",
            "0 - 0": "0",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(calculate.evaluate(query), expected)

    def test_arithmetic_does_not_use_the_callers_decimal_context(self):
        with localcontext() as context:
            context.prec = 2
            context.rounding = ROUND_DOWN
            context.traps[Inexact] = True
            self.assertEqual(calculate.evaluate("1 / 3"), "0.3333333333333333333333333333")
            self.assertEqual(context.prec, 2)

    def test_common_unit_and_temperature_conversions(self):
        cases = {
            "12 mi to km": "19.312128 km",
            "1.609344 km in miles": "1 mi",
            "2 kilometres to meters": "2000 m",
            "24 in in feet": "2 ft",
            "68 Fahrenheit in Celsius": "20 °C",
            "5ft to in": "60 in",
            "16 oz to lb": "1 lb",
            "1 gal to cup": "16 US cup",
            "250 mL to L": "0.25 L",
            "2 h to min": "120 min",
            "10 m/s to km/h": "36 km/h",
            "20 C to F": "68 °F",
            "-40 °F to °C": "-40 °C",
            "32 F to K": "273.15 K",
            "273.15 K to F": "32 °F",
            "0 C to C": "0 °C",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(calculate.evaluate(query), expected)

    def test_iso_date_math_handles_leap_days_and_signed_differences(self):
        cases = {
            "2024-02-28 + 1 day": "2024-02-29",
            "2024-03-01 - 1": "2024-02-29",
            "2024-12-31+1 days": "2025-01-01",
            "2024-03-01 - 2024-02-28": "2 days",
            "2024-02-28 - 2024-02-29": "-1 day",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(calculate.evaluate(query), expected)

    def test_rejects_invalid_or_expensive_inputs_without_echoing_them(self):
        bad_queries = (
            None, "", "   ", "x" * 161, "1 " * 81, "1\n+ 2",
            "__import__('os').environ['PRIVATE_KEY']", "2; 3", "(1).__class__",
            "[1] * 2", "1j", "0xff", "1_000", "True + 1", "2//3", "2...3",
            "1/0", "0**-1", "(-2)**0.5", "2**99999999", "9**9**9",
            "1e99999999999999", "1e-99999999999999", "+".join(["1"] * 22),
            "12 mi to kg", "3 C to km", "1 NaN to m", "2 miles in hours", "1 mile in km extra",
            "2023-02-29 + 1 day", "2024-01-01 + 12345678", "0001-01-01 - 1",
            "9999-12-31 + 1 day", "2024-02-29 + 1 year",
        )
        for query in bad_queries:
            with self.subTest(query=query):
                with self.assertRaisesRegex(ValueError, r"^Invalid calculation\.$") as error:
                    calculate.evaluate(query)
                self.assertIsNone(error.exception.__context__)

    def test_tool_instruction_fits_the_model_description_limit(self):
        self.assertLessEqual(len(calculate.DESCRIPTION), 280)
