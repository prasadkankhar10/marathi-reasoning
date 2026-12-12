"""Unit tests for src/score.py covering tricky extraction and edge cases."""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from score import extract_answer, gold_number, last_boxed, score


class TestScore(unittest.TestCase):
    def test_simple_boxed_integer(self):
        out = "Let me think.\n</think>\nThe answer is \\boxed{18}."
        res = score(out, 18.0, "stop")
        self.assertTrue(res["correct"])
        self.assertEqual(res["pred"], 18.0)
        self.assertEqual(res["found_by"], "boxed")
        self.assertFalse(res["truncated"])

    def test_devanagari_digits_in_boxed(self):
        out = "सोडवणूक\n</think>\nअंतिम उत्तर: \\boxed{१८}."
        res = score(out, 18.0, "stop")
        self.assertTrue(res["correct"])
        self.assertEqual(res["pred"], 18.0)
        self.assertEqual(res["found_by"], "boxed")

    def test_currency_and_commas_western(self):
        out = "Done.</think>Total cost is \\boxed{\\$1,250}."
        res = score(out, 1250.0, "stop")
        self.assertTrue(res["correct"])
        self.assertEqual(res["pred"], 1250.0)

    def test_indian_comma_format(self):
        out = "Done.</think>Total is \\boxed{1,00,000}."
        res = score(out, 100000.0, "stop")
        self.assertTrue(res["correct"])
        self.assertEqual(res["pred"], 100000.0)

    def test_nested_braces_inside_boxed(self):
        out = "Done.</think>\\boxed{\\text{Rs. } 42.5}"
        self.assertEqual(last_boxed(out), "\\text{Rs. } 42.5")
        pred, how = extract_answer(out.split("</think>")[1])
        self.assertEqual(pred, 42.5)
        self.assertEqual(how, "boxed")

    def test_missing_box_falls_back_to_last_number(self):
        out = "Step 1.</think>First we get 10, then we add 5 to get 15."
        res = score(out, 15.0, "stop")
        self.assertTrue(res["correct"])
        self.assertEqual(res["found_by"], "last_number")

    def test_truncated_missing_close_think(self):
        out = "Still thinking about 72 and stuff..."
        res = score(out, 72.0, "stop")
        self.assertFalse(res["correct"])
        self.assertIsNone(res["pred"])
        self.assertEqual(res["found_by"], "none")
        self.assertTrue(res["truncated"])

    def test_truncated_finish_reason_length(self):
        out = "Thinking.</think>\\boxed{72}"
        res = score(out, 72.0, "length")
        self.assertTrue(res["truncated"])
        self.assertEqual(res["pred"], 72.0)

    def test_negative_decimal_answer(self):
        out = "Thinking.</think>\\boxed{-3.75}"
        res = score(out, -3.75, "stop")
        self.assertTrue(res["correct"])

    def test_gold_number_gsm8k_solution_string(self):
        self.assertEqual(gold_number("10 + 62 = 72\n#### 72"), 72.0)
        self.assertEqual(gold_number("#### १,२५०"), 1250.0)
        self.assertEqual(gold_number(42), 42.0)


if __name__ == "__main__":
    unittest.main()
