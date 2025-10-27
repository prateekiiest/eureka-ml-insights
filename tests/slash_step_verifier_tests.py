"""Unit tests for SlashStepVerifierTransform using unittest loader."""

import unittest

import pandas as pd

from eureka_ml_insights.data_utils.transform import SlashStepVerifierTransform


class TestSlashStepVerifier(unittest.TestCase):
    def test_slash_step_verifier_correct_on_first_step(self):
        """Verifier should mark correct when target appears in the first step."""
        dataframe = pd.DataFrame(
            [
                {
                    "model_output": "right / down / left",
                    "ground_truth": "right",
                    "is_valid": True,
                }
            ]
        )

        transform = SlashStepVerifierTransform()
        out_df = transform.transform(dataframe.copy())

        self.assertEqual(out_df.loc[0, "verification_result"], "correct")
        trace = out_df.loc[0, "verification_trace"]
        self.assertIsInstance(trace, list)
        self.assertGreaterEqual(len(trace), 1)
        self.assertEqual(trace[0]["result"], "correct")

    def test_slash_step_verifier_incorrect_when_no_match(self):
        """Verifier should be incorrect when target never appears."""
        dataframe = pd.DataFrame(
            [
                {
                    "model_output": "up / up / up",
                    "ground_truth": "right",
                    "is_valid": True,
                }
            ]
        )

        transform = SlashStepVerifierTransform()
        out_df = transform.transform(dataframe.copy())

        self.assertEqual(out_df.loc[0, "verification_result"], "incorrect")
        trace = out_df.loc[0, "verification_trace"]
        self.assertTrue(all(step["result"] == "incorrect" for step in trace))


if __name__ == "__main__":
    unittest.main()
