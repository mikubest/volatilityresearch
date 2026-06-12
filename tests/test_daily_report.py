import unittest

from jobs.daily_report import (
    _default_ai_model,
    _extract_response_text,
    _resolve_ai_api_key,
    _rule_based_markdown,
    generate_markdown_report,
)


class TestDailyReport(unittest.TestCase):
    def test_extract_response_text_from_output_text(self):
        self.assertEqual(_extract_response_text({"output_text": " hello "}), "hello")

    def test_extract_response_text_from_output_content(self):
        data = {"output": [{"content": [{"type": "output_text", "text": "report"}]}]}
        self.assertEqual(_extract_response_text(data), "report")

    def test_rule_based_report_without_ai_key(self):
        context = {
            "symbol": "588000",
            "report_date": "2026-06-08",
            "market_source": "sample",
            "history_status": "skipped",
            "quality": {"contracts": 10, "usable_contracts": 8},
            "latest_volatility": {"date": "2026-06-04", "garch11_vol": 0.4},
            "option_summary": {"avg_iv": 0.3},
        }
        markdown, status = generate_markdown_report(context, use_ai=False, provider="openai", model="test-model")

        self.assertEqual(status, "disabled")
        self.assertIn("588000 期权每日研究报告", markdown)
        self.assertIn("不构成投资建议", markdown)

    def test_deepseek_without_key_falls_back(self):
        markdown, status = generate_markdown_report(
            {"symbol": "588000", "report_date": "2026-06-08"},
            use_ai=True,
            provider="deepseek",
            model="deepseek-chat",
        )

        self.assertEqual(status, "skipped_no_deepseek_api_key")
        self.assertIn("588000 期权每日研究报告", markdown)

    def test_ai_config_values(self):
        config = {"ai": {"provider": "deepseek", "model": "deepseek-chat", "api_key": "secret"}}

        self.assertEqual(_default_ai_model("deepseek", config), "deepseek-chat")
        self.assertEqual(_resolve_ai_api_key("deepseek", config), "secret")

    def test_rule_based_markdown_contains_state_section(self):
        markdown = _rule_based_markdown(
            {
                "symbol": "588000",
                "report_date": "2026-06-08",
                "market_source": "sample",
                "history_status": "skipped",
                "state_stats": {
                    "1d": {
                        "directional_kmeans": [
                            {"state": "up_high_vol", "count": 3, "expected_5d_return": 0.01, "positive_rate": 0.6}
                        ],
                        "tests": {"up_high_vs_up_low": {"mean_diff": 0.02, "p_value_approx": 0.2}},
                    }
                },
            }
        )

        self.assertIn("KMeans 状态观察", markdown)
        self.assertIn("up_high_vol", markdown)


if __name__ == "__main__":
    unittest.main()
