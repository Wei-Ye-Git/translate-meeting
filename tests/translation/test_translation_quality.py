"""Heuristic translation-quality issue detection tests."""

import unittest

from translator import translation_quality_issues


class TranslationQualityTests(unittest.TestCase):
    def test_compact_arithmetic_translation_keeps_all_content(self):
        self.assertEqual(translation_quality_issues("2 plus 2 should be 4.", "2+2应该是4。"), [])
        self.assertIn("possible_content_omission",
                      translation_quality_issues("2 plus 2 should be 4.", "2、2、4。"))

    def test_quality_issues_keep_short_incomplete_phrases_out_of_omission_warning(self):
        self.assertNotIn(
            "possible_content_omission",
            translation_quality_issues(
                "Please confirm the final deployment plan.", "请确认最终部署计划。"
            ),
        )

    def test_accepts_concise_translation_of_instantiated_calculator(self):
        self.assertNotIn(
            "possible_content_omission",
            translation_quality_issues(
                "Some kind of calculator that gets instantiated.",
                "某种被实例化的计算器。",
            ),
        )

    def test_accepts_concise_translation_of_short_comparison_prompt(self):
        self.assertNotIn(
            "possible_content_omission",
            translation_quality_issues(
                "So just a little compare, right?", "比较一下，对吗？"
            ),
        )

    def test_detects_lost_numeric_values(self):
        self.assertIn(
            "missing_numbers",
            translation_quality_issues("We need 3 servers by 2027.", "我们需要服务器。"),
        )

    def test_detects_untranslated_or_empty_output(self):
        self.assertIn("empty_translation", translation_quality_issues("Please confirm.", ""))
        self.assertIn(
            "mostly_untranslated",
            translation_quality_issues(
                "Please confirm the final deployment plan.",
                "Please confirm the final deployment plan.",
            ),
        )

    def test_accepts_chinese_translation_with_preserved_numbers(self):
        self.assertEqual(
            translation_quality_issues(
                "We need 3 servers by 2027.", "我们需要 3 台服务器，截止时间为 2027 年。"
            ),
            [],
        )

    def test_accepts_numbers_adjacent_to_chinese_characters(self):
        self.assertNotIn(
            "missing_numbers",
            translation_quality_issues(
                "Because we found about 15,0 to 20,0 reasons.",
                "因为我们发现了大约15,0到20,0个原因。",
            ),
        )

    def test_still_detects_a_number_omitted_from_chinese_translation(self):
        self.assertIn(
            "missing_numbers",
            translation_quality_issues(
                "We need 3 servers by 2027.", "我们需要服务器，截止时间为2027年。"
            ),
        )

    def test_detects_possible_missing_negation(self):
        self.assertIn(
            "possible_missing_negation",
            translation_quality_issues("We do not approve the proposal.", "我们批准了该提案。"),
        )

    def test_accepts_whether_translation_of_or_not_negation(self):
        self.assertNotIn(
            "possible_missing_negation",
            translation_quality_issues(
                "You will see the result when something goes wrong or not.",
                "无论是否出错，你都会看到结果。",
            ),
        )

    def test_detects_semantically_incomplete_chinese_translation(self):
        issues = translation_quality_issues(
            "We can proactively test different levels of load for different scenarios.",
            "我们可以主动测试。",
        )
        self.assertIn("possible_content_omission", issues)

    def test_accepts_concise_chinese_translation_of_short_sentence(self):
        self.assertEqual(
            translation_quality_issues("Will the application remain responsive?", "应用能否保持响应？"),
            [],
        )

    def test_accepts_concise_chinese_translation_of_medium_sentence(self):
        self.assertEqual(
            translation_quality_issues(
                "Instead of saying the application feels slow, we can use data.",
                "与其说应用感觉慢，不如用数据说明。",
            ),
            [],
        )

    def test_detects_target_phrase_omission(self):
        self.assertIn(
            "possible_content_omission",
            translation_quality_issues("We will update the database tomorrow.", "明天。"),
        )

    def test_detects_mixed_language_output(self):
        issues = translation_quality_issues(
            "We should review the deployment plan before release.",
            "我们 should review the deployment plan 后再发布。",
        )

        self.assertIn("mixed_language_output", issues)

    def test_detects_missing_condition_or_contrast_marker(self):
        issues = translation_quality_issues(
            "We can deploy it unless the validation fails.",
            "验证失败时我们可以部署。",
        )

        self.assertIn("possible_missing_contrast_or_condition", issues)

    def test_does_not_treat_embedded_however_as_a_contrast(self):
        self.assertNotIn(
            "possible_missing_contrast_or_condition",
            translation_quality_issues(
                "Whatever you want to call it, however you want to get it we will come to it.",
                "无论你想怎么称呼它、怎么实现它，我们之后都会讲到。",
            ),
        )

    def test_accepts_common_chinese_contrast_and_restriction_markers(self):
        for translated in ("但这种行为需要停止。", "你只能使用这个。"):
            with self.subTest(translated=translated):
                self.assertNotIn(
                    "possible_missing_contrast_or_condition",
                    translation_quality_issues("But this behavior needs to stop.", translated),
                )


if __name__ == "__main__":
    unittest.main()
