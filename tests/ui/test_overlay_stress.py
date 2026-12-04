"""Overlay history, rendering, and boundedness tests."""

import unittest
from overlay import Overlay


class OverlayStressTests(unittest.TestCase):
    def test_live_preview_is_hidden_by_default_without_a_heading(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            self.assertEqual(overlay.current_label.cget("text"), "")
            self.assertFalse(overlay.preview_enabled)
        finally:
            overlay.close()

    def test_context_menu_and_preview_toggle(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            labels = [overlay.menu.entrycget(i, "label") for i in range(overlay.menu.index("end") + 1)]
            for label in ("模型设置", "使用 AI", "复制全文", "总在最前", "背景色", "透明度", "字体大小", "英文颜色", "中文颜色", "实时预览", "退出"):
                self.assertIn(label, labels)
            self.assertTrue(overlay.root.overrideredirect())
            overlay.preview_var.set(True)
            overlay._toggle_preview()
            self.assertEqual(overlay.current_frame.winfo_manager(), "pack")
            overlay.preview_var.set(False)
            overlay._toggle_preview()
            self.assertEqual(overlay.current_frame.winfo_manager(), "")
        finally:
            overlay.close()

    def test_resize_supports_all_edges_and_negative_screen_coordinates(self):
        start = (100, 100, -500, 60, 400, 300)
        self.assertEqual(Overlay._resized_geometry(start, "nw", 80, 90), (420, 310, -520, 50))
        self.assertEqual(Overlay._resized_geometry(start, "e", 160, 100), (460, 300, -500, 60))
        self.assertEqual(Overlay._resized_geometry(start, "s", 100, 125), (400, 325, -500, 60))
        self.assertEqual(Overlay._resized_geometry(start, "w", 500, 100), (180, 300, -280, 60))

    def test_model_settings_use_compact_window_without_replacing_main_overlay(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            original_geometry = overlay.root.geometry()
            overlay.open_model_settings()
            settings = overlay.settings_window
            self.assertIsNotNone(settings)
            self.assertIsNot(settings, overlay.root)
            self.assertTrue(settings.winfo_exists())
            self.assertEqual(overlay.root.geometry(), original_geometry)
            self.assertEqual(settings.minsize(), (520, 340))
            settings.destroy()
            overlay.settings_window = None
        finally:
            overlay.close()

    def test_term_suggestions_remain_inline(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.show_ai_terms()
            self.assertEqual(overlay.inline_panel.master, overlay.root)
        finally:
            overlay.close()

    def test_english_and_chinese_font_colors_are_independent(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay._set_en_font_color("#ff0000")
            self.assertEqual(overlay.history_text.tag_cget("en", "foreground"), "#ff0000")
            self.assertEqual(overlay.history_text.tag_cget("zh", "foreground"), "#f1f3f5")
            self.assertEqual(overlay.original.cget("fg"), "#ff0000")

            overlay._set_cn_font_color("#0000ff")
            self.assertEqual(overlay.history_text.tag_cget("en", "foreground"), "#ff0000")
            self.assertEqual(overlay.history_text.tag_cget("zh", "foreground"), "#0000ff")
            self.assertEqual(overlay.translation.cget("fg"), "#0000ff")

            overlay._set_font_size(16)
            self.assertEqual(overlay.history_text.tag_cget("en", "foreground"), "#ff0000")
            self.assertEqual(overlay.history_text.tag_cget("zh", "foreground"), "#0000ff")
        finally:
            overlay.close()

    def test_all_visible_backgrounds_use_same_transparency_color(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            self.assertEqual(overlay.root.cget("bg"), overlay.background_color)
            self.assertEqual(overlay.history_text.cget("bg"), overlay.background_color)
            self.assertEqual(overlay.current_frame.cget("bg"), overlay.background_color)
            self.assertEqual(overlay.original.cget("bg"), overlay.background_color)
            self.assertEqual(overlay.translation.cget("bg"), overlay.background_color)
        finally:
            overlay.close()

    def test_term_suggestions_include_only_bilingual_terms(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.set_ai_terms([{"term": "latency", "translation": "延迟", "evidence": "private quote"}])
            self.assertEqual(overlay.ai_terms_text(), "latency — 延迟")
        finally:
            overlay.close()

    def test_credits_are_displayed_separately_from_dollars(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.add_ai_usage({"unit": "credits", "events": [{"credits": 0.125}]})
            self.assertIn("0.125 credits", overlay.cost_label.cget("text"))
            overlay.add_ai_usage({"unit": "usd", "events": [{"cost": 0.05}]})
            self.assertIn("$0.050", overlay.cost_label.cget("text"))
            self.assertIn("0.125 credits", overlay.cost_label.cget("text"))
            overlay.add_ai_usage({"unit": "credits", "events": []})
            self.assertIn("? credits", overlay.cost_label.cget("text"))
        finally:
            overlay.close()

    def test_translations_do_not_add_extra_blank_lines(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(0, "first", "")
            overlay.append_history(1, "second", "translated")
            overlay.update_history(0, "first translation")
            self.assertEqual(overlay.history_text.get("1.0", "end-1c"),
                             "first\nfirst translation\nsecond\ntranslated\n")
        finally:
            overlay.close()

    def test_overlay_keeps_only_configured_history_window(self):
        overlay = Overlay(font_size=14, max_history_records=2)
        overlay.root.withdraw()
        try:
            overlay.append_history(0, "One.", "一。")
            overlay.append_history(1, "Two.", "二。")
            overlay.append_history(2, "Three.", "三。")

            self.assertEqual(overlay.history, [("Two.", "二。"), ("Three.", "三。")])
            self.assertNotIn("One.", overlay.history_text.get("1.0", "end"))
        finally:
            overlay.close()

    def test_history_replacement_preserves_timestamps_for_visible_rows(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0, "Sentence.", "译文。",
                metadata={"start": 61.25, "end": 62.5, "version": 1},
            )
            overlay.replace_history(list(overlay.history))

            self.assertIn("[01:01.250-01:02.500]", overlay.history_text.get("1.0", "end"))
        finally:
            overlay.close()

    def test_history_revision_is_marked_and_previous_text_is_preserved(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0, "Cold site is ready.", "冷藏地点已就绪。",
                metadata={"start": 1.0, "end": 2.0, "version": 1},
            )
            overlay.update_history_original(
                0,
                "The scanner is ready.",
                metadata={
                    "start": 1.0,
                    "end": 2.0,
                    "version": 2,
                    "corrected": True,
                    "previous_original": "Cold site is ready.",
                    "previous_translation": "冷藏地点已就绪。",
                },
                version=2,
            )

            self.assertIn("[已修订] The scanner is ready.", overlay.history_text.get("1.0", "end"))
            self.assertEqual(
                overlay.history_metadata[0]["previous_original"],
                "Cold site is ready.",
            )
            self.assertEqual(
                overlay.history_metadata[0]["previous_translation"],
                "冷藏地点已就绪。",
            )
        finally:
            overlay.close()

    def test_batch_history_revision_redraws_once_and_preserves_scroll_position(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(0, "First old.", "第一句旧译。", metadata={"version": 1})
            overlay.append_history(1, "Second old.", "第二句旧译。", metadata={"version": 1})
            overlay.history_at_bottom = False
            redraws = []
            original_replace = overlay.replace_history
            overlay.replace_history = lambda items: (redraws.append(list(items)), original_replace(items))[1]

            changed = overlay.update_history_window([
                {"record_id": 0, "english": "First revised.", "chinese": "第一句修订。",
                 "version": 2, "metadata": {"version": 2, "corrected": True}},
                {"record_id": 1, "english": "Second old.", "chinese": "第二句译文更新。",
                 "version": 2, "metadata": {"version": 2}},
            ])

            self.assertTrue(changed)
            self.assertEqual(len(redraws), 1)
            self.assertEqual(overlay.history[0], ("First revised.", "第一句修订。"))
            self.assertFalse(overlay.history_at_bottom)
        finally:
            overlay.close()

    def test_corrected_history_removes_stale_review_marker(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0,
                "Suspicious transcript.",
                "待复核译文。",
                metadata={
                    "start": 1.0,
                    "end": 2.0,
                    "version": 1,
                    "review": True,
                    "review_reasons": ["asr_implausible_word_rate"],
                },
            )
            overlay.update_history_original(
                0,
                "Corrected transcript.",
                metadata={
                    "start": 1.0,
                    "end": 2.0,
                    "version": 2,
                    "corrected": True,
                },
                version=2,
            )

            self.assertNotIn("[需要复核]", overlay.history_text.get("1.0", "end"))
            self.assertNotIn("[需要复核]", overlay.bilingual_text())
        finally:
            overlay.close()

    def test_corrected_history_does_not_save_translation_placeholder_as_previous(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0,
                "First transcript.",
                "",
                metadata={"start": 1.0, "end": 2.0, "version": 1},
            )
            overlay.update_history_original(
                0,
                "Corrected transcript.",
                metadata={"start": 1.0, "end": 2.0, "version": 2, "corrected": True},
                version=2,
            )

            self.assertNotIn("[ZH - 修订前]", overlay.bilingual_text())
        finally:
            overlay.close()

    def test_new_preview_clears_translation_from_previous_phrase(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.update_current("First phrase", "第一句")
            overlay.update_current("Next phrase", "")

            self.assertEqual(overlay.translation.cget("text"), "")
        finally:
            overlay.close()

    def test_previous_revision_is_included_in_bilingual_export(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0,
                "The scanner is available.",
                "扫描工具可用。",
                metadata={
                    "start": 1.0,
                    "end": 2.0,
                    "version": 2,
                    "corrected": True,
                    "previous_original": "The site is available.",
                    "previous_translation": "冷藏地点可用。",
                },
            )

            export = overlay.bilingual_text()

            self.assertIn("[EN - 修订前] The site is available.", export)
            self.assertIn("[ZH - 修订前] 冷藏地点可用。", export)
        finally:
            overlay.close()

    def test_export_includes_relative_timestamps_and_review_marker(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0,
                "Grafana helps teams.",
                "Grafana 帮助团队。",
                metadata={"start": 12.5, "end": 14.0, "version": 1},
            )

            text = overlay.bilingual_text()

            self.assertIn("[00:12.500-00:14.000] [EN] Grafana helps teams.", text)
            self.assertIn("[ZH] Grafana 帮助团队。", text)
            overlay.mark_history_for_review(0)
            self.assertIn("[需要复核]", overlay.bilingual_text())
            self.assertIn("[需要复核]", overlay.history_text.get("1.0", "end"))
        finally:
            overlay.close()

    def test_review_marker_is_rendered_for_new_and_revised_history(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0, "First transcript.", "第一句。",
                metadata={"version": 1, "review": True},
            )
            self.assertIn("[需要复核]", overlay.history_text.get("1.0", "end"))

            overlay.update_history_original(
                0, "Revised transcript.",
                metadata={"version": 2, "review": True, "corrected": True},
                version=2,
            )
            rendered = overlay.history_text.get("1.0", "end")
            self.assertIn("[需要复核]", rendered)
            self.assertIn("[已修订] Revised transcript.", rendered)
        finally:
            overlay.close()

    def test_copy_english_excludes_unconfirmed_live_preview(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_english("temporary preview")
            overlay.copy_english()

            self.assertEqual(overlay.status.cget("text"), "还没有可复制的英文记录")
        finally:
            overlay.close()

    def test_copy_english_includes_timestamps_and_review_marker(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            overlay.append_history(
                0, "Please review this result.", "请复核此结果。",
                metadata={"start": 8.25, "end": 9.5, "version": 1, "review": True},
            )
            overlay.copy_english()

            copied = overlay.root.clipboard_get()
            self.assertIn("[00:08.250-00:09.500]", copied)
            self.assertIn("[需要复核] Please review this result.", copied)
        finally:
            overlay.close()

    def test_overlay_handles_400_sentences_without_crashing(self):
        overlay = Overlay(font_size=14)
        overlay.root.withdraw()
        try:
            for i in range(400):
                overlay.append_history(i, f"English sentence {i}.", f"中文翻译 {i}。")

            self.assertEqual(len(overlay.history), 400)

            # Test updating translation and original at various points
            overlay.update_history(0, "首句翻译更新")
            overlay.update_history(250, "中段翻译更新")
            overlay.update_history(399, "末句翻译更新")
            overlay.update_history_original(250, "Updated English 250.")

            self.assertEqual(overlay.history[0][1], "首句翻译更新")
            self.assertEqual(overlay.history[250][0], "Updated English 250.")
            self.assertEqual(overlay.history[250][1], "翻译中...")
            self.assertEqual(overlay.history[399][1], "末句翻译更新")

            overlay.append_history(
                400, "Timed sentence.", "定时句。",
                metadata={"start": 12.5, "end": 14.0, "version": 2},
            )
            self.assertIn("[00:12.500-00:14.000]", overlay.history_text.get("1.0", "end"))
            self.assertFalse(overlay.update_history(400, "过期翻译", version=1))
            self.assertTrue(overlay.update_history(400, "新翻译", version=2))
            self.assertEqual(overlay.history[400][1], "新翻译")
            self.assertFalse(
                overlay.update_history_original(
                    400, "Stale original.", metadata={"version": 1}
                )
            )

            overlay.replace_history([("Replacement sentence.", "新句子。")])
            self.assertEqual(len(overlay.history_metadata), 1)
            self.assertEqual(overlay.history[0], ("Replacement sentence.", "新句子。"))

            # Check that the text widget content exists and is not empty/blank
            text_content = overlay.history_text.get("1.0", "end")
            self.assertIn("Replacement sentence.", text_content)
            self.assertIn("Replacement sentence.", text_content)
            self.assertIn("新句子。", text_content)
        finally:
            overlay.close()


if __name__ == "__main__":
    unittest.main()
