#!/usr/bin/env python3
"""Regression tests for universal S2TT dual-language inference and target-language routing."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import generate_predictions_via_server as gen  # noqa: E402
import model_wrapper_mcp_server as mcp_server  # noqa: E402
import resolve_evaluation_route_plan as route_plan  # noqa: E402
import run_eval  # noqa: E402
from sure.runtime.evaluation.task_registry import allows_empty_prediction  # noqa: E402
from validate_prediction_files import validate_prediction_file  # noqa: E402


class S2TTDualLanguageTests(unittest.TestCase):
    def test_mcp_tool_schema_exposes_s2tt_language_fields(self) -> None:
        schema = mcp_server._tool_schema("s2tt")
        self.assertEqual(schema["required"], ["audio_path"])
        for field in ("audio_path", "source_lang", "target_lang", "source_language", "target_language", "language"):
            self.assertIn(field, schema["properties"])

    def test_build_tool_arguments_propagates_s2tt_source_and_target_languages(self) -> None:
        sample = {
            "key": "utt_fr_1",
            "task": "S2TT",
            "language": "fr",
            "source_language": "fr",
            "target_language": "en",
        }
        args = gen._build_tool_arguments(
            repo_root=Path("/tmp"),
            sample=sample,
            task="S2TT",
            language="fr",
            argument_name="audio_path",
            audio_path=Path("/tmp/utt_fr_1.wav"),
            output_audio_dir=Path("/tmp/out"),
        )
        self.assertEqual(args["audio_path"], "/tmp/utt_fr_1.wav")
        self.assertEqual(args["source_lang"], "fr")
        self.assertEqual(args["source_language"], "fr")
        self.assertEqual(args["language"], "fr")
        self.assertEqual(args["target_lang"], "en")
        self.assertEqual(args["target_language"], "en")

    def test_route_plan_uses_target_language_for_s2tt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            input_path = Path(tmp) / "eval_input_resolved.json"
            input_path.write_text(
                json.dumps(
                    {
                        "datasets": [
                            {
                                "name": "covost2_fr2en_test__unversioned",
                                "task": "S2TT",
                                "language": "fr",
                                "source_language": "fr",
                                "target_language": "en",
                                "default_metrics": ["bleu", "chrf"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            seen: list[tuple[str, str]] = []

            def fake_discover(_root: Path, task: str, language: str) -> dict:
                seen.append((task, language))
                return {"supported_metrics": ["bleu", "chrf"], "default_metrics": ["bleu"], "route_choices": [], "catalog_entries": []}

            def fake_plan(_root: Path, task: str, language: str, metrics: list[str]) -> dict:
                seen.append((task, language))
                return {"status": "ready", "can_run_now": True, "selected_routes": [], "blocking_issues": [], "next_steps": []}

            with (
                mock.patch.object(route_plan, "resolve_engine_root", return_value=("submodule", Path("/engine"))),
                mock.patch.object(route_plan, "ensure_evaluation_runtime", return_value={"status": "ready"}),
                mock.patch.object(route_plan, "_engine_commit", return_value="abc123"),
                mock.patch.object(route_plan, "discover_engine_capabilities", side_effect=fake_discover),
                mock.patch.object(route_plan, "build_engine_plan", side_effect=fake_plan),
            ):
                payload = route_plan.build_route_plan(input_path)

            self.assertTrue(payload["can_run_now"])
            self.assertEqual(seen, [("S2TT", "en"), ("s2tt", "en")])
            self.assertEqual(payload["datasets"][0]["language"], "en")

    def test_run_eval_pipeline_selection_uses_target_language_for_s2tt(self) -> None:
        imported = [
            {
                "dataset": "covost2_fr2en_test__unversioned",
                "task": "S2TT",
                "language": "fr",
                "target_language": "en",
            }
        ]
        seen_languages: list[str] = []

        def fake_describe(*, engine_root: Path, task: str, language: str, metric: str, timeout: int) -> dict:
            seen_languages.append(language)
            return {"pipeline_id": f"s2tt.{language}.{metric}.sacrebleu_{language}_v1"}

        with mock.patch("evaluate_predictions._describe_external_pipeline", side_effect=fake_describe):
            pids, _ = run_eval._pipeline_ids_for_metrics(["bleu", "chrf"], engine_root=Path("/engine"), imported=imported)

        self.assertEqual(seen_languages, ["en", "en"])
        self.assertEqual(pids, ["s2tt.en.bleu.sacrebleu_en_v1", "s2tt.en.chrf.sacrebleu_en_v1"])

    def test_s2tt_allows_empty_prediction_by_default_and_respects_strict_flag(self) -> None:
        self.assertTrue(allows_empty_prediction("s2tt"))
        projection, normalized = gen._normalize_prediction_payload({"translation": ""}, task="S2TT")
        self.assertEqual(projection, "")
        self.assertEqual(normalized, {"translation": "", "text": ""})

        class Manager:
            def normalize_dataset_name(self, name: str) -> str:
                return name

            def get_jsonl_path(self, name: str) -> Path:
                return reference_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference_path = root / "reference.jsonl"
            reference_path.write_text(
                '{"key":"empty","task":"S2TT"}\n{"key":"nonempty","task":"S2TT"}\n',
                encoding="utf-8",
            )
            prediction_path = root / "s2tt.txt"
            prediction_path.write_text("empty\t\nnonempty\thello world\n", encoding="utf-8")
            (root / "s2tt.jsonl").write_text(
                '{"key":"empty","task":"S2TT","prediction":{"translation":"","text":""},"normalized_prediction":""}\n'
                '{"key":"nonempty","task":"S2TT","prediction":{"translation":"hello world","text":"hello world"},"normalized_prediction":"hello world"}\n',
                encoding="utf-8",
            )
            default_result = validate_prediction_file(Manager(), "s2tt", prediction_path)
            self.assertTrue(default_result["is_valid"])
            self.assertEqual(default_result["empty_prediction_keys"], ["empty"])
            self.assertEqual(default_result["contract_violation_keys"], [])

            strict_result = validate_prediction_file(Manager(), "s2tt", prediction_path, require_nonempty=True)
            self.assertFalse(strict_result["is_valid"])
            self.assertEqual(strict_result["empty_prediction_keys"], ["empty"])
            self.assertEqual(strict_result["contract_violation_keys"], ["empty"])


if __name__ == "__main__":
    unittest.main()
