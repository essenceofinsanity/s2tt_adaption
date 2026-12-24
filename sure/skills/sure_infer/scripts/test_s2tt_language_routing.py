#!/usr/bin/env python3
"""Regression tests for universal S2TT dual-language inference and target-language routing."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import dataset_languages  # noqa: E402
import evaluate_predictions  # noqa: E402
import generate_predictions_via_server as gen  # noqa: E402
import model_wrapper_mcp_server as mcp_server  # noqa: E402
import resolve_eval_input  # noqa: E402
import resolve_evaluation_route_plan as route_plan  # noqa: E402
import run_eval  # noqa: E402
from sure.runtime.evaluation.task_registry import allows_empty_prediction  # noqa: E402
from sure_eval.core.config import Config  # noqa: E402
from sure_eval.datasets import DatasetManager, source_resolver  # noqa: E402
from sure_eval.datasets.dataset_manager import PROJECTION_FORMAT_VERSION  # noqa: E402
from test_source_conversion import make_manager, make_s2tt_source_tree  # noqa: E402
from validate_prediction_files import validate_prediction_file  # noqa: E402


class S2TTDualLanguageTests(unittest.TestCase):
    def test_mcp_tool_schema_exposes_s2tt_language_fields(self) -> None:
        schema = mcp_server._tool_schema("s2tt")
        self.assertEqual(schema["required"], ["audio_path"])
        for field in ("audio_path", "source_lang", "target_lang", "source_language", "target_language", "language"):
            self.assertIn(field, schema["properties"])

    def test_dataset_languages_rejects_alias_conflicts_and_missing_s2tt_target(self) -> None:
        self.assertEqual(
            dataset_languages.resolve_dataset_languages({"language": "fr", "translation_language": "en"}),
            ("fr", "en"),
        )
        self.assertEqual(
            dataset_languages.resolve_evaluation_language(
                {"task": "S2TT", "source_language": "fr", "target_language": "en"}
            ),
            "en",
        )
        with self.assertRaisesRegex(ValueError, "conflicting source language aliases"):
            dataset_languages.resolve_dataset_languages({"source_language": "fr", "language": "en"})
        with self.assertRaisesRegex(ValueError, "conflicting target language aliases"):
            dataset_languages.resolve_dataset_languages({"target_language": "en", "translation_language": "zh"})
        for bad_target in ("", "auto"):
            with self.subTest(bad_target=bad_target):
                with self.assertRaisesRegex(ValueError, "requires an explicit target_language"):
                    dataset_languages.resolve_evaluation_language(
                        {"name": "covost2_fr2en", "task": "S2TT", "language": "fr", "target_language": bad_target}
                    )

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

        with self.assertRaisesRegex(ValueError, "requires an explicit target_language"):
            gen._build_tool_arguments(
                repo_root=Path("/tmp"),
                sample={"key": "utt_fr_stale", "task": "S2TT", "language": "fr"},
                task="S2TT",
                language="fr",
                argument_name="audio_path",
                audio_path=Path("/tmp/utt_fr_stale.wav"),
                output_audio_dir=Path("/tmp/out"),
            )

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

    def test_route_plan_blocks_s2tt_missing_target_language(self) -> None:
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
                                "default_metrics": ["bleu"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            with (
                mock.patch.object(route_plan, "resolve_engine_root", return_value=("submodule", Path("/engine"))),
                mock.patch.object(route_plan, "ensure_evaluation_runtime", return_value={"status": "ready"}),
                mock.patch.object(route_plan, "_engine_commit", return_value="abc123"),
            ):
                payload = route_plan.build_route_plan(input_path)

            self.assertFalse(payload["can_run_now"])
            self.assertTrue(any("target_language" in issue for issue in payload["blocking_issues"]))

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

    def test_evaluate_predictions_main_preflight_and_describe_use_target_language_for_metric(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets_root = root / "datasets"
            jsonl_dir = datasets_root / "sure_benchmark" / "jsonl"
            jsonl_dir.mkdir(parents=True)
            dataset_name = "demo_fr2en__v1__s2tt"
            (jsonl_dir / f"{dataset_name}.jsonl").write_text(
                json.dumps(
                    {
                        "key": "utt1",
                        "path": str(root / "utt1.wav"),
                        "task": "S2TT",
                        "language": "fr",
                        "source_language": "fr",
                        "target_language": "en",
                        "target": "hello world",
                        "source": "bonjour le monde",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            pred_path = root / f"{dataset_name}.txt"
            pred_path.write_text("utt1\thello world\n", encoding="utf-8")
            config_path = root / "config.yaml"
            config_path.write_text(f"data:\n  datasets: {datasets_root}\n", encoding="utf-8")

            seen_describe_languages: list[str] = []

            def fake_describe(
                *,
                engine_root: Path,
                task: str,
                language: str,
                metric: str | None,
                pipeline_id: str | None = None,
                timeout: int,
            ) -> dict:
                seen_describe_languages.append(language)
                if language != "en":
                    raise RuntimeError(f"unsupported route {task}/{language}/{metric}")
                return {
                    "pipeline_id": "s2tt.en.bleu.sacrebleu_en_v1",
                    "metric": "bleu",
                    "required_roles": ["hyp", "ref"],
                    "nodes": [{"node_id": "scoring/sacrebleu"}],
                }

            fake_result = {
                "dataset": dataset_name,
                "jsonl_path": str(jsonl_dir / f"{dataset_name}.jsonl"),
                "prediction_path": str(pred_path),
                "task": "S2TT",
                "language": "en",
                "metric": "bleu",
                "score": 100.0,
                "rps": None,
                "num_samples": 1,
                "evaluation_backend": "external",
                "evaluator_version": "sure-evaluation",
                "pipeline_id": "s2tt.en.bleu.sacrebleu_en_v1",
                "evaluation_context": {"nodes": ["scoring/sacrebleu"]},
                "details": {},
            }

            with (
                mock.patch.object(evaluate_predictions, "resolve_engine_root", return_value=("submodule", Path("/engine"))),
                mock.patch.object(evaluate_predictions, "_evaluation_runtime_binding", return_value={"status": "ready"}),
                mock.patch.object(evaluate_predictions, "_describe_external_pipeline", side_effect=fake_describe),
                mock.patch.object(evaluate_predictions, "evaluate_prediction_file_external", return_value=fake_result),
                contextlib.redirect_stdout(io.StringIO()),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "evaluate_predictions.py",
                        "--dataset",
                        dataset_name,
                        "--pred",
                        dataset_name,
                        str(pred_path),
                        "--config",
                        str(config_path),
                        "--evaluation-backend",
                        "external",
                        "--metric",
                        "bleu",
                    ],
                ),
            ):
                rc = evaluate_predictions.main()

            self.assertEqual(rc, 0)
            self.assertEqual(seen_describe_languages, ["en", "en"])

            # _peek_dataset_task_language keeps its source-language contract.
            manager = DatasetManager(Config.from_yaml(config_path))
            self.assertEqual(
                evaluate_predictions._peek_dataset_task_language(manager, dataset_name),
                ("S2TT", "fr"),
            )

    def test_archived_s2tt_snapshot_missing_target_language_is_rejected_without_rewrite(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            datasets_root = root / "datasets"
            jsonl_dir = datasets_root / "sure_benchmark" / "jsonl"
            jsonl_dir.mkdir(parents=True)
            dataset_name = "archived_s2tt__v1__s2tt"
            snapshot_path = jsonl_dir / f"{dataset_name}.jsonl"
            original_content = (
                json.dumps(
                    {
                        "key": "utt1",
                        "path": str(root / "utt1.wav"),
                        "task": "S2TT",
                        "language": "fr",
                        "target": "hello world",
                    }
                )
                + "\n"
            )
            snapshot_path.write_text(original_content, encoding="utf-8")
            pred_path = root / f"{dataset_name}.txt"
            pred_path.write_text("utt1\thello world\n", encoding="utf-8")
            config_path = root / "config.yaml"
            config_path.write_text(f"data:\n  datasets: {datasets_root}\n", encoding="utf-8")

            with (
                mock.patch.object(evaluate_predictions, "resolve_engine_root", return_value=("submodule", Path("/engine"))),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "evaluate_predictions.py",
                        "--dataset",
                        dataset_name,
                        "--pred",
                        dataset_name,
                        str(pred_path),
                        "--config",
                        str(config_path),
                        "--evaluation-backend",
                        "external",
                        "--metric",
                        "bleu",
                    ],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "requires an explicit target_language"):
                    evaluate_predictions.main()

            # Archived reference snapshot must never be rewritten on disk.
            self.assertEqual(snapshot_path.read_text(encoding="utf-8"), original_content)

    def test_stale_s2tt_projection_cache_is_rebuilt_and_reaches_tool_arguments(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "src"
            with mock.patch.dict(os.environ, {source_resolver.SOURCE_ROOT_ENV: str(source_root)}):
                dataset_root = make_s2tt_source_tree(
                    source_root,
                    "mini_fr2en",
                    '{"audio": {"speech": {"language": "fr", "translation_language": "en"}}}',
                )
                manager = make_manager(root)
                ref = source_resolver.resolve_site_source_entry(str(dataset_root))
                projection_name = manager.source_projection_name(ref.dataset_id, "S2TT")
                stale_jsonl = manager.jsonl_dir / f"{projection_name}.jsonl"
                stale_jsonl.write_text(
                    json.dumps(
                        {
                            "key": "utt1",
                            "path": str(dataset_root / "utt1.wav"),
                            "task": "S2TT",
                            "language": "fr",
                            "target": "In the process of bidding for the Winter Olympics",
                            "source": "在此次申办冬奥会的过程中",
                            "metadata": {
                                "source": "site_dataset_pool",
                                "source_dataset_root": ref.source_root,
                                "source_dataset_name": ref.source_dataset_name,
                                "version_id": ref.version_id,
                            },
                        }
                    )
                    + "\n",
                    encoding="utf-8",
                )

                self.assertFalse(manager.is_source_projection_current(stale_jsonl, ref, "S2TT"))

                details = resolve_eval_input._dataset_details(manager, [str(dataset_root)], [], None)
                self.assertEqual(details[0]["source_language"], "fr")
                self.assertEqual(details[0]["target_language"], "en")

                plan_args = argparse.Namespace(max_samples=0, num_workers=1, device="cpu")
                resolve_eval_input._plan_workers(plan_args, manager, details)

                rebuilt_row = json.loads(stale_jsonl.read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(rebuilt_row["metadata"]["projection_format_version"], PROJECTION_FORMAT_VERSION)
                self.assertEqual(rebuilt_row["source_language"], "fr")
                self.assertEqual(rebuilt_row["target_language"], "en")
                self.assertTrue(manager.is_source_projection_current(stale_jsonl, ref, "S2TT"))

                tool_args = gen._build_tool_arguments(
                    repo_root=root,
                    sample=rebuilt_row,
                    task="S2TT",
                    language=rebuilt_row["language"],
                    argument_name="audio_path",
                    audio_path=Path(rebuilt_row["path"]),
                    output_audio_dir=root / "out",
                )
                self.assertEqual(tool_args["source_lang"], "fr")
                self.assertEqual(tool_args["source_language"], "fr")
                self.assertEqual(tool_args["target_lang"], "en")
                self.assertEqual(tool_args["target_language"], "en")

    def test_removed_source_target_language_invalidates_cached_s2tt_projection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source_root = root / "src"
            with mock.patch.dict(os.environ, {source_resolver.SOURCE_ROOT_ENV: str(source_root)}):
                dataset_root = make_s2tt_source_tree(
                    source_root, "mini_fr2en",
                    '{"task":"S2TT","audio":{"speech":{"language":"fr","translation_language":"en"}}}',
                )
                manager = make_manager(root)
                path = manager.download_and_convert(str(dataset_root))
                ref = source_resolver.resolve_site_source_entry(str(dataset_root))
                Path(ref.ds_jsonl).write_text(
                    '{"task":"S2TT","audio":{"speech":{"language":"fr"}}}', encoding="utf-8"
                )
                self.assertFalse(manager.is_source_projection_current(path, ref, "S2TT"))
                rebuilt = manager.download_and_convert(str(dataset_root))
                row = json.loads(rebuilt.read_text(encoding="utf-8").splitlines()[0])
                self.assertNotIn("target_language", row)
                self.assertIn("missing explicit target_language", manager.validate_s2tt_projection_row(row))
                with self.assertRaisesRegex(ValueError, "requires an explicit target_language"):
                    gen._build_tool_arguments(
                        repo_root=root, sample=row, task="S2TT", language="fr",
                        argument_name="audio_path", audio_path=Path(row["path"]), output_audio_dir=root / "out",
                    )

    def test_s2tt_rejects_empty_prediction_by_default(self) -> None:
        self.assertFalse(allows_empty_prediction("s2tt"))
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
            result = validate_prediction_file(Manager(), "s2tt", prediction_path)
            self.assertFalse(result["is_valid"])
            self.assertEqual(result["empty_prediction_keys"], ["empty"])
            self.assertEqual(result["contract_violation_keys"], ["empty"])


if __name__ == "__main__":
    unittest.main()
