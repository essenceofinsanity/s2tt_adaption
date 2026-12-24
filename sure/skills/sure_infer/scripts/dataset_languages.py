#!/usr/bin/env python3
"""Shared dataset language resolution for SURE inference and evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def normalize_language_code(value: Any) -> str:
    return str(value or "").strip().lower()


def _resolve_alias_pair(
    mapping: Mapping[str, Any] | None,
    primary_key: str,
    secondary_key: str,
    *,
    role: str,
    context: str = "",
) -> str:
    if not isinstance(mapping, Mapping):
        return ""
    primary = normalize_language_code(mapping.get(primary_key))
    secondary = normalize_language_code(mapping.get(secondary_key))
    if primary and secondary and primary != secondary:
        label = f" for {context}" if context else ""
        raise ValueError(
            f"conflicting {role} aliases{label}: "
            f"{primary_key}={primary!r} vs {secondary_key}={secondary!r}"
        )
    return primary or secondary


def resolve_dataset_languages(
    dataset: Mapping[str, Any] | None,
    *,
    fallback: Mapping[str, Any] | None = None,
    fallback_source: str = "",
    fallback_target: str = "",
    context: str = "",
) -> tuple[str, str]:
    """Return ``(source_language, target_language)`` from dataset or sample metadata.

    - Source language reads ``source_language`` and ``language``.
    - Target language reads ``target_language`` and ``translation_language``.
    - Raises ``ValueError`` if two aliases for the same role are present and disagree.
    - Never infers translation direction from dataset names.
    """
    primary_source = _resolve_alias_pair(
        dataset, "source_language", "language", role="source language", context=context
    )
    primary_target = _resolve_alias_pair(
        dataset, "target_language", "translation_language", role="target language", context=context
    )
    fallback_src = _resolve_alias_pair(
        fallback, "source_language", "language", role="source language", context=context
    )
    fallback_tgt = _resolve_alias_pair(
        fallback, "target_language", "translation_language", role="target language", context=context
    )
    source = primary_source or fallback_src or normalize_language_code(fallback_source)
    target = primary_target or fallback_tgt or normalize_language_code(fallback_target)
    return source, target


def resolve_evaluation_language(
    dataset: Mapping[str, Any] | None,
    *,
    task: str = "",
    fallback: Mapping[str, Any] | None = None,
    default: str = "auto",
    context: str = "",
) -> str:
    """Resolve the evaluation routing and scoring language for a dataset or sample.

    S2TT requires an explicit non-``auto`` target language and refuses to fall
    back to the source language.
    """
    effective_task = (
        str(
            task
            or (dataset.get("task") if isinstance(dataset, Mapping) else "")
            or (fallback.get("task") if isinstance(fallback, Mapping) else "")
            or ""
        )
        .strip()
        .upper()
        .replace("-", "_")
    )
    source_lang, target_lang = resolve_dataset_languages(
        dataset,
        fallback=fallback,
        context=context,
    )
    if effective_task == "S2TT":
        if not target_lang or target_lang == "auto":
            label = f" {context!r}" if context else ""
            raise ValueError(
                f"S2TT dataset{label} requires an explicit target_language "
                f"(source_language={source_lang or 'unknown'!r}); "
                "refusing to fall back to source language for evaluation"
            )
        return target_lang
    return source_lang or normalize_language_code(default)
