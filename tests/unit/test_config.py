"""Test Configuration"""

import json
from pathlib import Path
from typing import TextIO

import pytest
from jsonschema import exceptions, validate

from autolabel.configs import AutolabelConfig, base
from autolabel.configs.schema import schema

CONFIG_SAMPLE_DICT = {
    "task_name": "ToxicCommentClassification",
    "task_type": "classification",
    "dataset": {"label_column": "label", "delimiter": ","},
    "model": {
        "provider": "openai",
        "name": "gpt-3.5-turbo",
        "compute_confidence": True,
    },
    "prompt": {
        "task_guidelines": "You are an expert at identifying toxic comments",
        "labels": ["toxic", "not toxic"],
        "example_template": "Input: {example}\nOutput: {label}",
    },
}


def test_reads_utf8_config_independently_of_locale(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    labels = ["大山", "森林", "海洋", "丁"]
    config = {
        **CONFIG_SAMPLE_DICT,
        "prompt": {**CONFIG_SAMPLE_DICT["prompt"], "labels": labels},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

    def open_with_legacy_default(filename: str, *, encoding: str = "cp1252") -> TextIO:
        return Path(filename).open(encoding=encoding)

    monkeypatch.setattr(base, "open", open_with_legacy_default, raising=False)

    assert AutolabelConfig(str(path)).labels_list() == labels  # noqa: S101


def test_schema_validation():
    """
    Validate config

    This test case tests several validation scenarios.
    """
    # Case 1:
    # ----------
    # Here we do not probide the task_guideline field which is required.1
    config_dict_copy = CONFIG_SAMPLE_DICT.copy()
    config_dict_copy["prompt"] = {
        "labels": ["toxic", "not toxic"],
        "example_template": "Input: {example}\nOutput: {label}",
    }
    with pytest.raises(
        exceptions.ValidationError, match=r"'task_guidelines' is a required property",
    ):
        validate(
            instance=config_dict_copy,
            schema=schema,
        )

    # Case 2:
    # ----------
    # Here `not_supported_task_type` is not a supported task type
    # classification, "entity_matching", "named_entity_recognition", "question_answering",
    config_dict_copy = CONFIG_SAMPLE_DICT.copy()
    config_dict_copy["task_type"] = "not_supported_task_type"
    with pytest.raises(
        exceptions.ValidationError,
        match=r"not_supported_task_type",
    ):
        validate(
            instance=config_dict_copy,
            schema=schema,
        )

    # Case 3:
    # ----------
    # Test when one of the required field is not provided
    config_dict_copy = CONFIG_SAMPLE_DICT.copy()
    del config_dict_copy["model"]
    with pytest.raises(
        exceptions.ValidationError,
        match=r"'model' is a required property",
    ):
        validate(
            instance=config_dict_copy,
            schema=schema,
        )

    # Case 4:
    # ----------
    # Test when schema validation passes
    validate(
        instance=CONFIG_SAMPLE_DICT,
        schema=schema,
    )
