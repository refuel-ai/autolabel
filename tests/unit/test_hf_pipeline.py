from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration
from transformers.pipelines import get_supported_tasks

from autolabel.configs import AutolabelConfig
from autolabel.models.hf_pipeline import HFPipelineLLM

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(scope="module")
def sampling_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("torch")
    if "text2text-generation" not in get_supported_tasks():
        pytest.skip("Transformers does not provide the text2text-generation task")

    model_path = tmp_path_factory.mktemp("sampling_model")
    pad_token, eos_token, unk_token = "[PAD]", "[EOS]", "[UNK]"
    tokens = {pad_token: 0, eos_token: 1, unk_token: 2, "label": 3, "example": 4}
    tokenizer = Tokenizer(models.WordLevel(tokens, unk_token=unk_token))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token=pad_token,
        eos_token=eos_token,
        unk_token=unk_token,
    ).save_pretrained(model_path)
    model = T5ForConditionalGeneration(
        T5Config(
            vocab_size=len(tokens),
            d_model=8,
            d_ff=16,
            d_kv=8,
            num_heads=1,
            num_layers=1,
            decoder_start_token_id=0,
            pad_token_id=0,
            eos_token_id=1,
        ),
    )
    model.generation_config.do_sample = True
    model.save_pretrained(model_path)
    return model_path


@pytest.mark.parametrize(
    ("model_params", "expected_options"),
    [
        ({}, {"do_sample": False}),
        ({"temperature": 0.0}, {"do_sample": False}),
        ({"do_sample": True}, {"do_sample": True}),
        ({"temperature": 0.7}, {"temperature": 0.7}),
    ],
    ids=["default", "zero-temperature", "explicit-sampling", "positive-temperature"],
)
def test_local_generation(
    sampling_model: Path,
    monkeypatch: pytest.MonkeyPatch,
    model_params: dict[str, bool | float],
    expected_options: dict[str, bool | float],
) -> None:
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    config = AutolabelConfig(
        {
            "model": {
                "provider": "huggingface_pipeline",
                "name": str(sampling_model),
                "params": {"max_new_tokens": 2, **model_params},
            },
        },
        validate=False,
    )
    provider = HFPipelineLLM(config)

    result = asyncio.run(provider.label(["label example"], {}))

    assert result.errors == [None]
    assert provider.llm.model_kwargs == {"max_new_tokens": 2, **expected_options}
