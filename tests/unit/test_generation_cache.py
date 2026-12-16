import pytest
from langchain.schema import (
    AIMessage,
    BaseMessage,
    ChatGeneration,
    Generation,
    get_buffer_string,
)
from sqlalchemy import create_engine

from autolabel.cache import sqlalchemy_generation_cache
from autolabel.cache.sqlalchemy_generation_cache import SQLAlchemyGenerationCache
from autolabel.schema import GenerationCacheEntry


@pytest.fixture(params=["sqlite", "serialized_output"])
def round_trip(request, tmp_path, monkeypatch):
    if request.param == "serialized_output":
        yield lambda entry: entry.deserialize_output(entry.get_serialized_output())
        return

    engine = create_engine(f"sqlite:///{tmp_path / 'cache.db'}")
    monkeypatch.setattr(sqlalchemy_generation_cache, "create_db_engine", lambda: engine)
    cache = SQLAlchemyGenerationCache()
    cache.initialize()

    def save_and_lookup(entry):
        cache.update(entry)
        return cache.lookup(entry)

    try:
        yield save_and_lookup
    finally:
        cache.session.close()
        engine.dispose()


def test_round_trip_preserves_message_subclass(round_trip):
    message = AIMessage(
        content="chat",
        tool_calls=[{"name": "choose", "args": {"value": "ok"}, "id": "call1"}],
    )
    entry = GenerationCacheEntry(
        model_name="test-model",
        prompt="prompt",
        model_params="{}",
        generations=[Generation(text="plain"), ChatGeneration(message=message)],
    )

    text, chat = round_trip(entry)

    assert type(text) is Generation
    assert text.text == "plain"
    assert isinstance(chat, ChatGeneration)
    assert get_buffer_string([chat.message]) == get_buffer_string([message])
    assert isinstance(chat.message, AIMessage)
    assert chat.message.tool_calls == message.tool_calls


def test_round_trip_preserves_custom_message_data(round_trip):
    message = BaseMessage(type="custom", content="chat", extra_field="data")
    entry = GenerationCacheEntry(
        model_name="test-model",
        prompt="prompt",
        model_params="{}",
        generations=[ChatGeneration(message=message)],
    )

    (chat,) = round_trip(entry)

    assert isinstance(chat, ChatGeneration)
    assert chat.message == message
