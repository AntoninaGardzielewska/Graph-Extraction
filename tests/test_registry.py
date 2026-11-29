import pytest

from graph_extraction import ConfigError, RegistryError, available, build, build_spec


def test_builtins_registered_on_import():
    assert "llm" in available("extractor")
    assert {"networkx", "jsonl"} <= set(available("sink"))
    assert {"none", "paragraphs"} <= set(available("chunker"))
    assert {"anthropic", "ollama"} <= set(available("llm"))


def test_unknown_name_lists_alternatives():
    with pytest.raises(RegistryError, match=r"Unknown sink 'nope'.*networkx"):
        build("sink", "nope")


def test_unknown_stage():
    with pytest.raises(RegistryError, match="Unknown stage"):
        build("transmogrifier", "x")


def test_bad_params_are_config_errors():
    with pytest.raises(ConfigError, match="paragraphs"):
        build("chunker", "paragraphs", max_charz=10)


def test_spec_forms():
    assert type(build_spec("chunker", "none")).__name__ == "NoChunker"
    c = build_spec("chunker", {"name": "paragraphs", "max_chars": 10})
    assert c.max_chars == 10
    assert type(build_spec("chunker", None, default="none")).__name__ == "NoChunker"
    with pytest.raises(ConfigError):
        build_spec("chunker", None)
    with pytest.raises(ConfigError):
        build_spec("chunker", {"max_chars": 10})
