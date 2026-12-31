from graph_extraction.core.catalog import _args_section, catalog, check, describe


def params(stage, name):
    return {p.name: p for p in describe(stage, name).params}


def test_catalog_lists_every_stage_in_order():
    stages = [b.stage for b in catalog()]
    assert stages.index("chunker") < stages.index("extractor") < stages.index("linker") < stages.index("llm")
    names = {(b.stage, b.name) for b in catalog(["chunker"])}
    assert {("chunker", "none"), ("chunker", "paragraphs"), ("chunker", "semantic")} <= names


def test_option_kinds_defaults_and_descriptions():
    p = params("extractor", "llm")
    assert (p["max_tokens"].kind, p["max_tokens"].default) == ("int", 16000)
    assert p["entity_types"].kind == "list" and p["entity_types"].nullable
    assert p["split_qualifiers"].kind == "bool"
    assert (p["llm"].kind, p["llm"].stage) == ("block", "llm")
    assert "longest reply" in p["max_tokens"].description  # from the Args: section

    linker = params("linker", "embedding")
    assert (linker["unmatched"].kind, linker["unmatched"].choices) == ("choice", ["merge", "drop"])
    assert (linker["ontologies"].kind, linker["ontologies"].stage) == ("blocks", "ontology")
    assert linker["index"].kind == "other"  # an object: not settable from a config

    obo = params("ontology", "obo")
    assert obo["path"].required and obo["type"].required
    assert obo["synonym_scopes"].default == ["EXACT"]


def test_requirements_and_availability():
    block = describe("ontology", "obo")
    assert (block.requires, block.extra) == (["pronto"], "ontologies")
    assert block.available  # the test environment has every extra
    assert describe("chunker", "none").requires == []


def test_summary_strips_rst_markup():
    assert describe("chunker", "paragraphs").summary == "Pack whole paragraphs into chunks of at most max_chars."


def test_args_section_parsing():
    doc = """Thing.

    Args:
        a: first line
            continued.
        b (int): second.

    Returns:
        nothing
    """
    assert _args_section(doc) == {"a": "first line continued.", "b": "second."}


def test_check_reports_problems_without_building():
    errors = check({
        "chunker": {"name": "paragraphs", "max_char": 10},
        "extractor": {"name": "llm", "llm": {"name": "anthropic", "modle": "x"}},
        "linker": "none",
        "ontologies": [{"name": "obo"}],
    })
    paths = [p for p, _ in errors]
    assert paths == ["chunker.max_char", "extractor.llm.modle", "ontologies[0].path", "ontologies[0].type", "linker"]
    assert check({"chunker": "nope", "extractor": "llm"}) == [("chunker", "Unknown chunker 'nope'")]
    assert check({"chunker": "paragraphs"}) == [("extractor", "A pipeline needs an extractor")]


def test_check_accepts_a_good_config():
    assert check({
        "chunker": {"name": "semantic", "embedder": {"name": "sentence_transformers", "model": "x"}},
        "extractor": {"name": "llm", "llm": "ollama", "entity_types": ["GENE"]},
        "linker": {"name": "embedding", "threshold": 0.9},
        "ontologies": [{"name": "obo", "path": "m.obo", "type": "DISEASE"}],
    }) == []
