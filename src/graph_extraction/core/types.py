from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

# Field descriptions are part of the JSON schema the LLM sees, so they double
# as instructions.


class Entity(BaseModel):
    name: str = Field(
        description=(
            "Full canonical name of the entity, as written in the text, without states or "
            'amounts ("blood viscosity", not "high blood viscosity").'
        )
    )
    type: str = Field(
        description="Entity type in UPPER_SNAKE_CASE, e.g. PERSON, ORGANIZATION, GENE."
    )
    # Filled in by the linker stage: other surface forms merged into this
    # entity. Hidden from the JSON schema so the LLM never sees it.
    aliases: SkipJsonSchema[list[str]] = Field(default_factory=list)
    # Ontology concept ID (e.g. MONDO:0007254), set by the linker.
    id: SkipJsonSchema[str | None] = None


class Relation(BaseModel):
    subject: str = Field(
        description="Name of the source entity; must match an entity name exactly."
    )
    predicate: str = Field(
        description="Relation type in UPPER_SNAKE_CASE, e.g. WORKS_FOR, ENCODES."
    )
    object: str = Field(
        description="Name of the target entity; must match an entity name exactly."
    )
    subject_qualifier: str | None = Field(
        default=None,
        description=(
            "State of the subject this statement is about: INCREASED (high, elevated), "
            "DECREASED (low, reduced) or ABNORMAL; null if none. "
            'E.g. "high blood viscosity worsens X": subject "blood viscosity", INCREASED.'
        ),
    )
    object_qualifier: str | None = Field(
        default=None,
        description=(
            "State of the object this statement is about: INCREASED, DECREASED or ABNORMAL; "
            'null if none. E.g. "X causes low platelet counts": object "platelet count", DECREASED. '
            'Not the result a verb already states: "X reduces Y" has none.'
        ),
    )

    def key(self) -> tuple[str, str, str, str | None, str | None]:
        """Identity of the statement, qualifiers included."""
        return (self.subject, self.predicate, self.object, self.subject_qualifier, self.object_qualifier)


class Extraction(BaseModel):
    entities: list[Entity]
    relations: list[Relation]
