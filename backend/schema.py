"""The data objects shared by every part of the tool. Each one fits on one line of JSON."""

from dataclasses import asdict, dataclass, fields
from typing import Any, Self

RULE_STATUSES = ("candidate", "active", "rejected")


class SchemaError(ValueError):
    """Saved data does not match the object it should become."""


@dataclass
class Record:
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        expected = {item.name for item in fields(cls)}
        missing = sorted(expected - data.keys())
        if missing:
            raise SchemaError(f"{cls.__name__} is missing: {', '.join(missing)}")
        unknown = sorted(data.keys() - expected)
        if unknown:
            raise SchemaError(f"{cls.__name__} has unknown fields: {', '.join(unknown)}")
        return cls(**data)


@dataclass
class Case(Record):
    repo: str
    issue_no: int
    pr_no: int
    title: str
    body: str
    base_sha: str
    answer_files: list[str]
    merged_at: str
    split: str = ""  # empty until the case is given one


@dataclass
class Rule(Record):
    id: str
    repo: str
    trigger: list[str]
    advice: str
    from_case: str
    status: str = "candidate"

    def __post_init__(self) -> None:
        if self.status not in RULE_STATUSES:
            raise SchemaError(f"Rule status must be one of: {', '.join(RULE_STATUSES)}")


@dataclass
class FileChoice(Record):
    path: str
    reason: str


@dataclass
class Prediction(Record):
    files: list[FileChoice]
    status: str
    steps: list[dict[str, Any]]
    usage: dict[str, int]
    seconds: float

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Self:
        prediction = super().from_dict(data)
        prediction.files = [FileChoice.from_dict(item) for item in data["files"]]
        return prediction
