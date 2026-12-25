"""Load private benchmark inputs only when explicitly requested."""
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, PositiveInt, model_validator

LOCAL = Path(__file__).resolve().parent / "local"
DATASET = LOCAL / "dataset.json"
Category = Literal["exact", "semantic", "multi", "unsupported"]


class Case(BaseModel):
    category: Category
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    pages: list[tuple[str, PositiveInt]]


class Dataset(BaseModel):
    documents: dict[str, list[str]] = Field(min_length=1)
    cases: list[Case] = Field(min_length=1)
    warmup: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_evidence(self) -> "Dataset":
        for name, pages in self.documents.items():
            if not name.lower().endswith(".pdf") or not pages or not all(p.strip() for p in pages):
                raise ValueError("Invalid PDF or empty page")
        for case in self.cases:
            if (case.category == "unsupported") != (not case.pages):
                raise ValueError("Only unsupported cases have no evidence")
            if case.category == "multi" and len({f for f, _ in case.pages}) < 2:
                raise ValueError("Multi-document evidence must span documents")
            if any(p > len(self.documents.get(f, [])) for f, p in case.pages):
                raise ValueError("Unknown evidence page")
        return self


def load_dataset(path: Path = DATASET) -> Dataset:
    if not path.is_file():
        raise FileNotFoundError("Provide evaluation/local/dataset.json to run the benchmark.")
    try:
        return Dataset.model_validate_json(path.read_bytes())
    except ValueError:
        raise ValueError("Invalid evaluation dataset. Check the schema in dataset.py.") from None
