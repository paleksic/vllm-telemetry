# The part of pyarrow.parquet that bench/run/load.py reads.
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

class Array:
    def to_pylist(self) -> list[Any]: ...

class RecordBatch:
    def column(self, i: str) -> Array: ...

class ParquetFile:
    def __init__(self, source: Path) -> None: ...
    def iter_batches(self, *, columns: Sequence[str]) -> Iterator[RecordBatch]: ...
