"""Lightweight JSONL IO and loaders that avoid heavy dependencies.

These utilities let us run smoke tests without importing datasets/torch.
"""

import json
from typing import Iterator, Optional, Tuple

import pandas as pd


class JsonLinesWriter:
    """Simple JSONL appender used by inference to write results incrementally."""

    def __init__(self, path: str, mode: str = "a"):
        self.path = path
        self.mode = mode
        self._fh: Optional[object] = None

    def __enter__(self):
        self._fh = open(self.path, self.mode, encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, exc_tb):
        if self._fh:
            self._fh.close()
            self._fh = None

    def write(self, obj: dict) -> None:
        if not self._fh:
            raise RuntimeError("JsonLinesWriter must be used as a context manager.")
        self._fh.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")


class SimpleJsonReader:
    """Minimal file-based reader returning a DataFrame, with optional DFTransformBase."""

    def __init__(self, path: str, transform=None, format: str = ".jsonl"):
        self.path = path
        self.transform = transform
        self.format = format

    def load_dataset(self) -> pd.DataFrame:
        if self.format != ".jsonl":
            raise ValueError("SimpleJsonReader supports only .jsonl format")
        df = pd.read_json(self.path, lines=True)
        if self.transform is not None:
            df = self.transform.transform(df)
        return df


class SimpleDataLoader:
    """Minimal iterator over a jsonl file yielding tuples expected by Inference._run_single."""

    def __init__(self, path: str):
        self.path = path
        self._fh: Optional[object] = None
        self.total_lines: Optional[int] = None

    def __enter__(self):
        self._fh = open(self.path, "r", encoding="utf-8")
        return self

    def __exit__(self, exc_type, exc, exc_tb):
        if self._fh:
            self._fh.close()
            self._fh = None

    def __len__(self) -> int:
        if self.total_lines is None:
            with open(self.path, "r", encoding="utf-8") as fh:
                self.total_lines = sum(1 for _ in fh)
        return self.total_lines

    def __iter__(self) -> Iterator[Tuple[dict, dict, tuple, dict]]:
        assert self._fh is not None
        for line in self._fh:
            if not line.strip():
                continue
            row = json.loads(line)
            # Basic identity mapping for model inputs
            model_inputs = row.copy()
            yield row, model_inputs, (), {}

    def get_sample_model_input(self) -> Tuple[dict, dict, tuple, dict]:
        with open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                model_inputs = row.copy()
                return row, model_inputs, (), {}
        raise RuntimeError("Empty dataset")
