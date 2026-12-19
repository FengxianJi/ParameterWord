"""Load local evaluation probes only when the routing diagnostic needs them."""
import json
from pathlib import Path
from functools import lru_cache

@lru_cache
def _read():
    return json.loads(Path("data/studio/questions.json").read_text())

class Questions:
    def __getitem__(self, index):
        return _read()["pairs"][index]

pairs = Questions()
