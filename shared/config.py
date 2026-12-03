import json
from pathlib import Path

BOUNDS = json.loads(Path(__file__).with_name("config.json").read_text(encoding="utf-8"))
