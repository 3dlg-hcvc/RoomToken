"""Room type IDs used for conditioning."""

import json
from pathlib import Path

_ROOM_TYPES_PATH = Path(__file__).resolve().parents[2] / "metadata" / "room_types.json"
ROOM_TYPE_TO_ID = json.loads(_ROOM_TYPES_PATH.read_text(encoding="utf-8"))
ID_TO_ROOM_TYPE = {index: name for name, index in ROOM_TYPE_TO_ID.items()}
