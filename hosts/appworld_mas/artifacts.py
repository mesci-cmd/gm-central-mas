import hashlib
import json
import time
from pathlib import Path


def json_text(value):
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(value, ensure_ascii=True, indent=2, default=str)
    return text


def event_json_text(value):
    text = json.dumps(value, ensure_ascii=False, default=str)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(value, ensure_ascii=True, default=str)
    return text


class Recorder:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, name, value):
        target = self.directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(json_text(value), encoding="utf-8")
        temporary.replace(target)

    def event(self, event, **fields):
        with (self.directory / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(
                event_json_text(
                    {"time": time.time(), "event": event, **fields}
                )
                + "\n"
            )


class PublicResults:
    def __init__(self, recorder, preview_chars=8000):
        self.recorder, self.preview_chars = recorder, preview_chars
        self.values = {}

    def add(self, text):
        identifier = f"result_{len(self.values) + 1:04d}"
        self.values[identifier] = text
        self.recorder.save(f"public_results/{identifier}.json", {"text": text})
        visible = self.read(identifier, 0, self.preview_chars)
        visible["sha256"] = hashlib.sha256(text.encode()).hexdigest()
        return visible

    def read(self, identifier, offset, length):
        if identifier not in self.values:
            raise ValueError("Unknown public result_id for this task")
        if type(offset) is not int or offset < 0 or type(length) is not int or not 1 <= length <= 8000:
            raise ValueError("Invalid public result slice")
        text = self.values[identifier]
        end = min(offset + length, len(text))
        return {"result_id": identifier, "offset": offset, "text": text[offset:end],
                "total_chars": len(text), "next_offset": end if end < len(text) else None,
                "truncated": end < len(text)}
