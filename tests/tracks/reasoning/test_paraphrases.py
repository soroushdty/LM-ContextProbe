"""The file with the items in other words (#2)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest
import yaml

from tracks.reasoning.paraphrases import paraphrases_for, read_paraphrases

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _csv(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.write_bytes(text.encode(encoding))
    return path


def test_csv_and_excel_files_read_the_same(tmp_path):
    table = pd.DataFrame({
        "comment": ["ok", "", "?"],
        "item_text": ["Café au lait  spots", "None", "NA"],
        "paraphrase": [" Light brown\nskin patches ", "No known problems", None],
    })
    table.to_excel(tmp_path / "p.xlsx", index=False)
    table.to_csv(tmp_path / "bom.csv", index=False, encoding="utf-8-sig")
    table.to_csv(tmp_path / "plain.csv", index=False)
    for name in ("p.xlsx", "bom.csv", "plain.csv"):
        assert read_paraphrases(tmp_path / name) == {
            "Café au lait spots": "Light brown skin patches", "None": "No known problems", "NA": "",
        }


@pytest.mark.parametrize("text, message", [
    ("item,paraphrase\na,b\n", "no column 'item_text'"),
    ("item_text,paraphrase\na,b\na,c\n", "more than once: 'a'"),
    ("item_text,paraphrase\na b,A  b\n", "the item itself: 'a b'"),
    ("item_text,paraphrase\n,b\n", "without an item: 'b'"),
])
def test_wrong_files_are_refused(tmp_path, text, message):
    with pytest.raises(ValueError, match=message):
        read_paraphrases(_csv(tmp_path / "p.csv", text))


def test_other_encodings_are_refused_with_advice(tmp_path):
    with pytest.raises(ValueError, match="CSV UTF-8"):
        read_paraphrases(_csv(tmp_path / "p.csv", "item_text,paraphrase\ncafé,b\n", "cp1252"))


def test_items_keep_their_own_spacing_and_shared_paraphrases_are_reported(tmp_path, caplog):
    path = _csv(tmp_path / "p.csv", "item_text,paraphrase\na b,x\nc,x\n")
    assert paraphrases_for(path, ["a  b", "c", "d", "c"]) == {"a  b": "x", "c": "x", "d": ""}
    assert "same paraphrase: 'x'" in caplog.text
    assert "1 of 3 items have no paraphrase" in caplog.text


@pytest.fixture
def script():
    path = _REPO_ROOT / "scripts" / "make_paraphrase_file.py"
    spec = importlib.util.spec_from_file_location("make_paraphrase_file", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["p.csv", "sub/p.xlsx"])
def test_script_writes_the_items_to_fill_in(script, tmp_path, name):
    cfg = yaml.safe_load((_REPO_ROOT / "configs/reasoning_config.yaml").read_text())
    for key in ("dataset_path", "patient_summaries_path"):
        cfg["data"][key] = str(_REPO_ROOT / cfg["data"][key])
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / name
    assert script.main(["--config", str(config), "--out", str(out)]) == 0
    written = read_paraphrases(out)
    assert set(written.values()) == {""}
    # The example file covers every item of the example dataset.
    example = read_paraphrases(_REPO_ROOT / "examples/synthetic/paraphrases.csv")
    assert set(written) == set(example) and all(example.values())
    # A file that may have been filled in is not overwritten.
    before = out.read_bytes()
    with pytest.raises(SystemExit):
        script.main(["--config", str(config), "--out", str(out)])
    assert out.read_bytes() == before
