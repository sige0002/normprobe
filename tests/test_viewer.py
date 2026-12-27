import json

import pytest

from normprobe.viewer import main, render


def test_render_json(tmp_path):
    record = {
        "schema": "normprobe.inspect.v1",
        "assets": {"</script><script>test</script>": {"name": "左手\r\n< & > \u2028"}},
    }
    inp = tmp_path / "test.json"
    out = tmp_path / "report.html"
    inp.write_text(json.dumps(record))
    main([str(inp), "--out", str(out)])
    text = out.read_text(encoding="utf-8")
    assert text == render(record)
    assert "<script>test" not in text
    data = text.split('<script id="data" type="application/json">')[1].split("</script>")[0]
    assert json.loads(data) == record
    with pytest.raises(SystemExit):
        main([str(inp), "--out", str(out)])
    assert out.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    "invalid", [None, {}, {"schema": "normprobe.inspect.v1", "assets": {}}]
)
def test_ignore_non_inspection(invalid):
    with pytest.raises(ValueError, match="--inspect"):
        render(invalid)


def test_wrong_input(tmp_path):
    inp = tmp_path / "bad.json"
    inp.write_text("garbage")
    out = tmp_path / "report.html"
    with pytest.raises(SystemExit):
        main([str(inp), "--out", str(out)])
    assert not out.exists()
    with pytest.raises(SystemExit):
        main([str(inp), "--out", str(inp)])
    assert inp.read_text() == "garbage"
