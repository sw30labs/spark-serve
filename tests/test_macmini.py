import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import spark_serve_macmini as mini  # noqa: E402

CFG = {"macmini": {"name": "Mac mini", "memory_gb": 64, "host": "192.0.2.40", "ssh": "mini",
                   "models": {"m1": {"model": "o/r-GGUF:Q8", "format": "gguf", "draft_model": "o/d",
                                     "model_dir": "/w/m.gguf", "draft_dir": "/w/d", "port": 8106}}}}
SERVER = ("PS 5684 /opt/homebrew/Cellar/splash/1.7.4/libexec/python/bin/python3 -u -P -m server.server "
          "/Users/x/Library/Application Support/Splash/models/.resolved/ab --model o/r-GGUF:Q8 "
          "--port 8106 --host=192.0.2.40")


def fake(out, code=0):
    return lambda cfg, script, timeout=0: (code, out)


def test_ready_card_finds_the_detached_server(monkeypatch):
    monkeypatch.setattr(mini, "_ssh", fake("DISK m1 model\nDISK m1 draft\n" + SERVER + "\n"))
    monkeypatch.setattr(mini.mac, "_listed_models", lambda h, p, r=None: ["o/r-GGUF:Q8"])
    row = mini.status(CFG)["models"][0]
    assert (row["phase"], row["pid"], row["on_disk"], row["url"]) == ("ready", 5684, True, "http://192.0.2.40:8106/v1")


def test_other_model_on_port_is_busy_and_unowned(monkeypatch):
    monkeypatch.setattr(mini, "_ssh", fake(""))
    monkeypatch.setattr(mini.mac, "_listed_models", lambda h, p, r=None: ["other"])
    row = mini.status(CFG)["models"][0]
    assert row["phase"] == "busy" and row["pid"] is None


def test_port_8000_is_refused():
    bad = json.loads(json.dumps(CFG))
    bad["macmini"]["models"]["m1"]["port"] = 8000
    try:
        mini.status(bad)
    except mini.mac.MacOSError:
        return
    raise AssertionError("port 8000 was accepted")


def test_stop_signals_nothing_without_a_matching_pid(monkeypatch):
    calls = []
    monkeypatch.setattr(mini, "_ssh", lambda cfg, script, timeout=0: (calls.append(script), (0, ""))[1])
    try:
        mini.stop(CFG, "m1")
    except mini.MacMiniError:
        pass
    assert not any("kill" in c for c in calls)
