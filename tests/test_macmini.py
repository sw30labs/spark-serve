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


def test_catalog_passes_power_fields_through_for_the_per_joule_badge():
    perf = {"m1": {"measured_at": "2026-11-29", "single_stream_tokens_per_second": 81.7,
                   "watts": 20.0, "tokens_per_joule": 4.085, "power_source": "macmon all_power (CPU+GPU+ANE)"}}
    item = mini.catalog(CFG, perf)[0]
    assert item["performance"]["watts"] == 20.0 and item["performance"]["tokens_per_joule"] == 4.085
    assert mini.catalog(CFG, {})[0]["performance"] is None


CARD_ONLY = json.loads(json.dumps(CFG))
CARD_ONLY["macmini"]["models"]["q4"] = {"model": "o/q4-oQ4e-mtp", "format": "mlx", "speculative": "mtp-builtin",
                                        "backend": "omlx", "launch": False, "model_dir": "/w/q4", "port": 8107}


def test_card_only_mtp_card_needs_no_draft_and_reads_on_disk(monkeypatch):
    scripts = []
    monkeypatch.setattr(mini, "_ssh", lambda cfg, script, timeout=0: (scripts.append(script), (0, "DISK q4 model\n"))[1])
    monkeypatch.setattr(mini.mac, "_listed_models", lambda h, p, r=None: [])
    row = next(r for r in mini.status(CARD_ONLY)["models"] if r["id"] == "q4")
    assert row["on_disk"] and row["draft_dir"] == "" and row["draft_model"] is None
    assert (row["launch"], row["speculative"], row["backend"]) == (False, "mtp-builtin", "omlx")
    assert "card only" in row["disk_note"] and row["phase"] == "stopped"
    assert "None" not in scripts[0]


def test_card_only_card_is_never_started(monkeypatch):
    calls = []
    monkeypatch.setattr(mini, "_ssh", lambda cfg, script, timeout=0: (calls.append(script), (0, ""))[1])
    try:
        mini.up(CARD_ONLY, "q4")
    except mini.MacMiniError:
        assert calls == []
        return
    raise AssertionError("a launch = false card was started")
