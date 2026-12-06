"""Splash on a second Mac reached over SSH (Santi's Mac mini), beside the Mac Studio tab.

Catalog: [macmini] plus [macmini.models.<id>], the same card fields as
[macos.models.<id>] (model, format, draft_model, model_dir, draft_dir, port).
[macmini] names the machine, the LAN address cards bind and are probed on
(``host``), and the SSH alias that runs commands there (``ssh``; host-key
checking stays on, BatchMode only, no password).

Start runs the same documented `splash serve` argv as the Mac Studio cards,
on the mini, under nohup. Splash detaches and writes
``~/Library/Application Support/Splash/runtime/serve-<port>.json`` on the
mini. Status reads that record and the pid's argv over one SSH call, and
probes ``/v1/models`` on the LAN address. Stop signals only a pid whose argv
is `splash serve` with this card's ``--port`` and ``--model``. Port 8000 is
reserved here too, so a card never binds it.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import time

import spark_serve_macos as mac

SECTION = "macmini"
DEFAULT_MACHINE = {"name": "Mac mini", "product": "Mac mini", "chip": "Apple silicon", "memory_gb": 64}
SSH_SECONDS = 20
RECORD_DIR = "~/Library/Application Support/Splash/runtime"
LOG_DIR = "~/Library/Logs/spark-serve-macmini"


class MacMiniError(mac.MacOSError):
    pass


def site(cfg: dict) -> dict:
    s = cfg.get(SECTION)
    if not isinstance(s, dict) or not isinstance(s.get("models"), dict) or not s["models"]:
        raise MacMiniError(f"no [{SECTION}] models in the catalog")
    if not isinstance(s.get("ssh"), str) or not s["ssh"]:
        raise MacMiniError(f"[{SECTION}] needs ssh (an alias in ~/.ssh/config)")
    if not isinstance(s.get("host"), str) or not s["host"]:
        raise MacMiniError(f"[{SECTION}] needs host (the mini's LAN address)")
    return s


def _as_macos(cfg: dict) -> dict:
    """The mini section shaped as [macos], so the card helpers and checks are shared."""
    return {"macos": site(cfg), "cluster": cfg.get("cluster") or {}}


def models(cfg: dict) -> dict:
    return site(cfg)["models"]


def resolve(cfg: dict, name: str) -> tuple[str, dict]:
    return mac.resolve(_as_macos(cfg), name)


def _ssh(cfg: dict, script: str, timeout: float = SSH_SECONDS) -> tuple[int, str]:
    argv = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", site(cfg)["ssh"], script]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError) as exc:
        return 255, str(exc)
    return done.returncode, done.stdout


def serve_argv(cfg: dict, mid: str) -> list[str]:
    view = _as_macos(cfg)
    view["macos"] = dict(view["macos"], splash=site(cfg).get("splash") or "/opt/homebrew/bin/splash")
    return mac.serve_argv(view, mid)


def _probe(cfg: dict) -> dict:
    """One SSH call: paths on disk, serve records, and each record pid's argv."""
    lines = ["cd ~ 2>/dev/null"]
    view = _as_macos(cfg)
    for mid, model in models(cfg).items():
        port = mac.card_port(model, mid)
        for key, path in (("model", mac.model_dir(view, model)), ("draft", mac.draft_dir(view, model))):
            if path:  # built-in MTP cards have no draft directory
                lines.append(f"test -e {shlex.quote(path)} && echo 'DISK {mid} {key}'")
        rec = f'"$HOME/Library/Application Support/Splash/runtime/serve-{port}.json"'
        lines.append(f"if [ -f {rec} ]; then printf 'REC {mid} '; tr -d '\\n' < {rec}; echo; fi")
    lines.append("ps -axww -o pid=,command= | awk '/[Ss]plash/ && / --port / && / --model / && !/awk/ {print \"PS \" $0}'")
    code, out = _ssh(cfg, "\n".join(lines))
    facts = {"reachable": code != 255, "disk": set(), "records": {}, "ps": []}
    for line in out.splitlines():
        if line.startswith("DISK "):
            _, mid, key = line.split(" ", 2)
            facts["disk"].add((mid, key))
        elif line.startswith("REC "):
            _, mid, body = line.split(" ", 2)
            try:
                facts["records"][mid] = json.loads(body)
            except ValueError:
                pass
        elif line.startswith("PS "):
            parts = line[3:].strip().split(None, 1)
            if len(parts) == 2 and parts[0].isdigit():
                facts["ps"].append((int(parts[0]), shlex.split(parts[1])))
    return facts


def _card_pid(facts: dict, mid: str, model: dict, port: int) -> int | None:
    """A live Splash pid whose argv has this card's --port and --model.

    Splash detaches: the launcher (`splash serve …`) exits and the server
    (`python -m server.server … --model M --port P`) stays; both match.
    """
    for pid, argv in facts["ps"]:
        if mac._flag(argv, "--port") == str(port) and mac._flag(argv, "--model") == model["model"]:
            return pid
    return None


def server_view(cfg: dict, mid: str, model: dict, facts: dict) -> dict:
    view_cfg = _as_macos(cfg)
    port = mac.card_port(model, mid)
    host = site(cfg)["host"]
    pid = _card_pid(facts, mid, model, port)
    listed = mac._listed_models(host, port, mac.reserved_ports(view_cfg))
    error = None if facts["reachable"] else f"ssh {site(cfg)['ssh']} did not answer"
    if listed and model["model"] in listed:
        phase = "ready"
    elif listed:
        phase, error = "busy", f"Port {port} is busy with another model ({', '.join(listed)}), not {model['model']}."
    elif pid:
        phase = "starting"
    else:
        phase = "stopped"
    if phase == "ready" and not pid:
        error = mac.UNVERIFIED_STOP
    target, draft = mac.model_dir(view_cfg, model), mac.draft_dir(view_cfg, model)
    builtin = mac.has_builtin_mtp(model)
    weights = (mid, "model") in facts["disk"]
    draft_ok = True if builtin else (mid, "draft") in facts["disk"]
    # Same card fields as the Mac Studio view, so card-only (oMLX, built-in MTP) entries read the same.
    return {
        "id": mid, "label": model.get("label") or mid, "phase": phase, "port": port, "host": host,
        "url": f"http://{host}:{port}/v1" if phase in {"ready", "starting"} else None,
        "model": model["model"], "format": model.get("format"),
        "draft_model": model.get("draft_model") if mac.requires_draft(model) else None,
        "model_dir": target, "draft_dir": draft or "", "model_on_disk": weights, "draft_on_disk": draft_ok,
        "on_disk": weights if builtin else weights and draft_ok,
        "mtp_builtin": builtin, "speculative": mac.speculative_mode(model),
        "launch": mac.launchable_splash(model), "launch_note": mac.launch_note(model),
        "backend": mac.card_backend(model), "disk_note": mac.disk_note(model, weights, draft_ok),
        "pid": pid if phase != "busy" else None,
        "port_busy": phase == "busy", "error": error,
    }


def _machine(cfg: dict) -> dict:
    s, out = site(cfg), dict(DEFAULT_MACHINE)
    for key in ("name", "product", "chip"):
        if isinstance(s.get(key), str) and s[key]:
            out[key] = s[key]
    if isinstance(s.get("memory_gb"), int):
        out["memory_gb"] = s["memory_gb"]
    return out


def status(cfg: dict) -> dict:
    view = _as_macos(cfg)
    mac._check_ports(view)
    facts = _probe(cfg)
    return {
        "machine": _machine(cfg), "host": site(cfg)["host"],
        "reserved_ports": sorted(mac.reserved_ports(view)),
        "splash": site(cfg).get("splash") or "/opt/homebrew/bin/splash",
        "models": [server_view(cfg, mid, model, facts) for mid, model in models(cfg).items()],
    }


def up(cfg: dict, name: str, emit=None, *, ready_timeout: float = mac.READY_SECONDS) -> dict:
    emit = emit or (lambda event: None)
    mid, model = resolve(cfg, name)
    if not mac.launchable_splash(model):
        raise MacMiniError(mac.launch_note(model) or f"{mid} is a catalog card only; spark-serve does not start it")
    port, host = mac.card_port(model, mid), site(cfg)["host"]
    facts = _probe(cfg)
    if not facts["reachable"]:
        raise MacMiniError(f"ssh {site(cfg)['ssh']} did not answer")
    current = server_view(cfg, mid, model, facts)
    if current["phase"] == "busy":
        raise MacMiniError(current["error"])
    if not current["on_disk"]:
        raise MacMiniError(f"{current['label']} is not on disk on the mini yet")
    if current["phase"] in {"ready", "starting"}:
        emit({"event": "ready" if current["phase"] == "ready" else "progress", "model": mid,
              "url": current["url"], "detail": "already serving on this port"})
        if current["phase"] == "ready":
            return current
    else:
        argv = serve_argv(cfg, mid)
        log = f"{LOG_DIR}/{mid}.log"
        script = (f"mkdir -p {LOG_DIR} && nohup {shlex.join(argv)} > {log} 2>&1 < /dev/null & echo $!")
        code, out = _ssh(cfg, script)
        if code != 0:
            raise MacMiniError(f"could not start splash on the mini (ssh exit {code})")
        emit({"event": "started", "model": mid, "pid": int(out.strip() or 0), "port": port, "host": host})
    if not mac._wait_ready(host, port, model["model"], ready_timeout, emit):
        raise MacMiniError(f"{model.get('label') or mid} did not become ready on {host}:{port}")
    result = server_view(cfg, mid, model, _probe(cfg))
    emit({"event": "ready", "model": mid, "url": result["url"], "pid": result["pid"]})
    return result


def stop(cfg: dict, name: str, emit=None) -> dict:
    emit = emit or (lambda event: None)
    mid, model = resolve(cfg, name)
    port = mac.card_port(model, mid)
    if port in mac.reserved_ports(_as_macos(cfg)):
        raise MacMiniError(f"refusing to touch reserved port {port}")
    pid = _card_pid(_probe(cfg), mid, model, port)
    if not pid:
        raise MacMiniError(f"no splash serve for {mid} on port {port} on the mini; nothing was signalled")
    _ssh(cfg, f"kill -TERM {pid}; for i in 1 2 3 4 5; do kill -0 {pid} 2>/dev/null || exit 0; sleep 1; done; kill -KILL {pid}")
    emit({"event": "stopped", "model": mid, "pid": pid, "port": port})
    return {"id": mid, "stopped": True, "pid": pid, "port": port}


def logs(cfg: dict, name: str, lines: int = 80) -> dict:
    mid, _model = resolve(cfg, name)
    count = max(1, min(int(lines), 500))
    path = f"{LOG_DIR}/{mid}.log"
    _code, out = _ssh(cfg, f"tail -n {count} {path} 2>/dev/null")
    return {"id": mid, "path": f"{site(cfg)['ssh']}:{path}", "lines": out.splitlines()}


def use(cfg: dict, name: str, hermes_target: str, patch) -> dict:
    if hermes_target not in ("local", "spark") or patch is None:
        raise MacMiniError("Hermes target must be local or spark")
    mid, model = resolve(cfg, name)
    view = server_view(cfg, mid, model, _probe(cfg))
    if view["phase"] != "ready" or not view.get("url"):
        raise MacMiniError(f"{model.get('label') or mid} is not ready")
    hermes_host = None
    if hermes_target == "spark":
        hermes_host = (cfg.get("cluster") or {}).get("head")
        if not hermes_host:
            raise MacMiniError("Hermes (Spark) needs cluster.head")
    chosen = dict(model, served_name=model["model"])
    chosen.setdefault("hermes_provider", "splash")
    message, ok = patch(cfg, mid, chosen, False, remote_host=hermes_host, base_url=view["url"],
                        api_key=None, provider_label="Splash on the Mac mini", move_ds4=False)
    if not ok:
        raise MacMiniError(message)
    return {"message": message, "host": view["host"], "served": model["model"], "base_url": view["url"],
            "provider": chosen["hermes_provider"], "hermes_target": hermes_target,
            "hermes_host": hermes_host, "label": model.get("label") or mid, "port": view["port"]}


def catalog(cfg: dict, performance: dict, dates: dict | None = None) -> list[dict]:
    items = mac.catalog(_as_macos(cfg), performance, dates)
    for item in items:
        item["topology"] = SECTION
    return items


def main(cfg: dict, args, performance: dict, dates: dict | None = None, hermes_patch=None) -> int:
    """`spark-serve macmini …`; same JSON shapes as `spark-serve macos …`."""
    try:
        cmd = args.macmini_cmd
        if cmd == "list":
            items = catalog(cfg, performance, dates)
            if args.json:
                print(json.dumps(items, indent=2))
            else:
                for item in items:
                    print(f"{item['id']:<28} {item['served_name']}")
        elif cmd == "status":
            current = status(cfg)
            if args.json:
                mac._emit_json(current)
            else:
                m = current["machine"]
                print(f"{m['name']} {m['chip']} {m['memory_gb']} GB at {current['host']}")
                for row in current["models"]:
                    disk = "on disk" if row["on_disk"] else "not on disk yet"
                    print(f"{row['id']:<28} :{row['port']:<5} {row['phase']:<9} {disk}  {row['model_dir']}")
        elif cmd == "up":
            up(cfg, args.model, emit=mac._emit_json)
        elif cmd == "stop":
            stop(cfg, args.model, emit=mac._emit_json)
        elif cmd == "logs":
            out = logs(cfg, args.model, args.lines)
            mac._emit_json(out) if args.json else print("\n".join(out["lines"]))
        elif cmd == "use":
            r = use(cfg, args.model, args.hermes_target, hermes_patch)
            if args.json:
                mac._emit_json({"event": "hermes", "detail": r["message"]})
                mac._emit_json({"event": "selected", "host": r["host"], "served": r["served"], "url": r["base_url"],
                                "label": r["label"], "port": r["port"], "hermes_target": r["hermes_target"],
                                "hermes_host": r["hermes_host"]})
            else:
                print(f"hermes: {r['message']}")
        return 0
    except (mac.MacOSError, ValueError, KeyError) as exc:
        mac._emit_json({"event": "error", "detail": str(exc)})
        return 1


def add_parser(sub) -> None:
    p = sub.add_parser(SECTION, help="Splash on the Mac mini over SSH (same cards and JSON as macos)")
    c = p.add_subparsers(dest="macmini_cmd", required=True)
    for name in ("list", "status"):
        c.add_parser(name).add_argument("--json", action="store_true")
    for name in ("up", "stop"):
        x = c.add_parser(name)
        x.add_argument("model")
        x.add_argument("--json", action="store_true")
    lg = c.add_parser("logs")
    lg.add_argument("model")
    lg.add_argument("-n", "--lines", type=int, default=80)
    lg.add_argument("--json", action="store_true")
    u = c.add_parser("use")
    u.add_argument("model")
    u.add_argument("--hermes-target", choices=["local", "spark"], default="local")
    u.add_argument("--json", action="store_true")
