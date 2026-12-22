"""Start/stop a self-hosted 2-service Onion Lab serving synthetic images only.

Safety & isolation rules:
- Local Python HTTP servers bind STRICTLY to ``127.0.0.1`` on two ephemeral ports,
  serving ``data/dark_web_lab/service_1`` and ``data/dark_web_lab/service_2`` containing
  only synthetic images from ``data/corpora/dark_web/`` plus one copy of the synthetic
  manipulated query image (``case5_manipulated.jpg``).
- Writes a ``torrc`` with ``HiddenServiceDir`` and ``HiddenServicePort`` for both
  services under ``onion_lab/runtime/`` (git-ignored) and waits up to 3 minutes (180 s)
  for Tor to publish reachable ``.onion`` descriptors.
- If Tor cannot start, is intentionally disabled (e.g., Windows laptop where Tor is
  never used), or does not publish within 3 minutes, falls back automatically to the
  same ``127.0.0.1`` servers and sets banner ``"Tor unavailable, using local simulation"``.
- Supports stopping service 2 independently (``--stop-service 2``) to demonstrate
  separate ``inaccessible`` reporting in scans.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAB_DATA_DIR = ROOT / "data" / "dark_web_lab"
RUNTIME_DIR = Path(__file__).resolve().parent / "runtime"
RUNTIME_STATE_FILE = RUNTIME_DIR / "runtime_services.json"
ALLOWLIST_FILE = RUNTIME_DIR / "allowlist.txt"
TORRC_FILE = RUNTIME_DIR / "torrc"
TOR_SOCKS_HOST = "127.0.0.1"
TOR_SOCKS_PORT = 9050

TOR_SOURCE_LABEL = "SIMULATED Tor resource (self-hosted)"
TOR_FALLBACK_BANNER = "Tor unavailable, using local simulation"


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def prepare_lab_directories(lab_dir: Path = LAB_DATA_DIR) -> dict[str, list[str]]:
    """Populate service_1 and service_2 folders with synthetic dark_web corpus + manipulated copy."""
    from deepguard.corpora import CORPORA_DIR
    from deepguard.seeder import seed_demo

    if not (CORPORA_DIR / "dark_web" / "case5_manipulated.jpg").exists():
        seed_demo(CORPORA_DIR)

    src_dark = CORPORA_DIR / "dark_web"
    s1_dir = lab_dir / "service_1"
    s2_dir = lab_dir / "service_2"
    for d in (s1_dir, s2_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    s1_files: list[str] = []
    s2_files: list[str] = []
    for idx in range(10):
        fname = f"img_{idx:02d}.png"
        src = src_dark / fname
        if not src.exists():
            continue
        if idx < 5:
            shutil.copy2(src, s1_dir / fname)
            s1_files.append(fname)
        else:
            shutil.copy2(src, s2_dir / fname)
            s2_files.append(fname)

    manip_src = src_dark / "case5_manipulated.jpg"
    if manip_src.exists():
        shutil.copy2(manip_src, s1_dir / "case5_manipulated.jpg")
        s1_files.append("case5_manipulated.jpg")

    for svc_name, svc_dir, files in (("service_1", s1_dir, s1_files), ("service_2", s2_dir, s2_files)):
        index_payload = {
            "service": svc_name,
            "label": TOR_SOURCE_LABEL,
            "simulated": True,
            "images": files,
        }
        (svc_dir / "index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")

    return {"service_1": s1_files, "service_2": s2_files}


def write_torrc(port1: int, port2: int, runtime_dir: Path = RUNTIME_DIR, socks_port: int = TOR_SOCKS_PORT) -> Path:
    """Write a torrc configuring two HiddenServiceDirs forwarding port 80 to 127.0.0.1:<port>."""
    runtime_dir.mkdir(parents=True, exist_ok=True)
    tor_data = runtime_dir / "tor_data"
    hs1 = runtime_dir / "hs_service_1"
    hs2 = runtime_dir / "hs_service_2"
    for d in (tor_data, hs1, hs2):
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except OSError:
            pass

    torrc_path = runtime_dir / "torrc"
    tor_log = runtime_dir / "tor.log"
    content = "\n".join([
        f"SocksPort 127.0.0.1:{socks_port}",
        f"DataDirectory {tor_data.as_posix()}",
        f"HiddenServiceDir {hs1.as_posix()}",
        f"HiddenServicePort 80 127.0.0.1:{port1}",
        f"HiddenServiceDir {hs2.as_posix()}",
        f"HiddenServicePort 80 127.0.0.1:{port2}",
        f"Log notice file {tor_log.as_posix()}",
        "",
    ])
    torrc_path.write_text(content, encoding="utf-8")
    return torrc_path


def _wait_for_local_http(port: int, timeout_s: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            time.sleep(0.15)
    return False


def _probe_onion_ready(onion_host: str, socks_port: int = TOR_SOCKS_PORT) -> bool:
    """Return True once http://<onion_host>/index.json responds over socks5h://127.0.0.1:9050."""
    from crawler.tor_source import _http_get_via_socks5h

    try:
        status, _, body = _http_get_via_socks5h(
            f"http://{onion_host}/index.json",
            socks_host=TOR_SOCKS_HOST,
            socks_port=socks_port,
            timeout=12.0,
        )
        return status == 200 and b"images" in body
    except Exception:
        return False


def _kill_pid(pid: int | None) -> None:
    if not pid:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        else:
            os.kill(int(pid), signal.SIGTERM)
    except OSError:
        pass


def stop_lab(runtime_dir: Path = RUNTIME_DIR) -> None:
    """Terminate any running lab HTTP servers and self-hosted Tor daemon."""
    state_file = runtime_dir / "runtime_services.json"
    if not state_file.exists():
        return
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return
    _kill_pid(state.get("tor_pid"))
    for svc in (state.get("services") or {}).values():
        _kill_pid(svc.get("http_pid"))


def stop_service(service_num: int, runtime_dir: Path = RUNTIME_DIR) -> dict:
    """Stop one self-hosted HTTP backend (e.g. service 2) to demo 'inaccessible' handling."""
    state_file = runtime_dir / "runtime_services.json"
    if not state_file.exists():
        raise FileNotFoundError("Onion lab is not running (runtime_services.json missing).")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    key = f"service_{service_num}"
    svc = (state.get("services") or {}).get(key)
    if not svc:
        raise KeyError(f"Unknown service '{key}'.")
    _kill_pid(svc.get("http_pid"))
    svc["stopped_for_demo"] = True
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def start_lab(
    publish_timeout_s: float = 180.0,
    no_tor: bool | None = None,
    runtime_dir: Path = RUNTIME_DIR,
    lab_dir: Path = LAB_DATA_DIR,
) -> dict:
    """Start 2 loopback HTTP servers + optional Tor hidden services (with <=3m local fallback)."""
    stop_lab(runtime_dir)
    files_by_svc = prepare_lab_directories(lab_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)

    port1 = _pick_free_loopback_port()
    port2 = _pick_free_loopback_port()
    while port2 == port1:
        port2 = _pick_free_loopback_port()

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    p1 = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port1), "--bind", "127.0.0.1", "-d", str(lab_dir / "service_1")],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port2), "--bind", "127.0.0.1", "-d", str(lab_dir / "service_2")],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )

    if not (_wait_for_local_http(port1) and _wait_for_local_http(port2)):
        _kill_pid(p1.pid)
        _kill_pid(p2.pid)
        raise RuntimeError("Failed to bind local 127.0.0.1 HTTP servers for Onion Lab.")

    torrc_path = write_torrc(port1, port2, runtime_dir=runtime_dir)

    # Never run Tor on Windows laptop ("No Tor use on the laptop")
    if no_tor is None:
        no_tor = os.name == "nt"

    tor_bin = None if no_tor else shutil.which("tor")
    tor_proc = None
    tor_live = False
    onion1 = None
    onion2 = None
    fallback_reason = ""

    if tor_bin is None:
        fallback_reason = "Tor disabled on laptop (--no-tor / Windows)" if no_tor else "tor binary not installed"
    else:
        try:
            tor_proc = subprocess.Popen(
                [tor_bin, "-f", str(torrc_path)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            hs1_host_file = runtime_dir / "hs_service_1" / "hostname"
            hs2_host_file = runtime_dir / "hs_service_2" / "hostname"
            deadline = time.monotonic() + min(float(publish_timeout_s), 180.0)

            while time.monotonic() < deadline:
                if tor_proc.poll() is not None:
                    fallback_reason = f"tor exited early with code {tor_proc.returncode}"
                    break
                if hs1_host_file.exists() and hs2_host_file.exists():
                    onion1 = hs1_host_file.read_text(encoding="utf-8").strip()
                    onion2 = hs2_host_file.read_text(encoding="utf-8").strip()
                    if onion1.endswith(".onion") and onion2.endswith(".onion"):
                        if _probe_onion_ready(onion1) and _probe_onion_ready(onion2):
                            tor_live = True
                            break
                time.sleep(2.0)

            if not tor_live and not fallback_reason:
                fallback_reason = f"onion descriptor did not publish within {publish_timeout_s:.0f}s"
        except Exception as exc:
            fallback_reason = f"tor launch error: {exc}"

    if not tor_live and tor_proc is not None:
        _kill_pid(tor_proc.pid)
        tor_proc = None

    allowlist_entries: list[str] = []
    if tor_live and onion1 and onion2:
        mode = "tor_onion"
        banner = None
        svc1_base = f"http://{onion1}"
        svc2_base = f"http://{onion2}"
        allowlist_entries = [onion1, onion2]
    else:
        mode = "local_simulation"
        banner = TOR_FALLBACK_BANNER
        svc1_base = f"http://127.0.0.1:{port1}"
        svc2_base = f"http://127.0.0.1:{port2}"
        allowlist_entries = [f"127.0.0.1:{port1}", f"127.0.0.1:{port2}"]
        if onion1 and onion1.endswith(".onion"):
            allowlist_entries.append(onion1)
        if onion2 and onion2.endswith(".onion"):
            allowlist_entries.append(onion2)

    allowlist_path = runtime_dir / "allowlist.txt"
    allowlist_path.write_text("\n".join(allowlist_entries) + "\n", encoding="utf-8")

    state = {
        "label": TOR_SOURCE_LABEL,
        "simulated": True,
        "mode": mode,
        "tor_active": tor_live,
        "banner": banner,
        "fallback_reason": fallback_reason,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "torrc_path": str(torrc_path),
        "allowlist_path": str(allowlist_path),
        "tor_pid": tor_proc.pid if tor_proc is not None else None,
        "socks5h_proxy": f"socks5h://{TOR_SOCKS_HOST}:{TOR_SOCKS_PORT}",
        "services": {
            "service_1": {
                "onion_hostname": onion1,
                "local_url": f"http://127.0.0.1:{port1}",
                "active_base_url": svc1_base,
                "http_pid": p1.pid,
                "images": files_by_svc["service_1"],
                "stopped_for_demo": False,
            },
            "service_2": {
                "onion_hostname": onion2,
                "local_url": f"http://127.0.0.1:{port2}",
                "active_base_url": svc2_base,
                "http_pid": p2.pid,
                "images": files_by_svc["service_2"],
                "stopped_for_demo": False,
            },
        },
    }
    (runtime_dir / "runtime_services.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    return state


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", action="store_true", help="Start the 2-service self-hosted onion lab")
    ap.add_argument("--stop", action="store_true", help="Stop all running onion lab processes")
    ap.add_argument("--stop-service", type=int, choices=[1, 2], default=None, help="Stop one service for demo")
    ap.add_argument("--no-tor", action="store_true", help="Force local 127.0.0.1 simulation without starting Tor")
    ap.add_argument("--timeout", type=float, default=180.0, help="Max seconds to wait for .onion publication (<=180)")
    args = ap.parse_args(argv)

    if args.stop:
        stop_lab()
        print("Onion lab stopped.")
        return 0
    if args.stop_service is not None:
        st = stop_service(args.stop_service)
        print(f"Stopped service_{args.stop_service} for inaccessible demo. Mode={st['mode']}")
        return 0

    state = start_lab(publish_timeout_s=args.timeout, no_tor=True if args.no_tor else None)
    print(f"[{state['label']}] mode={state['mode']}")
    if state["banner"]:
        print(f"BANNER: {state['banner']} ({state['fallback_reason']})")
    for k, svc in state["services"].items():
        print(
            f"  {k}: onion={svc['onion_hostname'] or '(not generated)'} "
            f"active={svc['active_base_url']} images={len(svc['images'])}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
