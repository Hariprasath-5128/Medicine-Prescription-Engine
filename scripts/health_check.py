"""Report what a running API server can actually do, and exit non-zero if not.

    python scripts/health_check.py                 # default http://127.0.0.1:8000
    python scripts/health_check.py --wait 90       # poll until it comes up

Used by run.cmd between starting the API and starting the UI, so the browser
does not open onto an "API offline" badge. Useful on its own to find out why
`/chat` is answering without generated prose.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def fetch(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=5) as response:
        return json.load(response)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--wait", type=float, default=0,
                    help="seconds to keep polling before giving up")
    ap.add_argument("--probe", action="store_true",
                    help="print nothing; exit 0 only if THIS app is on that "
                         "port. Port 8000 is popular, and a stranger's server "
                         "answering 404 must not be mistaken for ours.")
    args = ap.parse_args()

    health_url = f"{args.url.rstrip('/')}/health"
    deadline = time.time() + args.wait
    while True:
        try:
            data = fetch(health_url)
            break
        except urllib.error.HTTPError as exc:
            # Someone is listening and answering - just not us. Retrying will
            # not help, so say so immediately rather than after the timeout.
            if args.probe:
                return 1
            print(f"  [X] port {args.url.rsplit(':', 1)[-1]} is taken by another "
                  f"application (it answered HTTP {exc.code} on /health).")
            print(f"      Close it, or serve elsewhere:")
            print(f"        uvicorn src.api.main:app --port 8001")
            print(f"        set NEXT_PUBLIC_API_BASE=http://127.0.0.1:8001 "
                  f"(frontend)")
            return 1
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            if time.time() >= deadline:
                if args.probe:
                    return 1
                print(f"  [X] no API at {health_url} ({exc})")
                print(f"      start it: "
                      f"venv\\Scripts\\python.exe -m uvicorn src.api.main:app "
                      f"--port 8000")
                return 1
            time.sleep(2)

    # `recommender_trained` is ours and no one else's. Something answering 200
    # on /health without it is a different application on the same port.
    if "recommender_trained" not in data:
        if args.probe:
            return 1
        print(f"  [X] something is answering {health_url}, but it is not this "
              f"app.")
        print(f"      Free the port, or serve on another one: "
              f"uvicorn src.api.main:app --port 8001")
        return 1
    if args.probe:
        return 0

    qa = data.get("qa_model") or {}
    rows = [
        ("evidence index", bool(data.get("evidence_db")),
         f"{data.get('chunks', 0):,} chunks"),
        ("recommender", bool(data.get("recommender_trained")),
         "artifacts/recommender"),
        ("QA model", bool(qa.get("ready")), qa.get("detail", "")),
    ]
    for name, ok, detail in rows:
        print(f"  [{'+' if ok else '-'}] {name:<15} {detail}")

    # The QA model is optional by design: without it answers still carry the
    # assessment and the citations, just no generated prose.
    required = all(ok for name, ok, _ in rows if name != "QA model")
    if not required:
        print("\n  Core components missing - see docs/RUNBOOK.md")
        return 1
    if not qa.get("ready"):
        print("\n  Answers will skip the generated prose. Everything else works.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
