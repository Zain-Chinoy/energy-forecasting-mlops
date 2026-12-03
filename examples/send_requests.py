"""Send a batch of /predict requests to a running service, for the /drift demo.

    python examples/send_requests.py --scenario normal    # looks like the training data
    python examples/send_requests.py --scenario hot       # temperatures ~5 C above training
    curl http://127.0.0.1:8000/drift

Standard library only. Use --url to target the Render service instead of localhost.
"""

import argparse
import json
import random
import urllib.request
from datetime import datetime, timedelta

# Typical training values (mean, standard deviation) per city temperature.
TEMPS = {"T2M_toc": (27.6, 1.7), "T2M_san": (27.1, 2.8), "T2M_dav": (24.9, 2.2)}
HOT_OFFSET = 5.0  # degrees C added in the "hot" scenario


def make_request(rng: random.Random, scenario: str) -> dict:
    """One valid /predict payload; timestamps are spread over a normal training year."""
    when = datetime(2018, 1, 1) + timedelta(hours=rng.randrange(365 * 24))
    shift = HOT_OFFSET if scenario == "hot" else 0.0
    payload = {"timestamp": when.isoformat()}
    for name, (mean, sd) in TEMPS.items():
        payload[name] = round(rng.gauss(mean + shift, sd), 2)
    for city, hum, rain, wind in (
        ("toc", 0.0189, 0.05, 12.0),
        ("san", 0.0185, 0.08, 6.5),
        ("dav", 0.0178, 0.10, 3.2),
    ):
        payload[f"QV2M_{city}"] = round(max(hum * rng.uniform(0.9, 1.1), 0.0), 4)
        payload[f"TQL_{city}"] = round(max(rain * rng.uniform(0.0, 2.0), 0.0), 3)
        payload[f"W2M_{city}"] = round(max(wind * rng.uniform(0.7, 1.3), 0.0), 2)
    payload["holiday"] = int(rng.random() < 0.06)
    payload["school"] = int(rng.random() < 0.70)
    return payload


def post(url: str, payload: dict) -> int:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--scenario", choices=["normal", "hot"], default="normal")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    rng = random.Random(args.seed)
    ok = sum(
        post(f"{args.url}/predict", make_request(rng, args.scenario)) == 200 for _ in range(args.n)
    )
    print(f"sent {args.n} '{args.scenario}' requests, {ok} succeeded. Now check GET /drift")


if __name__ == "__main__":
    main()
