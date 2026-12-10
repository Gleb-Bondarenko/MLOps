"""Watch a running service through a rollout: every second, how many requests
succeeded and which model versions answered.

    uv run python scripts/watch_rollout.py --url http://127.0.0.1:30080 --seconds 90

Each request asks /health (which model) and /predict (a real prediction), so
a replica that serves health checks but fails predictions is caught too. A
rollout without downtime shows zero failures while the model hashes change.
A service that requires a key gets it from --api-key or HTE_LAB_API_KEY.
"""

import argparse
import os
import time
from collections import Counter

import httpx

REACTION = {
    "aryl_halide": "1-iodo-4-methoxybenzene",
    "ligand": "AdBrettPhos",
    "base": "MTBD",
    "additive": "5-phenylisoxazole",
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch a service through a rollout.")
    parser.add_argument("--url", default="http://127.0.0.1:30080")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--rate", type=int, default=10, help="requests per second")
    parser.add_argument("--api-key", default=os.environ.get("HTE_LAB_API_KEY", ""))
    args = parser.parse_args()
    headers = {"X-API-Key": args.api_key} if args.api_key else {}

    totals: Counter[str] = Counter()
    # trust_env=False: ignore proxies from the environment; this is localhost.
    with httpx.Client(
        base_url=args.url, headers=headers, timeout=2.0, trust_env=False
    ) as client:
        interval = 1.0 / args.rate
        next_at = time.monotonic()
        for second in range(1, args.seconds + 1):
            models: Counter[str] = Counter()
            failed = 0
            for _ in range(args.rate):
                try:
                    health = client.get("/health").json()
                    answer = client.post("/predict", json={"reactions": [REACTION]})
                    answer.raise_for_status()
                    models[health.get("model_sha256", "?")] += 1
                except (httpx.HTTPError, ValueError):
                    failed += 1
                next_at += interval
                time.sleep(max(0.0, next_at - time.monotonic()))
            totals.update(models)
            totals["failed"] += failed
            seen = ", ".join(f"{sha}: {n}" for sha, n in sorted(models.items()))
            ok = sum(models.values())
            print(f"{second:4d}s  ok {ok:3d}  failed {failed:3d}  {seen}")

    print("\ntotal:", dict(totals))


if __name__ == "__main__":
    main()
