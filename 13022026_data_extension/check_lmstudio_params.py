import argparse
import json
import time
from datetime import datetime, timezone

import requests


LMSTUDIO_API_URL = "http://127.0.0.1:1234/v1/chat/completions"


def build_payload(model_name, run_id, seed, max_tokens):
    messages = [
        {
            "role": "system",
            "content": (
                "You are a strict responder. Reply with exactly one token-like word: ok"
            ),
        },
        {
            "role": "user",
            "content": (
                f"LMSTUDIO_PARAM_CHECK run_id={run_id} seed={seed}. "
                "Reply exactly: ok"
            ),
        },
    ]

    return {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "repeat_penalty": 1.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "seed": seed,
        "min_p": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Send controlled requests to LM Studio to verify applied inference params"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Model name loaded in LM Studio, e.g. qwen/qwen3-next-80b",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    args = parser.parse_args()

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{args.model.replace('/', '_')}__{ts}"

    print(f"LM Studio param check run_id: {run_id}")
    print("Payload template:")
    print(
        json.dumps(
            build_payload(
                model_name=args.model,
                run_id=run_id,
                seed=args.seed,
                max_tokens=args.max_tokens,
            ),
            indent=2,
            ensure_ascii=True,
        )
    )
    print("")

    for i in range(args.repeats):
        payload = build_payload(
            model_name=args.model,
            run_id=f"{run_id}__req{i + 1}",
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
        try:
            resp = requests.post(LMSTUDIO_API_URL, json=payload, timeout=60)
            print(f"[{i + 1}/{args.repeats}] status={resp.status_code}")
            if resp.status_code == 200:
                data = resp.json()
                content = data["choices"][0]["message"]["content"].strip()
                print(f"  response={content!r}")
            else:
                print(f"  body={resp.text[:500]}")
        except requests.RequestException as exc:
            print(f"[{i + 1}/{args.repeats}] request_error={exc}")
        time.sleep(args.delay_seconds)

    print("\nDone. In LM Studio logs, search for: LMSTUDIO_PARAM_CHECK and the run_id above.")


if __name__ == "__main__":
    main()
