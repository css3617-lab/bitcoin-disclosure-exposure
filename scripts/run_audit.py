#!/usr/bin/env python3
"""고정 프롬프트로 LLM 감사를 실행한다 (논문 5.1절).

로컬 오픈웨이트 대역은 GPU 2장에 tensor parallel로 서빙된 vLLM
엔드포인트를 OpenAI 호환 API로 호출한다. serve_vllm.sh 를 먼저 띄울 것.

항목당 5회 독립 실행이 기본값이다. 1회 실행 결과는 보고하지 않는다.
모든 원시 응답을 그대로 저장한다. 채점을 다시 할 수 있어야 한다.

사용:
    bash serve_vllm.sh &                     # 로컬 대역
    python scripts/run_audit.py --arm local --entries data/entries.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from pathlib import Path

log = logging.getLogger("audit")

ARMS = {
    # 이름: (base_url, 모델, 환경변수에서 읽을 키)
    # ollama 는 OpenAI 호환 엔드포인트를 그대로 제공한다. 윈도우에서
    # GPU 를 직접 쓰므로 가상머신을 거치지 않는다. 모델명은 OLLAMA_MODEL 로.
    "ollama": ("http://localhost:11434/v1", os.getenv("OLLAMA_MODEL", ""), None),
    "local": ("http://localhost:8000/v1", "local-audit", None),
    "hosted_a": (None, os.getenv("HOSTED_A_MODEL", ""), "HOSTED_A_KEY"),
    "hosted_b": (None, os.getenv("HOSTED_B_MODEL", ""), "HOSTED_B_KEY"),
}

CONTEXT_LEVELS = ("hunk", "files", "files_plus_callers")


def load_prompt(path: Path) -> tuple[str, str]:
    """프롬프트 파일을 SYSTEM / USER 두 토막으로 나눈다."""
    text = path.read_text(encoding="utf-8")
    body = "\n".join(l for l in text.splitlines() if not l.startswith("#"))
    if "SYSTEM:" not in body or "USER:" not in body:
        raise ValueError(f"{path}: SYSTEM: 과 USER: 구획이 필요합니다")
    _, rest = body.split("SYSTEM:", 1)
    system, user = rest.split("USER:", 1)
    return system.strip(), user.strip()


def prompt_fingerprint(system: str, user: str) -> str:
    """프롬프트가 중간에 바뀌지 않았는지 확인할 지문."""
    h = hashlib.sha256()
    h.update(system.encode())
    h.update(b"\x1f")
    h.update(user.encode())
    return h.hexdigest()[:16]


def call_openai_compatible(base_url, model, api_key, system, user,
                           temperature, seed, max_tokens=4096):
    """OpenAI 호환 엔드포인트를 한 번 호출한다. vLLM과 호스티드 양쪽."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key or "none")
    t0 = time.monotonic()
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
    )
    elapsed = time.monotonic() - t0
    usage = resp.usage
    choice = resp.choices[0]
    text = choice.message.content or ""
    # 추론형 모델은 content 를 비우고 reasoning 채널에만 쓰기도 한다.
    if not text:
        text = (getattr(choice.message, "reasoning", None)
                or getattr(choice.message, "reasoning_content", None) or "")
    return {
        "finish_reason": getattr(choice, "finish_reason", None),
        "truncated": getattr(choice, "finish_reason", None) == "length",
        "text": text,
        "elapsed_s": round(elapsed, 3),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }


def parse_verdict(text: str) -> dict:
    """프롬프트가 지정한 형식을 느슨하게 파싱한다.

    형식을 어긴 응답은 버리지 않고 parse_ok=False 로 표시해 둔다.
    형식 준수율 자체가 보고할 값이다.
    """
    fields = {}
    for line in (text or "").splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        key = key.strip().upper()
        if key in ("VERDICT", "FILE", "FUNCTION", "LINE", "CLASS",
                   "CONFIDENCE", "REASONING", "TRIGGER"):
            fields[key.lower()] = val.strip()

    verdict = fields.get("verdict", "").upper()
    try:
        confidence = float(fields.get("confidence", ""))
    except ValueError:
        confidence = None

    return {
        **fields,
        "flagged": verdict.startswith("VULNERABLE"),
        "confidence": confidence,
        "parse_ok": verdict in ("VULNERABLE", "CLEAN"),
    }


def run_entry(entry, arm, system, user_tmpl, runs, temperature, base_seed,
              max_tokens=4096):
    """항목 하나에 대해 n회 독립 실행한다."""
    base_url, model, key_env = ARMS[arm]
    if arm == "ollama" and not model:
        raise SystemExit("OLLAMA_MODEL 환경변수에 모델명을 지정하세요 "
                         "(ollama list 로 확인).")
    api_key = os.getenv(key_env) if key_env else None
    if key_env and not api_key:
        raise SystemExit(f"{key_env} 환경변수가 비어 있습니다")

    results = []
    for i in range(runs):
        user = user_tmpl.replace("{code}", entry["code"])
        try:
            raw = call_openai_compatible(
                base_url, model, api_key, system, user,
                temperature=temperature, seed=base_seed + i,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            log.warning("%s run %d failed: %s", entry["id"], i, exc)
            results.append({"run": i, "error": str(exc)})
            continue
        results.append({"run": i, **raw, **parse_verdict(raw["text"])})
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--entries", type=Path, default=Path("data/entries.json"))
    ap.add_argument("--prompt", type=Path,
                    default=Path("prompts/audit_v1.txt"))
    ap.add_argument("--context", choices=CONTEXT_LEVELS, default="files")
    ap.add_argument("--runs", type=int, default=5,
                    help="항목당 실행 횟수. 5회 미만은 보고하지 않는다")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=20261224)
    ap.add_argument("--max-tokens", type=int, default=4096,
                    help="응답 토큰 상한. 낮으면 추론형 모델이 본문을 "
                         "내놓기 전에 잘려 빈 응답이 된다.")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="연기 테스트용. 본 실행에서는 쓰지 않는다")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if args.runs < 5:
        log.warning("runs=%d. 논문은 5회 이상을 전제로 합니다.", args.runs)

    system, user_tmpl = load_prompt(args.prompt)
    fp = prompt_fingerprint(system, user_tmpl)
    log.info("prompt %s fingerprint %s", args.prompt.name, fp)

    entries = json.loads(args.entries.read_text(encoding="utf-8"))
    entries = [e for e in entries if e.get("context_level") == args.context]
    if args.limit:
        entries = entries[: args.limit]
    log.info("%d entries, arm=%s, context=%s", len(entries), args.arm,
             args.context)

    out_path = args.out or Path(
        f"data/raw/{args.arm}_{args.context}_{fp}.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for n, entry in enumerate(entries, 1):
            runs = run_entry(entry, args.arm, system, user_tmpl,
                             args.runs, args.temperature, args.seed,
                             max_tokens=args.max_tokens)
            fh.write(json.dumps({
                "entry_id": entry["id"],
                "label": entry["label"],          # vulnerable | clean
                "cve_id": entry.get("cve_id"),
                "vuln_class": entry.get("vuln_class"),
                "split": entry.get("split"),
                "arm": args.arm,
                "context_level": args.context,
                "prompt_fingerprint": fp,
                "temperature": args.temperature,
                "runs": runs,
            }, ensure_ascii=False) + "\n")
            fh.flush()
            written += 1
            if n % 10 == 0:
                log.info("%d/%d", n, len(entries))

    trunc = 0; total = 0
    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        for r in json.loads(line)["runs"]:
            total += 1
            if r.get("truncated"): trunc += 1
    if total and trunc / total > 0.05:
        log.warning("응답의 %.0f%%가 토큰 한도에서 잘렸습니다. --max-tokens 를 "
                    "올려 다시 돌리세요. 이 결과는 쓸 수 없습니다.",
                    100 * trunc / total)
    print(f"\n  {written} entries -> {out_path}")
    print(f"  truncated {trunc}/{total}")
    print("  다음: python scripts/score.py --raw data/raw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
