"""선택형 LLM 계층. OPENAI_API_KEY가 있으면 켜지고, 없으면 core의 규칙 기반으로 동작한다.

- LLM은 (1) 질문 → 조회 도구 선택(Tool Calling), (2) 장부 입력 → 예산 ID·거래처·일정 선택(JSON)만 한다.
- 금액 계산과 권한 검사는 항상 core가 한다.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd

import core


def _load_env(path: Path = Path(__file__).with_name(".env")) -> None:
    """프로젝트 폴더의 .env를 읽는다. 이미 설정된 환경변수는 덮어쓰지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip().strip('"').strip("'")
        if val:  # 빈 값(OPENAI_API_KEY=)은 무시 → 규칙 기반 모드 유지
            os.environ.setdefault(key.strip(), val)


_load_env()

MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# gpt-6-luna·gpt-5.5처럼 도구 호출에 추론 끄기가 필요한 모델은 .env에 OPENAI_REASONING_EFFORT=none
_EFFORT = os.getenv("OPENAI_REASONING_EFFORT")
OPTS = {"temperature": 0, **({"reasoning_effort": _EFFORT} if _EFFORT else {})}


def available() -> bool:
    if not os.getenv("OPENAI_API_KEY"):
        return False
    try:
        import openai  # noqa: F401
        return True
    except ImportError:
        return False


def _client():
    from openai import OpenAI
    return OpenAI()


def _jsonable(x):
    if isinstance(x, pd.DataFrame):
        # 합계는 코드가 계산해 넘긴다 (LLM이 행을 직접 더하면 틀림)
        money = [c for c in core.MONEY_COLS if c in x]
        return {"rows": x.to_dict("records"), "totals": {c: int(x[c].sum()) for c in money}} if money else x.to_dict("records")
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    return x


SYSTEM_QA = """너는 주식회사 헤이트슬롭 재무·회계부의 AI 비서 '이헤슬비서'이다.
규칙:
- 금액은 반드시 도구 결과에 있는 숫자만 사용한다. 직접 더하거나 추정하지 않는다. 합계는 도구 결과의 totals를 그대로 쓴다.
- 답변 끝에 근거 기록 ID(BUD-, TXN-, CLM-, PAY-, EVT-)를 '근거:'로 나열한다.
- 도구가 권한 오류를 돌려주면 그 사유를 그대로 정중히 안내하고 다른 부서 데이터를 추측하지 않는다.
- 한국어로 3~6문장, 금액은 1,234,000원 형식.
- 반기: 이번 반기 2026-H2, 지난 반기 2026-H1, 그 전 반기 2025-H2.
현재 사용자: {user} ({role}). 데이터 기준일: {base}."""


MAX_ROUNDS = 5  # 도구 호출 차례 수 (반기·부서별 비교 질문은 3~4차례 필요)


def answer(store: core.Store, user: str, question: str) -> dict:
    """Tool Calling Agent: 질문 → 도구 호출(권한 적용) → 답변."""
    client = _client()
    msgs = [
        {"role": "system", "content": SYSTEM_QA.format(user=user, role=core.USERS[user]["role"], base=core.BASE_DATE)},
        {"role": "user", "content": question},
    ]
    calls, results = [], []
    for i in range(MAX_ROUNDS + 1):
        # 마지막 차례에는 도구를 막아, 비교 질문처럼 호출이 많아도 모은 결과로 반드시 답하게 한다
        last = {"tool_choice": "none"} if i == MAX_ROUNDS else {}
        r = client.chat.completions.create(model=MODEL, messages=msgs, tools=core.tool_spec(), **last, **OPTS)
        m = r.choices[0].message
        if not m.tool_calls:
            return {"text": m.content, "calls": calls, "results": results}
        msgs.append(m)
        for tc in m.tool_calls:
            args = json.loads(tc.function.arguments or "{}")
            calls.append((tc.function.name, args))
            try:
                res = core.run_tool(store, user, tc.function.name, args)
                results.append((tc.function.name, res))
                payload = json.dumps(_jsonable(res), ensure_ascii=False, default=str)
            except (core.PermissionDenied, ValueError) as e:
                results.append((tc.function.name, e))
                kind = "permission_denied" if isinstance(e, core.PermissionDenied) else "invalid_argument"
                payload = json.dumps({"error": kind, "message": str(e)}, ensure_ascii=False)
            msgs.append({"role": "tool", "tool_call_id": tc.id, "content": payload[:12000]})
    return {"text": "도구 호출이 너무 많아 답변을 마치지 못했어요.", "calls": calls, "results": results}


SYSTEM_ENTRY = """너는 회계 장부 입력 도우미다. 입력 문장을 보고 아래 JSON만 출력한다.
{"budget_id": 예산 목록 중 하나, "amount": 정수(원), "vendor": "공급사-000" 또는 null, "date": "YYYY-MM-DD" 또는 null, "reason": "선택 이유 한 문장"}
- 분류(지출 항목)는 출력하지 않는다. 예산 ID만 고르면 분류는 시스템이 예산에서 가져온다.
- 과거 유사 기록과 거래처 이력을 근거로 예산 ID를 고른다.
- 연도가 없으면 2026년으로 본다."""


def pick_for_entry(store: core.Store, text: str) -> dict | None:
    """Context Engineering + RAG: 예산 목록 + 과거 유사 기록 + 거래처 이력을 컨텍스트로 넣어 예산 ID 선택."""
    b = store.budget[store.budget["half"] == core.CURRENT_HALF][["budget_id", "dept", "item", "basis"]]
    sims = core.similar_records(store, text, k=6)[["description", "item", "budget_id", "counterparty"]]
    ctx = (
        "## 2026-H2 예산 목록\n" + b.to_csv(index=False)
        + "\n## 과거 유사 기록 (검색 결과)\n" + sims.to_csv(index=False)
        + "\n## 입력\n" + text
    )
    try:
        r = _client().chat.completions.create(
            model=MODEL, **OPTS, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_ENTRY}, {"role": "user", "content": ctx}],
        )
        return json.loads(r.choices[0].message.content)
    except Exception:
        return None
