"""이헤슬비서 — 핵심 로직 (권한 필터, 금액 계산, 정합성 점검, 결산 타임라인, 장부 입력 도우미).

원칙
- 금액은 모두 이 모듈(코드)이 계산한다. LLM은 금액을 만들지 않는다.
- 권한은 데이터를 꺼내는 단계에서 코드로 적용한다.
- 분류(지출 항목)는 예산 ID에서 파생한다. AI는 예산 ID만 고른다.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE_DATE = date(2026, 11, 26)      # 데이터 기준일
CLOSING_DATE = date(2026, 12, 30)   # 하반기 회계 결산일 (사내 일정)
CURRENT_HALF = "2026-H2"
HALVES = ["2025-H2", "2026-H1", "2026-H2"]  # data/halves.csv 순서
MONEY_COLS = ["allocated", "spent", "approved_unpaid", "under_review", "remaining", "amount"]  # 합계를 내는 금액 칸
APPROVAL_LIMIT = 300_000            # POL-007/008
LATE_CLAIM_DAYS = 14

USERS = {
    "노헤슬": {"role": "CEO", "dept": "전체", "scope": None, "rule": "POL-001"},
    "이헤슬": {"role": "재무·회계부", "dept": "재무·회계부", "scope": None, "rule": "POL-002"},
    "김헤슬": {"role": "교육·지식관리부", "dept": "교육·지식관리부", "scope": "교육·지식관리부", "rule": "POL-003"},
    "박헤슬": {"role": "운영·기획부", "dept": "운영·기획부", "scope": "운영·기획부", "rule": "POL-004"},
}
DEPTS = ["교육·지식관리부", "운영·기획부", "재무·회계부"]
DEFAULT_PASSWORD = "1234"  # 초기 비밀번호. .env의 PW_<이름>=... 으로 사용자별 변경


def check_password(user: str, pw: str) -> bool:
    import hmac, os
    expected = os.getenv(f"PW_{user}") or DEFAULT_PASSWORD
    return user in USERS and hmac.compare_digest(pw.encode(), expected.encode())

OPEN_UNPAID = {"승인"}
UNDER_REVIEW = {"요청", "검토 중"}


def won(x) -> str:
    try:
        return f"{int(round(float(x))):,}원"
    except (TypeError, ValueError):
        return "-"


# ---------------------------------------------------------------- 데이터 로드
@dataclass
class Store:
    budget: pd.DataFrame
    halves: pd.DataFrame
    expected_income: pd.DataFrame
    txns: pd.DataFrame
    claims: pd.DataFrame
    payments: pd.DataFrame
    policies: pd.DataFrame
    calendar: pd.DataFrame
    new_entries: list = field(default_factory=list)  # 입력 도우미로 저장한 새 기록 (사본)


def _read(name: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / name, dtype=str, keep_default_na=False)
    return df


def load_store() -> Store:
    budget = _read("budget.csv")
    for c in ("allocated", "sheet_spent"):
        budget[c] = budget[c].astype(int)
    halves = _read("halves.csv")
    for c in ("opening_balance", "expected_income", "sheet_actual_income", "sheet_actual_expense"):
        halves[c] = halves[c].astype(int)
    exp = _read("expected_income.csv")
    exp["expected"] = exp["expected"].astype(int)
    txns = _read("transactions.csv")
    txns["amount"] = txns["amount"].astype(int)
    claims = _read("claims.csv")
    claims["requested"] = claims["requested"].astype(int)
    claims["approved"] = pd.to_numeric(claims["approved"].replace("", None), errors="coerce").fillna(0).astype(int)
    pays = _read("payments.csv")
    pays["planned"] = pays["planned"].astype(int)
    pays["approved"] = pd.to_numeric(pays["approved"].replace("", None), errors="coerce").fillna(0).astype(int)
    return Store(budget, halves, exp, txns, claims, pays, _read("policies.csv"), _read("calendar.csv"))


# ---------------------------------------------------------------- 권한 (POL-001~004)
class PermissionDenied(Exception):
    pass


def scope_of(user: str):
    return USERS[user]["scope"]


def can_see_dept(user: str, dept: str) -> bool:
    s = scope_of(user)
    return s is None or s == dept


def check_dept(user: str, dept: str | None):
    if dept and not can_see_dept(user, dept):
        rule = USERS[user]["rule"]
        raise PermissionDenied(
            f"{user}님은 {rule}에 따라 {scope_of(user)} 기록만 조회할 수 있어요. "
            f"{dept} 기록은 조회 권한이 없습니다."
        )


def visible(df: pd.DataFrame, user: str, dept_col: str = "dept") -> pd.DataFrame:
    s = scope_of(user)
    if s is None:
        return df
    return df[df[dept_col] == s]


def require_company_view(user: str):
    if scope_of(user) is not None:
        raise PermissionDenied(
            f"회사 전체 자금 현황은 노헤슬(POL-001)과 이헤슬(POL-002)만 조회할 수 있어요. "
            f"{user}님은 {scope_of(user)} 예산 현황을 조회할 수 있습니다."
        )


# ---------------------------------------------------------------- 금액 계산
def _budget_lookup(store: Store) -> dict:
    return store.budget.set_index("budget_id").to_dict("index")


def budget_status(store: Store, user: str, half: str = CURRENT_HALF, dept: str | None = None) -> pd.DataFrame:
    """예산 ID별 편성·집행·승인 미지급·검토 중·잔여 (POL-012). 권한 필터 적용."""
    check_dept(user, dept)
    b = visible(store.budget[store.budget["half"] == half], user)
    if dept:
        b = b[b["dept"] == dept]
    out = b[["budget_id", "dept", "item", "allocated"]].copy()

    t = store.txns[(store.txns["io"] == "출금")]
    spent = t.groupby("budget_id")["amount"].sum()
    c, p = store.claims, store.payments
    unpaid = (c[c["status"].isin(OPEN_UNPAID)].groupby("budget_id")["approved"].sum()
              .add(p[p["status"].isin(OPEN_UNPAID)].groupby("budget_id")["approved"].sum(), fill_value=0))
    review = (c[c["status"].isin(UNDER_REVIEW)].groupby("budget_id")["requested"].sum()
              .add(p[p["status"].isin(UNDER_REVIEW)].groupby("budget_id")["planned"].sum(), fill_value=0))

    out["spent"] = out["budget_id"].map(spent).fillna(0).astype(int)
    out["approved_unpaid"] = out["budget_id"].map(unpaid).fillna(0).astype(int)
    out["under_review"] = out["budget_id"].map(review).fillna(0).astype(int)
    out["remaining"] = out["allocated"] - out["spent"] - out["approved_unpaid"]
    return out.reset_index(drop=True)


def fund_status(store: Store, user: str, half: str = CURRENT_HALF) -> dict:
    """회사 전체 반기 자금 현황 (노헤슬·이헤슬만)."""
    require_company_view(user)
    h = store.halves.set_index("half").loc[half]
    t = store.txns[store.txns["half"] == half]
    income = int(t[t["io"] == "입금"]["amount"].sum())
    expense = int(t[t["io"] == "출금"]["amount"].sum())
    balance = int(h["opening_balance"]) + income - expense
    bs = budget_status(store, user, half)
    unpaid = int(bs["approved_unpaid"].sum())
    review = int(bs["under_review"].sum())
    return {
        "half": half,
        "opening_balance": int(h["opening_balance"]),
        "expected_income": int(h["expected_income"]),
        "actual_income": income,
        "actual_expense": expense,
        "balance": balance,
        "approved_unpaid": unpaid,
        "balance_after_unpaid": balance - unpaid,
        "under_review": review,
        "income_to_come": int(h["expected_income"]) - income,
        "check_vs_sheet": (income == int(h["sheet_actual_income"]) and expense == int(h["sheet_actual_expense"])),
        "evidence": {
            "unpaid": open_items(store, user, half, statuses=OPEN_UNPAID)["id"].tolist(),
            "review": open_items(store, user, half, statuses=UNDER_REVIEW)["id"].tolist(),
        },
    }


def open_items(store: Store, user: str, half: str = CURRENT_HALF, statuses=None, dept: str | None = None) -> pd.DataFrame:
    """아직 지급되지 않은 정산요청·지급예정 목록."""
    check_dept(user, dept)
    statuses = statuses or (OPEN_UNPAID | UNDER_REVIEW)
    c = store.claims.copy()
    c = c[c["status"].isin(statuses) & c["budget_id"].str.contains(half)]
    c = pd.DataFrame({
        "id": c["claim_id"], "kind": "정산요청", "dept": c["dept"], "purpose": c["purpose"],
        "amount": c["approved"].where(c["approved"] > 0, c["requested"]), "status": c["status"],
        "due": c["pay_due"], "budget_id": c["budget_id"], "event_id": c["event_id"], "memo": c["memo"],
    })
    p = store.payments.copy()
    p = p[p["status"].isin(statuses) & p["budget_id"].str.contains(half)]
    p = pd.DataFrame({
        "id": p["pay_id"], "kind": "지급예정", "dept": p["dept"], "purpose": p["purpose"],
        "amount": p["approved"].where(p["approved"] > 0, p["planned"]), "status": p["status"],
        "due": p["pay_due"], "budget_id": p["budget_id"], "event_id": p["event_id"], "memo": p["memo"],
    })
    out = pd.concat([c, p], ignore_index=True)
    out = visible(out, user)
    if dept:
        out = out[out["dept"] == dept]
    out["_k"] = out["due"].replace("", "9999-99-99")
    return out.sort_values(["_k", "id"]).drop(columns="_k").reset_index(drop=True)


# ---------------------------------------------------------------- 결산 타임라인
def closing_timeline(store: Store, user: str) -> dict:
    require_company_view(user)
    fs = fund_status(store, user)
    rows = []
    cal = store.calendar.copy()
    cal["d"] = pd.to_datetime(cal["date"]).dt.date
    for _, e in cal[(cal["d"] > BASE_DATE) & (cal["d"] <= CLOSING_DATE) & (cal["kind"] != "교육 세션")].iterrows():
        rows.append({"date": e["date"], "type": "📅 일정", "item": e["title"], "amount": 0,
                     "ref": e["event_id"] or "", "note": ""})
    for _, o in open_items(store, user).iterrows():
        kind = "💸 지급 예정(승인)" if o["status"] in OPEN_UNPAID else "📝 검토 중 요청"
        rows.append({"date": o["due"] or "날짜 미정", "type": kind, "item": o["purpose"],
                     "amount": -int(o["amount"]), "ref": o["id"], "note": o["memo"]})
    t = store.txns[(store.txns["half"] == CURRENT_HALF) & (store.txns["io"] == "입금")]
    got = t.groupby("category")["amount"].sum()
    for _, r in store.expected_income[store.expected_income["half"] == CURRENT_HALF].iterrows():
        rest = int(r["expected"] - got.get(r["income_category"], 0))
        if rest > 0:
            rows.append({"date": "결산 전 (예정)", "type": "💰 예상 입금", "item": r["income_category"],
                         "amount": rest, "ref": "예산 시트 예상 수입", "note": f"예상 {won(r['expected'])} 중 미입금"})
    df = pd.DataFrame(rows)
    df["_k"] = df["date"].where(df["date"].str.match(r"\d{4}-"), "9999")
    df = df.sort_values(["_k", "type"]).drop(columns="_k").reset_index(drop=True)
    projected = fs["balance"] - fs["approved_unpaid"] - fs["under_review"] + fs["income_to_come"]
    return {"fund": fs, "timeline": df, "projected_closing_balance": projected,
            "formula": f"{fs['balance']:,} − {fs['approved_unpaid']:,} − {fs['under_review']:,} + {fs['income_to_come']:,} = {projected:,}원"}


# ---------------------------------------------------------------- 정합성 점검
def _norm(s: str) -> str:
    s = re.sub(r"\d+\s*~\s*\d+월|\d+월|\d+일|하반기|상반기|정기|반기", "", s)
    return re.sub(r"\s+", " ", s).strip()


def integrity_report(store: Store, user: str) -> pd.DataFrame:
    """규칙 기반 이상 기록 검출 (POL-011 보완 요청의 근거)."""
    blu = _budget_lookup(store)
    issues = []

    def add(rid, kind, detail, fix, sev="⚠️"):
        issues.append({"severity": sev, "id": rid, "type": kind, "detail": detail, "suggestion": fix})

    frames = [
        ("txn_id", "description", "category", "evidence_ref", store.txns[store.txns["io"] == "출금"]),
        ("claim_id", "purpose", "category", "evidence_ref", store.claims),
        ("pay_id", "purpose", "category", "evidence_ref", store.payments),
    ]
    for idc, desc, cat, ev, df in frames:
        for _, r in visible(df, user).iterrows():
            b = blu.get(r["budget_id"])
            if b and r[cat] != b["item"]:
                add(r[idc], "분류 불일치", f"'{r[desc] or '(내용 없음)'}' 기록이 '{r[cat]}'로 분류됨 (예산 {r['budget_id']}의 항목은 '{b['item']}')",
                    f"분류를 '{b['item']}'로 정정")
            if not r[desc].strip():
                add(r[idc], "사용 목적 누락", f"{won(r.get('amount', r.get('planned', 0)))} 기록에 내용이 비어 있음",
                    "담당자에게 사용 목적 보완 요청 (POL-011)")
            if not r[ev].strip():
                add(r[idc], "증빙 누락", f"'{r[desc]}' 기록에 증빙 참조가 없음", "증빙 문서 번호 보완 요청 (POL-011)")

    # 늦은 청구
    for _, r in visible(store.claims, user).iterrows():
        gap = (pd.to_datetime(r["request_date"]) - pd.to_datetime(r["use_date"])).days
        if gap > LATE_CLAIM_DAYS:
            add(r["claim_id"], "늦은 청구", f"사용일 {r['use_date']} → 요청일 {r['request_date']} ({gap}일 경과)",
                f"행사 후 {LATE_CLAIM_DAYS}일 이내 정산 요청 안내")

    # 일정 ID 누락: 같은 업무 ID를 가진 다른 기록의 일정 ID로 추정
    allrec = pd.concat([
        store.payments[["pay_id", "work_id", "event_id", "dept"]].rename(columns={"pay_id": "id"}),
        store.txns[["txn_id", "work_id", "event_id", "dept"]].rename(columns={"txn_id": "id"}),
    ])
    known = allrec[(allrec["work_id"] != "") & (allrec["event_id"] != "")].groupby("work_id")["event_id"].first()
    for _, r in visible(allrec, user).iterrows():
        if r["work_id"] and not r["event_id"] and r["work_id"] in known:
            evt = known[r["work_id"]]
            title = store.calendar.set_index("event_id").get("title", {}).get(evt, "")
            add(r["id"], "일정 ID 누락", f"같은 업무({r['work_id']})의 다른 기록은 {evt}에 연결됨",
                f"일정 ID를 {evt}{f' ({title})' if title else ''}로 보완")

    # 같은 비용, 다른 이름
    names = pd.concat([
        store.txns[store.txns["io"] == "출금"][["txn_id", "description", "budget_id", "dept"]].rename(columns={"txn_id": "id", "description": "name"}),
        store.payments[["pay_id", "purpose", "budget_id", "dept"]].rename(columns={"pay_id": "id", "purpose": "name"}),
        store.claims[["claim_id", "purpose", "budget_id", "dept"]].rename(columns={"claim_id": "id", "purpose": "name"}),
    ])
    names = visible(names, user)
    names["item"] = names["budget_id"].map(lambda x: blu.get(x, {}).get("item", ""))
    names["n"] = names["name"].map(_norm)
    seen = set()
    for item, g in names[names["n"] != ""].groupby("item"):
        uniq = sorted(g["n"].unique())
        for i, a in enumerate(uniq):
            for bname in uniq[i + 1:]:
                ta, tb = set(re.split(r"[\s·]+", a)), set(re.split(r"[\s·]+", bname))
                if (ta < tb or tb < ta) and SequenceMatcher(None, a, bname).ratio() >= 0.75 and (a, bname) not in seen:
                    seen.add((a, bname))
                    cnt = g["n"].value_counts()
                    std, other = (a, bname) if cnt.get(a, 0) >= cnt.get(bname, 0) else (bname, a)
                    ids = ", ".join(g[g["n"] == other]["id"].head(3))
                    add(ids, "같은 비용·다른 이름", f"'{std}' vs '{other}' (항목: {item})",
                        f"표준 명칭 '{std}'로 통일 제안", sev="ℹ️")
    return pd.DataFrame(issues)


# ---------------------------------------------------------------- 장부 입력 도우미 (이헤슬 전용)
KEYWORDS = {
    "API·클라우드비": ["api", "클라우드", "토큰", "사용료"],
    "교육 운영비": ["교재", "실습 준비물", "인쇄", "교육 준비"],
    "행사 운영비": ["대관", "장비 대여", "행사 물품", "소모품", "명찰", "안내물", "현장 운영"],
    "개발 도구비": ["라이선스", "개발 도구", "협업 도구", "테스트 도구", "배포 도구", "자동화 도구"],
    "외부 전문가비": ["자문", "멘토", "강연", "용역", "검토 용역", "전문가"],
    "채용·홍보비": ["채용", "홍보", "광고", "소개 자료"],
    "일반 운영비": ["사무용품", "문서 보관", "문서 관리"],
    "금융 수수료": ["수수료", "이체"],
}


def parse_amount(text: str) -> int | None:
    t = text.replace(",", "")
    m = re.search(r"(\d+(?:\.\d+)?)\s*만\s*(\d+)?\s*천?\s*원?", t)
    if m:
        v = float(m.group(1)) * 10_000
        if m.group(2):
            v += int(m.group(2)) * 1_000
        return int(v)
    m = re.search(r"(\d+)\s*천\s*원", t)
    if m:
        return int(m.group(1)) * 1_000
    m = re.search(r"(\d{4,})\s*원?", t)
    return int(m.group(1)) if m else None


def parse_date(text: str) -> str | None:
    m = re.search(r"(20\d\d)-(\d{1,2})-(\d{1,2})", text)
    if m:
        return f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.search(r"(\d{1,2})\s*[/월]\s*(\d{1,2})", text)
    if m:
        return f"2026-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    return None


def similar_records(store: Store, text: str, k: int = 5) -> pd.DataFrame:
    """과거 유사 기록 검색 (컨텍스트·명칭 표준화 근거)."""
    blu = _budget_lookup(store)
    t = store.txns[store.txns["io"] == "출금"][["txn_id", "date", "description", "budget_id", "amount", "counterparty"]].copy()
    t = t[t["description"] != ""]
    q = _norm(text)
    t["score"] = t["description"].map(lambda d: SequenceMatcher(None, q, _norm(d)).ratio()
                                      + 0.3 * sum(w in text for w in _norm(d).split()) / max(1, len(_norm(d).split())))
    t["item"] = t["budget_id"].map(lambda x: blu.get(x, {}).get("item", ""))
    return t.sort_values("score", ascending=False).head(k).reset_index(drop=True)


def rule_based_budget(store: Store, text: str, half: str, vendor: str | None, sims: pd.DataFrame) -> tuple[str | None, str]:
    b = store.budget[store.budget["half"] == half]
    low = text.lower()
    scores = {}
    for item, kws in KEYWORDS.items():
        s = sum(2 for k in kws if k in low)
        if s:
            scores[item] = s
    # 과거 유사 기록 1위의 항목에 보조 가중치
    if len(sims):
        scores[sims.loc[0, "item"]] = scores.get(sims.loc[0, "item"], 0) + 1
    if not scores:
        return None, "키워드로 항목을 찾지 못했어요."
    item = max(scores, key=scores.get)
    cands = b[b["item"] == item]
    if len(cands) > 1:  # 같은 항목이 여러 부서에 있으면 거래처·키워드로 부서 결정
        dept = None
        if vendor:
            hist = store.txns[store.txns["counterparty"] == vendor]
            if len(hist):
                dept = hist["dept"].mode().iloc[0]
        if not dept:
            dept = "운영·기획부" if any(k in text for k in ["해커톤", "산학", "세미나", "워크숍", "협력"]) else "교육·지식관리부"
        cands = cands[cands["dept"] == dept] if len(cands[cands["dept"] == dept]) else cands
    bid = cands.iloc[0]["budget_id"]
    return bid, f"키워드·과거 유사 기록 기준으로 '{item}' 항목 선택"


def match_event(store: Store, text: str, use_date: str | None, linked_event: str | None) -> tuple[str, str]:
    if linked_event:
        return linked_event, "연결된 기록의 일정 ID"
    cal = store.calendar[store.calendar["event_id"] != ""].copy()
    best, why = "", ""
    for _, e in cal.iterrows():
        title_words = [w for w in re.split(r"[\s·:]+", e["title"]) if len(w) >= 2]
        hit = sum(w in text for w in title_words)
        same_day = use_date == e["date"]
        if hit >= 2 or (hit >= 1 and same_day) or (same_day and e["kind"] == "교육 세션" and "교육" in text):
            best, why = e["event_id"], f"사내 일정 '{e['date']} {e['title']}'과 일치"
            if same_day:
                break
    return best, why


def approval_route(requester: str, amount: int, remaining_after: int) -> tuple[str, str]:
    if requester == "이헤슬":
        return "노헤슬", "POL-006: 재무 담당자 본인 요청은 노헤슬 최종 승인"
    if amount > APPROVAL_LIMIT or remaining_after < 0:
        return "노헤슬", "POL-007: 30만 원 초과 또는 예산 초과는 이헤슬 검토 후 노헤슬 최종 승인"
    return "이헤슬", "POL-008: 예산 내 30만 원 이하는 이헤슬 승인"


def draft_entry(store: Store, user: str, text: str, evidence_ref: str = "", llm_pick: dict | None = None) -> dict:
    """자연어 입력 → 장부 초안 + 검증 결과. llm_pick이 있으면 LLM이 고른 값을 우선 사용."""
    if user != "이헤슬":
        raise PermissionDenied("장부 입력은 회계 기록 관리 권한(POL-002)이 있는 이헤슬만 할 수 있어요.")
    amount = (llm_pick or {}).get("amount") or parse_amount(text)
    use_date = (llm_pick or {}).get("date") or parse_date(text)
    vendor_m = re.search(r"(공급사-\d+|고객사-\d+)", text)
    vendor = (llm_pick or {}).get("vendor") or (vendor_m.group(1) if vendor_m else None)
    half = CURRENT_HALF
    sims = similar_records(store, text)

    blu = _budget_lookup(store)
    method = "규칙 기반"
    if llm_pick and llm_pick.get("budget_id") in blu:
        bid, why = llm_pick["budget_id"], llm_pick.get("reason", "LLM 선택")
        method = "LLM"
    else:
        bid, why = rule_based_budget(store, text, half, vendor, sims)
    b = blu.get(bid, {})

    # 열린 지급예정·정산과 연결 (같은 예산 + 같은 금액)
    link = None
    opens = open_items(store, "이헤슬")
    if bid and amount:
        m = opens[(opens["budget_id"] == bid) & (opens["amount"] == amount)]
        if len(m):
            link = m.iloc[0].to_dict()

    event_id, event_why = match_event(store, text, use_date, (link or {}).get("event_id") or None)

    # 검증
    checks = []
    def chk(ok, label, detail):
        checks.append({"ok": ok, "check": label, "detail": detail})

    chk(bool(bid), "예산 ID", f"{bid} ({b.get('dept','')} / {b.get('item','')})" if bid else "예산 항목을 정하지 못함 → 직접 선택 필요")
    chk(bool(amount), "금액", won(amount) if amount else "금액을 찾지 못함")
    purpose = re.sub(r"\s*,?\s*(공급사-\d+|고객사-\d+|\d[\d,.]*\s*만(\s*\d+\s*천)?\s*원?|\d[\d,]*\s*천\s*원|\d[\d,]{3,}\s*원?|\d{1,2}/\d{1,2}.*$)", "", text).strip(" ,")
    chk(bool(purpose), "사용 목적", purpose or "사용 목적이 비어 있음 (POL-005)")
    evidence = evidence_ref or (f"DOC-{link['id']}" if link else "")
    chk(bool(evidence), "증빙 참조", evidence or "증빙 참조를 입력해 주세요 (POL-005, POL-011)")
    needs_event = any(k in text for k in ["행사", "해커톤", "발표회", "산학", "채용"])
    chk(bool(event_id) or not needs_event, "관련 일정 ID",
        f"{event_id} — {event_why}" if event_id else ("행사 관련 지출인데 일정을 찾지 못함 → 직접 입력" if needs_event else "해당 없음"))

    if bid:
        bs = budget_status(store, "이헤슬", half).set_index("budget_id").loc[bid]
        already = link is not None and link["status"] in OPEN_UNPAID
        remaining_after = int(bs["remaining"]) if already else int(bs["remaining"]) - int(amount or 0)
        chk(remaining_after >= 0, "예산 잔여 (POL-012)",
            f"편성 {won(bs['allocated'])} − 집행 {won(bs['spent'])} − 승인 미지급 {won(bs['approved_unpaid'])} = 잔여 {won(bs['remaining'])}"
            + (" · 이미 미지급액에 포함된 금액이라 잔여 변동 없음" if already else f" → 이번 지출 후 {won(remaining_after)}"))
        requester = b.get("owner", "이헤슬")  # 예산 담당자 = 요청자
        need, rule = approval_route(requester, int(amount or 0), remaining_after)
        approved_by = ""
        if link:
            src = store.payments if link["kind"] == "지급예정" else store.claims
            col = "pay_id" if link["kind"] == "지급예정" else "claim_id"
            row = src[src[col] == link["id"]].iloc[0]
            approved_by = f"{row['approver']} {row['approved_date']}".strip()
        chk(bool(approved_by) and approved_by.startswith(need), "승인 경로",
            f"필요 승인자: {need} ({rule})" + (f" · 승인 기록: {approved_by} ✓" if approved_by else " · 승인 기록 없음 → 승인 요청 필요"))
    if use_date and link is None:
        pass

    notes = []
    if link:
        src_cat = (store.payments if link["kind"] == "지급예정" else store.claims)
        col = "pay_id" if link["kind"] == "지급예정" else "claim_id"
        orig = src_cat[src_cat[col] == link["id"]].iloc[0]["category"]
        if orig != b.get("item"):
            notes.append(f"연결된 {link['kind']} 기록({link['id']})은 '{orig}'로 분류돼 있었어요. 예산 기준으로 '{b.get('item')}'로 기록합니다.")
        if link.get("memo"):
            notes.append(f"지급 조건: {link['memo']}")
    std_name = sims.loc[0, "description"] if len(sims) and sims.loc[0, "score"] > 0.75 else None
    if std_name and _norm(std_name) != _norm(purpose):
        notes.append(f"과거 기록 표준 명칭 '{std_name}' 사용을 권장해요.")

    draft = {
        "date": use_date or str(BASE_DATE), "half": half, "io": "출금", "amount": amount,
        "budget_id": bid, "category": b.get("item"),  # ← 분류는 예산 ID에서 파생
        "dept": b.get("dept"), "owner": b.get("owner"), "description": purpose,
        "counterparty": vendor or "", "event_id": event_id,
        "source_type": "직접 지급" if (link or {}).get("kind") == "지급예정" else ("정산" if link else ""),
        "source_id": (link or {}).get("id", ""), "evidence_ref": evidence,
    }
    return {"draft": draft, "checks": checks, "notes": notes, "link": link, "similar": sims,
            "method": method, "why": why, "can_save": all(c["ok"] for c in checks)}


def save_entry(store: Store, draft: dict) -> str:
    """사본에 저장 (원본 CSV는 수정하지 않음)."""
    n = len(store.new_entries) + 1
    rec = dict(draft, txn_id=f"NEW-{CURRENT_HALF}-{n:03d}")
    store.new_entries.append(rec)
    out = DATA_DIR.parent / "output"
    out.mkdir(exist_ok=True)
    pd.DataFrame(store.new_entries).to_csv(out / "new_transactions.csv", index=False, encoding="utf-8-sig")
    return rec["txn_id"]


# ---------------------------------------------------------------- 조회 도구 (Agent가 호출)
def tool_spec():
    return [
        {"type": "function", "function": {"name": "get_budget_status", "description": "부서별·예산 ID별 편성액, 집행액, 승인 미지급액, 검토 중 요청액, 잔여 예산 조회. 반기 비교는 반기마다 한 번씩 호출",
            "parameters": {"type": "object", "properties": {"dept": {"type": "string", "enum": DEPTS, "description": "부서. 생략하면 볼 수 있는 전체"},
                                                            "half": {"type": "string", "enum": HALVES, "description": f"반기. 생략하면 이번 반기({CURRENT_HALF})"}}}}},
        {"type": "function", "function": {"name": "get_open_items", "description": "아직 지급되지 않은 정산요청·지급예정(승인 미지급, 검토 중) 목록. '앞으로 나갈 돈', '처리 안 된 요청'",
            "parameters": {"type": "object", "properties": {"dept": {"type": "string", "enum": DEPTS}}}}},
        {"type": "function", "function": {"name": "get_fund_status", "description": "회사 전체 이번 반기 자금 현황: 잔액, 승인 미지급액, 지급 반영 잔액, 검토 중 요청액, 남은 예상 입금",
            "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "get_closing_timeline", "description": "12/30 결산까지 날짜별 돈 흐름과 결산 예상 잔액",
            "parameters": {"type": "object", "properties": {}}}},
    ]


def run_tool(store: Store, user: str, name: str, args: dict):
    dept = args.get("dept") or None
    if name == "get_budget_status":
        half = args.get("half") or CURRENT_HALF
        if half not in HALVES:
            raise ValueError(f"반기 '{half}'는 없어요. 가능한 반기: {', '.join(HALVES)}")
        return budget_status(store, user, half=half, dept=dept)
    if name == "get_open_items":
        return open_items(store, user, dept=dept)
    if name == "get_fund_status":
        return fund_status(store, user)
    if name == "get_closing_timeline":
        return closing_timeline(store, user)
    raise ValueError(name)


def route_question_rules(user: str, q: str) -> tuple[str, dict]:
    """LLM이 없을 때의 질문 라우터."""
    dept = None
    for d, kws in {"교육·지식관리부": ["교육", "지식"], "운영·기획부": ["운영", "기획"], "재무·회계부": ["재무", "회계부"]}.items():
        if any(k in q for k in kws) and not ("교육 운영비" in q):
            dept = d
    if any(k in q for k in ["우리 부서", "우리부서", "내 부서"]):
        dept = scope_of(user)
    if any(k in q for k in ["결산", "타임라인", "12/30", "12월 30"]):
        return "get_closing_timeline", {}
    if any(k in q for k in ["나갈 돈", "미지급", "처리 안", "대기", "검토 중", "지급 예정"]) and "예산" not in q:
        return "get_open_items", {"dept": dept}
    if any(k in q for k in ["전체", "회사", "자금", "현금"]) and "예산" not in q:
        return "get_fund_status", {}
    return "get_budget_status", {"dept": dept}
