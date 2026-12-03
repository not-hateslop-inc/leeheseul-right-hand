"""이헤슬비서 — Streamlit 앱.  실행: streamlit run app.py"""
import pandas as pd
import streamlit as st

import core
import llm

st.set_page_config(page_title="이헤슬비서", page_icon="🦾", layout="wide")


@st.cache_resource
def get_store():
    return core.load_store()


store = get_store()
AI_ON = llm.available()

COLS = {
    "budget_id": "예산 ID", "dept": "부서", "item": "지출 항목", "allocated": "편성액", "spent": "집행액",
    "approved_unpaid": "승인 미지급", "under_review": "검토 중", "remaining": "잔여",
    "id": "기록 ID", "kind": "구분", "purpose": "내용", "amount": "금액", "status": "상태", "due": "지급 예정일",
    "event_id": "일정 ID", "memo": "메모", "date": "날짜", "type": "유형", "ref": "근거", "note": "비고",
    "severity": "", "detail": "내용", "suggestion": "제안",
}
MONEY = ["allocated", "spent", "approved_unpaid", "under_review", "remaining", "amount"]


def show_df(df: pd.DataFrame):
    d = df.copy()
    for c in MONEY:
        if c in d:
            d[c] = d[c].map(lambda v: f"{int(v):,}" if v != 0 else "-")
    st.dataframe(d.rename(columns=COLS), hide_index=True, use_container_width=True)


# ------------------------------------------------------------------ 사이드바
with st.sidebar:
    st.title("🦾 이헤슬비서")
    st.caption("실수를 막고 접근 권한을 관리하는 회계 AI 비서")
    user = st.selectbox("사용자", list(core.USERS), index=1,
                        format_func=lambda u: f"{u} · {core.USERS[u]['role']}")
    if st.session_state.get("authed") != user:  # 사용자를 바꾸면 다시 로그인
        with st.form("login"):
            pw = st.text_input("비밀번호", type="password")
            if st.form_submit_button("로그인", type="primary"):
                if core.check_password(user, pw):
                    st.session_state["authed"] = user
                    st.rerun()
                st.error("비밀번호가 틀렸어요.")
        st.stop()
    if st.button("로그아웃"):
        st.session_state.pop("authed")
        st.rerun()
    u = core.USERS[user]
    st.info(f"**권한** {u['rule']}\n\n" + ("전체 부서 조회" if u["scope"] is None else f"{u['scope']} 기록만 조회"))
    st.write(f"🤖 AI 모드: **{'LLM (' + llm.MODEL + ')' if AI_ON else '규칙 기반'}**")
    if not AI_ON:
        st.caption("OPENAI_API_KEY를 설정하면 LLM Agent가 켜져요.")
    st.caption(f"데이터 기준일 {core.BASE_DATE} · 결산일 {core.CLOSING_DATE}")

company = u["scope"] is None
tabs = ["💬 조회"] + (["✍️ 장부 입력"] if user == "이헤슬" else []) + (["📅 결산 타임라인", "🔍 정합성 점검"] if company else [])
T = dict(zip(tabs, st.tabs(tabs)))


# ------------------------------------------------------------------ 조회 결과 렌더링
def render(name, res):
    if isinstance(res, Exception):  # 권한 거절(🔒) 또는 잘못된 인자
        st.error(f"{'🔒 ' if isinstance(res, core.PermissionDenied) else ''}{res}")
        return
    if name == "get_budget_status":
        show_df(res)
        tot = res[["allocated", "spent", "approved_unpaid", "under_review", "remaining"]].sum()
        st.caption(f"합계 · 편성 {core.won(tot.allocated)} · 집행 {core.won(tot.spent)} · 승인 미지급 {core.won(tot.approved_unpaid)} "
                   f"· 검토 중 {core.won(tot.under_review)} · **잔여 {core.won(tot.remaining)}**")
    elif name == "get_open_items":
        show_df(res[["id", "kind", "dept", "purpose", "amount", "status", "due", "event_id", "memo"]]) if len(res) else st.write("미처리 건이 없어요.")
    elif name == "get_fund_status":
        c = st.columns(4)
        c[0].metric("잔액", core.won(res["balance"]))
        c[1].metric("승인 미지급", core.won(res["approved_unpaid"]))
        c[2].metric("지급 반영 잔액", core.won(res["balance_after_unpaid"]))
        c[3].metric("검토 중 요청", core.won(res["under_review"]))
        st.caption(f"기초 {core.won(res['opening_balance'])} + 실제 수입 {core.won(res['actual_income'])} − 실제 지출 {core.won(res['actual_expense'])} "
                   f"· 남은 예상 입금 {core.won(res['income_to_come'])} · 시트 값 검산 {'✅ 일치' if res['check_vs_sheet'] else '❌ 불일치'}")
        st.caption("근거: " + ", ".join(res["evidence"]["unpaid"] + res["evidence"]["review"]))
    elif name == "get_closing_timeline":
        render_timeline(res)


def render_timeline(tl):
    st.metric("12/30 결산 예상 잔액", core.won(tl["projected_closing_balance"]))
    st.caption("잔액 − 승인 미지급 − 검토 중 요청 + 남은 예상 입금 = " + tl["formula"])
    show_df(tl["timeline"])


def rule_summary(name, res) -> str:
    if isinstance(res, Exception):
        return ""
    if name == "get_budget_status":
        r = res.sort_values("remaining")
        ids = ", ".join(res["budget_id"])
        return (f"조회 가능한 예산 {len(res)}개 항목의 잔여 예산은 총 {core.won(res['remaining'].sum())}이에요. "
                f"승인됐지만 아직 안 나간 돈 {core.won(res['approved_unpaid'].sum())}, 검토 중 요청 {core.won(res['under_review'].sum())}이 있어요. "
                f"잔여가 가장 적은 항목은 {r.iloc[0]['item']}({r.iloc[0]['budget_id']}, {core.won(r.iloc[0]['remaining'])})예요.\n\n근거: {ids}")
    if name == "get_open_items":
        return (f"아직 지급되지 않은 건은 {len(res)}건, 합계 {core.won(res['amount'].sum())}이에요.\n\n근거: {', '.join(res['id'])}")
    if name == "get_fund_status":
        return (f"이번 반기 잔액은 {core.won(res['balance'])}이고, 승인 미지급 {core.won(res['approved_unpaid'])}을 빼면 "
                f"{core.won(res['balance_after_unpaid'])}이에요.")
    if name == "get_closing_timeline":
        return f"검토 중 요청까지 모두 승인되고 예상 입금이 모두 들어오면 12/30 결산 잔액은 {core.won(res['projected_closing_balance'])}이에요."
    return ""


# ------------------------------------------------------------------ 💬 조회
with T["💬 조회"]:
    st.subheader("자연어 조회")
    examples = ["우리 부서 이번 반기 남은 예산이랑 앞으로 나갈 돈 알려줘", "운영·기획부 외부전문가비는 얼마 썼어?",
                "아직 처리 안 된 정산 요청 뭐 있어?", "12/30 결산 때 잔액이 얼마나 될까?"]
    ex = st.pills("예시 질문", examples, key="ex") if hasattr(st, "pills") else None
    q = st.chat_input("질문을 입력하세요") or ex
    if q:
        with st.chat_message("user"):
            st.write(q)
        with st.chat_message("assistant"):
            out = None
            if AI_ON:
                try:
                    with st.spinner("도구를 고르는 중…"):
                        out = llm.answer(store, user, q)
                except Exception as e:  # 모델 이름·설정 오류, 네트워크 오류 → 규칙 기반으로 답
                    st.warning(f"LLM 호출에 실패해 규칙 기반으로 답해요. ({type(e).__name__}: {str(e)[:150]})")
            if out:
                st.write(out["text"])
                for (name, args), (_, res) in zip(out["calls"], out["results"]):
                    with st.expander(f"🔧 {name}({args})", expanded=True):
                        render(name, res)
            else:
                name, args = core.route_question_rules(user, q)
                try:
                    res = core.run_tool(store, user, name, args)
                except core.PermissionDenied as e:
                    res = e
                s = rule_summary(name, res)
                if s:
                    st.write(s)
                with st.expander(f"🔧 {name}({ {k: v for k, v in args.items() if v} })", expanded=True):
                    render(name, res)

# ------------------------------------------------------------------ ✍️ 장부 입력 (이헤슬)
if "✍️ 장부 입력" in T:
    with T["✍️ 장부 입력"]:
        st.subheader("장부 입력 도우미")
        st.caption("AI는 **예산 ID만** 고르고, 분류는 예산에서 자동으로 가져와요. 검증을 통과하고 확인을 눌러야 저장돼요. (원본 대신 output/ 사본에 저장)")
        text = st.text_input("거래 내용", "산학협력 자문 완료금 120만 원, 공급사-010, 11/27 결과물 받고 지급")
        ev = st.text_input("증빙 참조 (연결 기록이 있으면 자동)", "")
        if st.button("초안 만들기", type="primary") or st.session_state.get("draft_text") == text:
            st.session_state["draft_text"] = text
            pick = llm.pick_for_entry(store, text) if AI_ON else None
            d = core.draft_entry(store, user, text, ev, pick)
            dr = d["draft"]
            st.markdown(f"**선택 방식:** {d['method']} — {d['why']}")
            c = st.columns(3)
            c[0].metric("예산 ID", dr["budget_id"] or "-")
            c[1].metric("분류 (예산에서 자동)", dr["category"] or "-")
            c[2].metric("금액", core.won(dr["amount"]))
            st.write(f"부서 **{dr['dept']}** · 거래처 **{dr['counterparty'] or '-'}** · 일정 **{dr['event_id'] or '-'}** "
                     f"· 연결 기록 **{dr['source_id'] or '-'}** · 증빙 **{dr['evidence_ref'] or '-'}**")
            st.markdown("#### 검증")
            for ch in d["checks"]:
                (st.success if ch["ok"] else st.error)(f"{'✓' if ch['ok'] else '✗'} **{ch['check']}** — {ch['detail']}")
            for n in d["notes"]:
                st.warning(n)
            with st.expander("참고한 과거 유사 기록 (RAG)"):
                show_df(d["similar"][["txn_id", "date", "description", "item", "budget_id", "amount"]])
            if st.button("✅ 확인하고 저장", disabled=not d["can_save"]):
                new_id = core.save_entry(store, dr)
                st.success(f"{new_id}로 사본에 저장했어요 (output/new_transactions.csv). 연결 기록: {dr['source_id'] or '없음'}")
            if not d["can_save"]:
                st.caption("✗ 항목을 보완해야 저장할 수 있어요.")
        if store.new_entries:
            st.markdown("#### 이번 세션에 저장한 기록")
            st.dataframe(pd.DataFrame(store.new_entries), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ 📅 결산 타임라인
if "📅 결산 타임라인" in T:
    with T["📅 결산 타임라인"]:
        st.subheader("12/30 결산까지 돈 흐름")
        tl = core.closing_timeline(store, user)
        render("get_fund_status", tl["fund"])
        st.divider()
        render_timeline(tl)
        st.caption("📅 일정은 '헤이트슬롭 사내 일정' 캘린더, 금액은 정산요청·지급예정·예산 시트에서 코드로 계산했어요.")

# ------------------------------------------------------------------ 🔍 정합성 점검
if "🔍 정합성 점검" in T:
    with T["🔍 정합성 점검"]:
        st.subheader("기존 장부 정합성 점검")
        rep = core.integrity_report(store, user)
        c = st.columns(4)
        for i, k in enumerate(["분류 불일치", "사용 목적 누락", "증빙 누락", "일정 ID 누락"]):
            c[i].metric(k, int((rep["type"] == k).sum()))
        show_df(rep)
        st.caption("분류 불일치는 예산 ID의 항목과 비교해 찾아요. 입력 도우미가 같은 규칙으로 새 기록의 실수를 막아요.")
