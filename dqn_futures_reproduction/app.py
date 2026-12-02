from __future__ import annotations

import html
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REFERENCE_HTML = ROOT / "reference_report.html"

st.set_page_config(
    page_title="GRU-DQN / DDQN Inference",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Compact styling; the inference itself always runs in inference.py.
st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
    .hero {padding: 1.25rem 1.5rem; border-radius: 14px;
           background: linear-gradient(120deg,#10234f,#244d83); color: white; margin-bottom: 1rem;}
    .hero h1 {font-size: 1.75rem; margin: 0 0 .35rem 0;}
    .hero p {margin: 0; opacity: .88;}
    div[data-testid="stMetric"] {border: 1px solid rgba(128,128,128,.25);
        padding: .8rem; border-radius: 10px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>GRU-DQN / DDQN 금 선물 트레이딩</h1>
      <p>저장된 모델 가중치를 불러와 테스트 구간(계약 26–32)에 대해 실제 Inference를 실행합니다.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.caption(
    "Massahi & Mahootchi (2024) 재현 프로젝트 · XAU/USD 30분 봉 대체 데이터 · "
    "학습은 실행하지 않고 저장된 가중치로 추론합니다."
)

def available_tags() -> list[str]:
    if not RESULTS.exists():
        return []
    tags = []
    for d in sorted(RESULTS.iterdir()):
        if d.is_dir() and list(d.glob("*_seed*.pt")):
            tags.append(d.name)
    return tags

def available_runs(tag: str) -> list[str]:
    folder = RESULTS / tag
    return sorted(p.stem for p in folder.glob("*_seed*.pt"))

def run_inference(tag: str, runs: list[str] | None) -> tuple[int, str, str, Path]:
    """Run the project's original inference.py in a separate process."""
    safe_tag = re.fullmatch(r"[A-Za-z0-9_-]+", tag)
    if not safe_tag:
        raise ValueError("잘못된 결과 폴더 이름입니다.")
    out_path = RESULTS / tag / "streamlit_inference_report.html"
    cmd = [
        sys.executable,
        str(ROOT / "inference.py"),
        "--tag", tag,
        "--out", str(out_path),
        "--threads", "1",
    ]
    if runs:
        # Names originate from the actual checkpoint filenames in this folder.
        cmd.extend(["--runs", *runs])

    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
        check=False,
    )
    return proc.returncode, proc.stdout, proc.stderr, out_path

def show_html(path: Path, height: int = 1100):
    if not path.exists():
        st.warning("아직 생성된 HTML 보고서가 없습니다. 먼저 Inference를 실행해 주세요.")
        return
    content = path.read_text(encoding="utf-8")
    components.html(content, height=height, scrolling=True)

def show_metrics(tag: str):
    csv_path = RESULTS / tag / "inference_table5.csv"
    if not csv_path.exists():
        return
    try:
        table = pd.read_csv(csv_path, header=[0, 1], index_col=0)
        if "Average" not in table.index:
            return
        avg = table.loc["Average"]
        algo_cols = [c for c in avg.index if c[0] in ("DQN", "DDQN")]
        if not algo_cols:
            st.info("선택한 실행에서 DQN/DDQN 결과가 생성되지 않았습니다.")
            return
        st.subheader("테스트 7개 계약 평균 성과")
        cols = st.columns(len(algo_cols) // 3 or 1)
        # One metric card per algorithm; AR / MDD / AS are the source metrics.
        algorithms = list(dict.fromkeys(c[0] for c in algo_cols))
        for i, algo in enumerate(algorithms):
            vals = avg[algo]
            with st.container(border=True):
                st.markdown(f"**{algo}**")
                c1, c2, c3 = st.columns(3)
                c1.metric("AR · 연율 수익", f"{vals['AR']:.2%}")
                c2.metric("MDD · 최대낙폭", f"{vals['MDD']:.2%}")
                c3.metric("AS · Sortino", f"{vals['AS']:.3f}")
        st.caption(
            "AR은 연율화 수익률, MDD는 최대낙폭, AS는 연율 Sortino입니다. "
            "짧은 계약 구간의 연율화 수치이므로 AR 해석에는 주의가 필요합니다."
        )
        st.dataframe(table, use_container_width=True)
    except Exception as exc:
        st.warning(f"결과 CSV를 읽는 중 문제가 발생했습니다: {exc}")

with st.sidebar:
    st.header("Inference 설정")
    tags = available_tags()
    if not tags:
        st.error("results 폴더에서 체크포인트(.pt)를 찾지 못했습니다.")
        st.stop()
    default_tag = "real" if "real" in tags else tags[0]
    tag = st.selectbox("실험 설정", tags, index=tags.index(default_tag))
    run_options = available_runs(tag)
    default_runs = [x for x in ("dqn_seed0", "ddqn_seed0") if x in run_options]
    selected_runs = st.multiselect(
        "실행할 가중치",
        options=run_options,
        default=default_runs or run_options,
        help="DQN과 DDQN을 각각 선택할 수 있습니다. 모두 선택하면 해당 폴더의 모든 seed를 실행합니다.",
    )
    st.caption(f"체크포인트 {len(run_options)}개 · 선택 {len(selected_runs)}개")
    run_button = st.button(
        "▶ Inference 실행",
        type="primary",
        use_container_width=True,
        disabled=(len(selected_runs) == 0),
    )
    st.divider()
    st.markdown("**실행 흐름**")
    st.markdown("1. 가중치 `.pt` 로드\n2. XAU/USD 데이터 전처리\n3. 테스트 계약 26–32 추론\n4. AR / MDD / Sortino 및 행동 분석")

if run_button:
    try:
        with st.spinner("모델 가중치를 불러와 실제 추론 중입니다. 실행 시간은 선택한 모델 수에 따라 달라집니다..."):
            code, stdout, stderr, report_path = run_inference(tag, selected_runs)
        st.session_state["last_run_tag"] = tag
        st.session_state["last_run_names"] = selected_runs
        st.session_state["last_run_stdout"] = stdout
        st.session_state["last_run_stderr"] = stderr
        st.session_state["last_run_code"] = code
        st.session_state["last_report_path"] = str(report_path)
        if code == 0 and report_path.exists():
            st.success("Inference가 정상적으로 완료되었습니다.")
        else:
            st.error("Inference 실행에 실패했습니다. 아래 로그를 확인해 주세요.")
    except subprocess.TimeoutExpired:
        st.error("실행 제한 시간(30분)을 초과했습니다. 선택한 seed 수를 줄여 다시 실행해 주세요.")
    except Exception as exc:
        st.exception(exc)

last_tag = st.session_state.get("last_run_tag")
if last_tag:
    st.markdown(f"**최근 실행:** `{last_tag}` · {', '.join(st.session_state.get('last_run_names', []))}")
    code = st.session_state.get("last_run_code", 1)
    with st.expander("Inference 실행 로그", expanded=(code != 0)):
        st.code(st.session_state.get("last_run_stdout", "") or "(stdout 없음)")
        if st.session_state.get("last_run_stderr"):
            st.code(st.session_state["last_run_stderr"])
    if code == 0:
        show_metrics(last_tag)
        st.subheader("실행 결과 상세 보고서")
        show_html(Path(st.session_state.get("last_report_path", "")), height=1200)
else:
    st.info("왼쪽에서 모델 가중치를 선택한 뒤 **Inference 실행**을 눌러 주세요.")
    # Show the original, user-provided report as context before the first live run.
    if REFERENCE_HTML.exists():
        with st.expander("기존 분석·재현 보고서 보기", expanded=False):
            show_html(REFERENCE_HTML, height=1000)

st.divider()
tab1, tab2 = st.tabs(["프로젝트 설명", "기존 HTML 보고서"])
with tab1:
    st.markdown(
        """
        ### 모델 및 데이터
        - **모델:** GRU 기반 Multi-agent DQN / Double-DQN
        - **입력:** OHLCV 및 호가 기반 9개 시장 피처 + 포지션·재고 상태
        - **데이터:** XAU/USD 30분 봉 대체 데이터
        - **평가:** 학습에 사용하지 않은 계약 26–32
        - **실행:** 저장된 `.pt` 체크포인트를 CPU에 로드하고 greedy policy로 평가

        ### 유의사항
        이 프로젝트의 원 논문 데이터(이란 금화 선물)는 비공개이므로 XAU/USD 데이터로 대체한 재현입니다.
        웹에서 실행되는 결과는 실거래 주문이 아니며, 투자 권유가 아닙니다.
        """
    )
with tab2:
    if REFERENCE_HTML.exists():
        show_html(REFERENCE_HTML, height=1200)
    else:
        st.warning("reference_report.html 파일이 프로젝트 폴더에 없습니다.")
