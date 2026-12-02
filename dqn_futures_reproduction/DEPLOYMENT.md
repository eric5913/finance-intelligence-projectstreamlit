# Streamlit 배포 안내

## 1. 로컬에서 먼저 실행

프로젝트 루트(`app.py`, `inference.py`, `requirements.txt`가 있는 폴더)에서:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

브라우저에서 Streamlit이 출력하는 로컬 주소(보통 `http://localhost:8501`)를 엽니다.
왼쪽에서 `real` 실험 설정을 선택하고 `dqn_seed0`, `ddqn_seed0`를 선택한 뒤
**Inference 실행**을 누릅니다. 실제 체크포인트를 읽어 추론하며, 학습은 다시 하지 않습니다.

## 2. GitHub에 업로드

1. GitHub에서 새 repository를 만듭니다.
2. ZIP을 풀었을 때 나오는 `dqn_futures_reproduction` 폴더 안의 **파일과 폴더 전체**를 repository 루트에 업로드합니다.
3. 특히 `app.py`, `inference.py`, `agent.py`, `networks.py`, `config.py`, `data/`,
   `results/real/*.pt`, `reference_report.html`, `requirements.txt`가 빠지지 않았는지 확인합니다.
4. `.pt` 가중치와 데이터 파일은 반드시 함께 올려야 합니다. HTML만 올리면 실제 추론은 실행되지 않습니다.

## 3. Streamlit Community Cloud 배포

1. https://share.streamlit.io/ 에서 GitHub 계정으로 로그인합니다.
2. **Create app**을 누릅니다.
3. 방금 올린 repository와 branch(`main`), Main file path(`app.py`)를 선택합니다.
4. Advanced settings에서 Python 3.12를 선택할 수 있으면 선택하고 Deploy 합니다.
5. 앱이 뜨면 왼쪽의 **Inference 실행** 버튼을 눌러 실제 추론을 확인합니다.

## 4. 실행 구조

- Streamlit 화면은 `app.py`가 담당합니다.
- 버튼을 누르면 `app.py`가 원본 `inference.py`를 별도 프로세스로 실행합니다.
- `inference.py`가 `results/<tag>/*.pt`를 CPU로 로드하고 데이터 전처리 후 테스트 계약 26–32를 평가합니다.
- 결과 CSV와 HTML 보고서를 만들고, Streamlit이 성과표·상세 보고서를 표시합니다.
- 기본 선택은 `real` 설정의 `dqn_seed0`, `ddqn_seed0`입니다. 여러 seed를 선택하면 해당 seed의 결과를 평균해 표시합니다.

## 주의

- 원 논문의 이란 금화 선물 데이터는 비공개이므로 이 프로젝트는 XAU/USD 30분 봉 대체 데이터를 사용합니다.
- Streamlit Community Cloud의 CPU 자원에 따라 추론에 수십 초 이상 걸릴 수 있습니다.
- 가중치·데이터가 빠졌거나 파일 경로를 바꾸면 앱이 동작하지 않습니다.
- 웹앱은 백테스트/추론 시연용이며 실거래 주문 기능이 없습니다.
