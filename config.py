"""
config.py - 홀딩 기간 / 목표 수익률 설정
(신호 가중치는 XGBoost 모델로 대체됨 → models/ 참고)
"""

# 고정 홀딩 기간 (레이블 → 거래일 수)
# 일수는 모두 '거래일' 기준 (OptionsAnalyzer의 T=days/252, train.py의 shift(-days)와 일치)
HOLDING_PERIODS = {
    'short': 20,    # 단기: 약 1개월
    'long':  100,   # 장기: 약 5개월
}

# 기간별 고정 목표 수익률 (%) — 모델 라벨 정의에도 사용
TARGET_RETURNS = {
    'short': 5.0,
    'long':  13.0,
}

PERIOD_NAMES = {
    'short': '단기',
    'long':  '장기',
}

DEFAULT_PERIOD = 'short'

# ── 빠른 목표 도달 종목 찾기 (train_fast.py / scan_fast.py) ──────────────
# 진입 = t일 종가. t+1일부터 장중 고가가 목표가에 닿으면 도달, 장중 저가가 손절가에 닿으면 실패.
# 같은 날 둘 다 닿으면 일봉으로는 순서를 알 수 없으므로 손절(실패)로 처리.
FAST_TARGETS = [4.0, 8.0, 10.0]      # 목표 수익률 (%)
FAST_HORIZONS = [5, 10, 20, 40]      # 관찰 구간 (거래일). 마지막 값이 최대 관찰 기간
FAST_STOP_RATIO = 1.0                # 손절 폭 = 목표 폭 × 이 값 (1.0 → +8% 목표면 −8% 손절)


def period_label_to_days(label: str) -> int:
    """'short' → 20, 'long' → 100 (거래일)"""
    return HOLDING_PERIODS.get(label, HOLDING_PERIODS[DEFAULT_PERIOD])


def target_return_for(label: str) -> float:
    """기간 레이블별 고정 목표 수익률(%)"""
    return TARGET_RETURNS.get(label, TARGET_RETURNS[DEFAULT_PERIOD])
