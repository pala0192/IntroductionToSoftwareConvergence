"""
scan_fast.py - '빠른 목표 도달' 종목 순위 배치 계산 → rankings/fast_targets.json

사용 (장 마감 16:00 이후 하루 한 번):
    python scan_fast.py
    python scan_fast.py --workers 8

- 대상: universe_train.json 의 현재 편입 종목 (KOSPI200 + KOSDAQ150 근사)
- 최근 3년 일봉 수집 → 지표·피처 → train_fast.py 모델로 관찰 구간별 '목표 먼저 도달' 확률
- 순위: 기대 도달일 E[min(T, 최대 구간)] 오름차순 (손절·미도달은 최대 구간 일수로 계산)
- 서버(/api/fast-targets)는 이 파일만 읽음. Vercel 은 data/ 를 배포하지 않으므로 rankings/ 에 저장
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import pandas as pd

from data_loader import MarketDataLoader
from indicators import IndicatorEngine
from ml_model import (MARKET_TICKER, FastTargetStore, build_features, expected_days,
                      load_train_universe, load_universe)

TRAIN_UNIVERSE = 'universe_train.json'
OUT_DIR = 'rankings'
OUT_FILE = os.path.join(OUT_DIR, 'fast_targets.json')
RETRIES = 2


def current_members(universe: dict) -> dict:
    """편입 구간이 유니버스 기준일(가장 늦은 구간 끝)까지 이어지는 종목. member 없음 = 전 기간 편입"""
    last_end = lambda v: max(b for _, b in v['member']) if v.get('member') else None
    ends = [e for e in map(last_end, universe.values()) if e]
    latest = max(ends) if ends else None
    return {t: v for t, v in universe.items() if last_end(v) is None or last_end(v) == latest}


def fetch(ticker: str):
    for i in range(RETRIES + 1):
        try:
            return ticker, MarketDataLoader(ticker).fetch_data(period='3y', use_cache=False), None
        except Exception as e:
            err = str(e)
            time.sleep(1 + i)
    return ticker, None, err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    store = FastTargetStore()
    if not store.available:
        raise SystemExit("모델 없음 → python train_fast.py --snapshot v2-wide 먼저 실행")
    meta = store.meta
    horizons = meta['horizons']

    universe, _ = load_train_universe(TRAIN_UNIVERSE)
    universe = current_members(universe)
    serving = load_universe()
    print(f"⚡ 스캔 대상 {len(universe)}종목 · 목표 {meta['targets']} · 구간 {horizons}")

    market = MarketDataLoader(MARKET_TICKER).fetch_data(period='3y', use_cache=False)

    t0 = time.time()
    raw, skipped = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, (t, df, err) in enumerate(ex.map(fetch, universe), 1):
            if df is None:
                skipped[t] = f'fetch_failed: {err}'
            else:
                raw[t] = df
            if i % 50 == 0:
                print(f"  수집 {i}/{len(universe)} ({time.time() - t0:.0f}s)")

    # 거래정지 등으로 마지막 봉이 다른 종목보다 오래된 종목 제외
    as_of = Counter(df.index[-1] for df in raw.values()).most_common(1)[0][0]
    rows, X = [], []
    for t, df in raw.items():
        if df.index[-1] != as_of:
            skipped[t] = f'stale (last {df.index[-1].date()})'
            continue
        try:
            feats = build_features(IndicatorEngine.calculate_all(df), market)[meta['features']].iloc[[-1]]
        except Exception as e:
            skipped[t] = f'indicator_failed: {e}'
            continue
        if feats.isna().any(axis=None):          # 학습 데이터는 결측 없는 행만 사용 → 같은 조건
            skipped[t] = 'insufficient_history'
            continue
        X.append(feats)
        rows.append((t, float(df['Close'].iloc[-1])))
    X = pd.concat(X)
    probs = store.predict(X)

    targets = {}
    for g, P in probs.items():
        stop = g * meta['stop_ratio']
        ed = expected_days(P, horizons)
        lst = []
        for (t, price), p, e in zip(rows, P, ed):
            first50 = next((h for h, v in zip(horizons, p) if v >= 0.5), None)
            info = universe[t]
            lst.append({
                'ticker': t, 'name': info['name'], 'market': info.get('market', ''),
                'sector': serving.get(t, {}).get('sector'),
                'price': round(price, 2),
                'target_price': round(price * (1 + g / 100), 2),
                'stop_price': round(price * (1 - stop / 100), 2),
                'probs': [round(float(v) * 100, 1) for v in p],
                'expected_days': round(float(e), 1),
                'first_50_horizon': first50,
            })
        lst.sort(key=lambda r: (r['expected_days'], -r['probs'][-1]))
        for i, r in enumerate(lst, 1):
            r['rank'] = i
        targets[f'{g:g}'] = {'target_pct': g, 'stop_pct': stop, 'rows': lst}

    quality = {k: {'target': m['target'], 'horizon': m['horizon'], **m['oof']} for k, m in meta['models'].items()}
    out = {
        'generated_at': datetime.now().isoformat(timespec='seconds'),
        'as_of': str(as_of.date()),
        'rule': meta['rule'], 'horizons': horizons, 'stop_ratio': meta['stop_ratio'],
        'model_trained_at': meta['trained_at'], 'model_quality': quality,
        'n_scanned': len(rows), 'skipped': skipped,
        'targets': targets,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = OUT_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    os.replace(tmp, OUT_FILE)

    print(f"\n✓ 기준일 {as_of.date()} · {len(rows)}종목 계산 · 제외 {len(skipped)} → {OUT_FILE}")
    for g, v in targets.items():
        top = ', '.join(f"{r['name']}({r['expected_days']}일)" for r in v['rows'][:5])
        print(f"  +{g}% 상위 5: {top}")


if __name__ == '__main__':
    main()
