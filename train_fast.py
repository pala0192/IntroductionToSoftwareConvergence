"""
train_fast.py - '빠른 목표 도달' 모델 학습 (목표 × 관찰 구간별 XGBoost 이진 분류기)

사용:
    python train_fast.py --snapshot v2-wide

- 라벨: t일 종가 매수 → h거래일 안에 장중 고가가 목표가에 '손절보다 먼저' 닿으면 1 (ml_model.first_touch)
    목표 config.FAST_TARGETS, 관찰 구간 config.FAST_HORIZONS, 손절 폭 = 목표 × config.FAST_STOP_RATIO
- 피처: 기존 모델과 같은 36개 (ml_model.EXTENDED_FEATURES)
- 검증: train.py 와 같은 walk-forward (purge = h). 하이퍼파라미터는 models/xgb_params.json 의 'short' 재사용
- 보정: OOF 예측으로 Platt 보정 σ(a + b·logit(p))
- 평가 (OOF): AUC, 같은 날짜 상위 10% 종목의 실제 성공률 ÷ 전체 성공률 (lift)
    기준선: 20일 변동성(vol_20)만으로 순위를 매긴 경우 → 모델이 '변동성 순위' 이상을 하는지 확인
- 산출물: models/fast/xgb_t{목표}_h{구간}.json, metadata_fast.json, cv_report_fast.json, oof_t{목표}.parquet
"""
import argparse
import json
import os
import sys
from datetime import datetime

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss
from xgboost import XGBClassifier

from config import FAST_TARGETS, FAST_HORIZONS, FAST_STOP_RATIO
from ml_model import (PARAMS_FILE, EXTENDED_FEATURES, FAST_DIR, FAST_META, build_features, first_touch,
                      fast_key, fast_model_path, fast_oof_path, platt, _logit)
from train import (load_data, member_mask, min_tickers_per_date, run_walk_forward, final_params)

TOP_FRAC = 0.10
CV_REPORT = os.path.join(FAST_DIR, 'cv_report_fast.json')


def build_feature_frames(frames: dict, market, features: list) -> dict:
    out = {}
    for i, (t, df) in enumerate(frames.items(), 1):
        out[t] = build_features(df, market)[features].astype('float32')
        if i % 100 == 0:
            print(f"  피처 계산 {i}/{len(frames)}")
    return out


def build_target_dataset(frames: dict, feats: dict, universe: dict, features: list,
                         target: float, stop: float, max_h: int) -> pd.DataFrame:
    """목표 1개의 데이터셋: features + tau + vol_20 + ticker + date (편입 구간·최소 종목 수 필터 적용)"""
    parts = []
    for t, df in frames.items():
        X = feats[t].copy()
        X['tau'] = first_touch(df, target, stop, max_h)
        X['ticker'] = t
        X = X.dropna(subset=features + ['tau'])
        X = X[member_mask(X.index, (universe or {}).get(t, {}).get('member'))]
        parts.append(X)
    data = pd.concat(parts)
    data.index.name = 'date'
    data = data.reset_index()
    counts = data.groupby('date')['ticker'].transform('count')
    data = data[counts >= min_tickers_per_date(len(frames))]
    return data.sort_values(['date', 'ticker']).reset_index(drop=True)


def top_lift(df: pd.DataFrame, score_col: str) -> float:
    """날짜별 score 상위 TOP_FRAC 종목의 실제 성공률 ÷ 전체 성공률"""
    r = df.groupby('date')[score_col].rank(pct=True, ascending=False)
    top = df.loc[r <= TOP_FRAC, 'label'].mean()
    base = df['label'].mean()
    return round(float(top / base), 3) if base > 0 else None


def oof_metrics(oof: pd.DataFrame, cal: dict) -> dict:
    y = oof['label'].to_numpy()
    p = oof['prob'].to_numpy()
    base = float(y.mean())
    vol_auc = roc_auc_score(y, oof['vol_20'])
    vol_sign = 1 if vol_auc >= 0.5 else -1          # 기준선에 유리한 방향을 택함 (모델 평가를 보수적으로)
    o = oof.assign(vol_score=vol_sign * oof['vol_20'])
    return {
        'rows': int(len(y)), 'base_rate': round(base, 4),
        'auc': round(float(roc_auc_score(y, p)), 4),
        'logloss_constant': round(float(log_loss(y, np.full_like(p, base))), 4),
        'logloss_calibrated': round(float(log_loss(y, platt(cal, p))), 4),
        'lift_top10': top_lift(o, 'prob'),
        'vol_baseline': {'direction': 'high_vol' if vol_sign > 0 else 'low_vol',
                         'auc': round(float(max(vol_auc, 1 - vol_auc)), 4),
                         'lift_top10': top_lift(o, 'vol_score')},
    }


def fit_platt(p, y) -> dict:
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(np.asarray(p, float)).reshape(-1, 1), y)
    return {'a': float(lr.intercept_[0]), 'b': float(lr.coef_[0][0])}


def train_one(data: pd.DataFrame, features: list, params: dict, target: float, h: int) -> tuple:
    data['label'] = (data['tau'] <= h).astype(float)
    data['target_label'] = data['label']
    print(f"\n  ── 목표 +{target:g}% · {h}거래일 · 양성 {data['label'].mean() * 100:.1f}% ──")
    reports, oof, _ = run_walk_forward(data, features, dict(params), purge=h,
                                       oof_cols=['date', 'ticker', 'label', 'vol_20'])
    n_trees = int(np.median([r['best_iteration'] + 1 for r in reports]))
    model = XGBClassifier(objective='binary:logistic', tree_method='hist', **final_params(params, n_trees))
    model.fit(data[features], data['label'], verbose=False)
    cal = fit_platt(oof['prob'], oof['label'])
    m = oof_metrics(oof, cal)
    vb = m['vol_baseline']
    print(f"  ✓ OOF AUC {m['auc']:.4f} (변동성만 {vb['auc']:.4f}) · 상위10% lift {m['lift_top10']} "
          f"(변동성만 {vb['lift_top10']}) · 트리 {n_trees}")
    model.save_model(fast_model_path(target, h))
    return {'target': target, 'horizon': h, 'n_trees': n_trees, 'calibration': cal, 'oof': m,
            'folds': reports}, oof


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', default='v2-wide')
    args = ap.parse_args()

    features = EXTENDED_FEATURES
    max_h = max(FAST_HORIZONS)
    with open(PARAMS_FILE, 'r', encoding='utf-8') as f:
        params = json.load(f)['short']

    print("=" * 72)
    print(f" ⚡ 빠른 목표 도달 모델 학습 — 스냅샷 {args.snapshot} · 목표 {FAST_TARGETS} · 구간 {FAST_HORIZONS}")
    print("=" * 72)
    frames, market, universe, src = load_data(args.snapshot)
    print(f"✓ {len(frames)}개 종목 로드")
    feats = build_feature_frames(frames, market, features)

    os.makedirs(FAST_DIR, exist_ok=True)
    models_meta, cv_report = {}, {}
    for target in FAST_TARGETS:
        stop = target * FAST_STOP_RATIO
        data = build_target_dataset(frames, feats, universe, features, target, stop, max_h)
        print(f"\n{'=' * 72}\n🎯 목표 +{target:g}% / 손절 −{stop:g}% · {len(data):,}행 · 종목 {data['ticker'].nunique()} · "
              f"{pd.Timestamp(data['date'].min()).date()} ~ {pd.Timestamp(data['date'].max()).date()}")
        oof_all = None
        for h in FAST_HORIZONS:
            info, oof = train_one(data, features, params, target, h)
            k = fast_key(target, h)
            cv_report[k] = info
            models_meta[k] = {x: info[x] for x in ('target', 'horizon', 'n_trees', 'calibration', 'oof')}
            o = oof[['date', 'ticker', 'label', 'prob']].rename(columns={'label': f'label_h{h}', 'prob': f'prob_h{h}'})
            oof_all = o if oof_all is None else oof_all.merge(o, on=['date', 'ticker'], how='outer')
        oof_all.to_parquet(fast_oof_path(target), index=False)

    meta = {
        'targets': FAST_TARGETS, 'horizons': FAST_HORIZONS, 'stop_ratio': FAST_STOP_RATIO,
        'rule': '진입=t일 종가, 장중 고가가 목표가에 손절가보다 먼저 닿으면 성공 (같은 날 둘 다면 실패)',
        'features': features, 'hyperparameters': params,
        'trained_at': datetime.now().isoformat(timespec='seconds'),
        'snapshot': src.get('snapshot'), 'data_range': [src.get('start'), src.get('end')],
        'survivorship_biased': src.get('survivorship_biased'),
        'models': models_meta,
    }
    with open(FAST_META, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(CV_REPORT, 'w', encoding='utf-8') as f:
        json.dump(cv_report, f, indent=2, ensure_ascii=False, default=str)
    print(f"\n✅ 완료: {FAST_DIR}")


if __name__ == '__main__':
    main()
