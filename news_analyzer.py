"""
news_analyzer.py - 한국 주식 뉴스 수집 및 Gemini LLM 감성 분석
"""
# pyrefly: ignore [missing-import]
import feedparser
import html
import json
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import requests
from pydantic import BaseModel

from google import genai
from google.genai import types


DEFAULT_GEMINI_MODEL = 'gemini-2.5-flash'   # 3.5-flash 는 504 지속 (2026-12-18 확인), 3.8-flash 도 504/503 (2026-11-14)
DEFAULT_FALLBACK_MODELS = ['gemini-3.1-flash-lite', 'gemini-flash-lite-latest', 'gemini-3-flash-preview']
CACHE_TTL_OK_SEC = 3600       # 분석 성공 결과: 1시간 재사용 (Gemini 비용/지연 절감)
CACHE_TTL_FAIL_SEC = 300      # 분석 실패 결과: 5분 후 재시도
USER_AGENT = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
              '(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36')


KST = ZoneInfo('Asia/Seoul')


def _clean(text: str) -> str:
    """HTML 엔티티 복원 → 태그 제거 (순서 중요: 반대로 하면 &lt;script&gt; 가 실제 태그로 남음)"""
    return re.sub(r'<[^>]*>', '', html.unescape(text or '')).strip()


def _title_key(title: str) -> str:
    """중복 판정용: Google 제목 끝의 ' - 언론사' 제거, 문자·숫자만 남김"""
    t = re.sub(r'\s+-\s+[^-]{1,30}$', '', title)
    return re.sub(r'[^0-9A-Za-z가-힣]', '', t)[:40]


def _parse_naver_dt(s: str):
    """'202611151456' (KST) → aware datetime"""
    try:
        return datetime.strptime(s, '%Y%m%d%H%M').replace(tzinfo=KST)
    except (ValueError, TypeError):
        return None


def _parse_rss_dt(entry):
    """RSS pubDate (RFC 822) → KST aware datetime"""
    try:
        dt = parsedate_to_datetime(entry.get('published', ''))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(KST)
    except (TypeError, ValueError, IndexError):
        return None


class _ArticleScore(BaseModel):
    """Gemini 응답 스키마 (기사 1건)"""
    index: int
    score: float
    reason: str
    key_topics: list[str]


class NewsAnalyzer:
    ARTICLES_TO_ANALYZE = 3       # Gemini로 분석할 기사 수 (한 번의 호출로 묶어서 분석)
    MIN_NEWS = 5                  # 이보다 적으면 다음 소스로 보충
    MAX_NEWS = 10                 # 반환 기사 수 상한 (최신순)
    MAX_NEWS_AGE_DAYS = 30        # 이보다 오래된 기사는 현재 판단에서 제외
    GEMINI_TIMEOUT_MS = 15_000    # 모델 1회 호출 최대 대기 — 초과하면 다음 예비 모델로
    GEMINI_TOTAL_BUDGET_SEC = 25  # 예비 모델까지 포함한 전체 대기 상한 (넘으면 뉴스 보정 없이 진행)

    def __init__(self, api_key: str = None):
        self.api_key = api_key or os.environ.get('GEMINI_API_KEY', '')
        self.model = os.environ.get('GEMINI_MODEL', DEFAULT_GEMINI_MODEL)
        # 주 모델이 과부하(503/504)·한도 초과(429)면 순서대로 시도. 무료 등급 한도는 모델별로 따로 잡힘
        fallbacks = os.environ.get('GEMINI_FALLBACK_MODELS', ','.join(DEFAULT_FALLBACK_MODELS))
        self.models = list(dict.fromkeys([self.model] + [m.strip() for m in fallbacks.split(',') if m.strip()]))

        self.client = None
        if self.api_key:
            try:
                # 재시도는 같은 모델이 아니라 예비 모델로 넘어가는 방식으로 처리 (SDK 재시도 끔)
                self.client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(
                        timeout=self.GEMINI_TIMEOUT_MS,
                        retry_options=types.HttpRetryOptions(attempts=1),
                    ),
                )
                print(f"[NewsAnalyzer] Gemini API 연결 성공 (모델: {' → '.join(self.models)})")
            except Exception as e:
                print(f"[NewsAnalyzer] Gemini API 연결 실패: {e}")
        else:
            print("[NewsAnalyzer] ⚠️ GEMINI_API_KEY 없음 → 뉴스 감성 분석 비활성화")

        self._cache = {}          # ticker → (만료 시각, 결과)
        self._cache_lock = threading.Lock()

    def fetch_news(self, ticker: str, company_name: str) -> list:
        """
        키 없는 무료 소스로 한국어 뉴스 수집 → 중복 제거 → 최신순 (오래된 기사 제외)
        1) 네이버 증권 종목뉴스 (종목코드 기준, 회사명 언급 기사만)
        2) Google News RSS  (1이 부족할 때 보충)
        3) Bing News RSS    (그래도 부족할 때 보충)
        """
        # 종목 태그만 걸린 시황 기사 제외: 회사명이 제목·요약에 있는 기사만
        name_key = company_name.replace(' ', '')
        items = [it for it in self._fetch_naver_stock(ticker)
                 if name_key in (it['title'] + it['summary']).replace(' ', '')]
        for source in (self._fetch_google, self._fetch_bing):
            if len(items) >= self.MIN_NEWS:
                break
            items += source(company_name)

        cutoff = datetime.now(KST) - timedelta(days=self.MAX_NEWS_AGE_DAYS)
        seen, out = set(), []
        for it in sorted(items, key=lambda x: x['_dt'], reverse=True):
            key = _title_key(it['title'])
            if key in seen or it['_dt'] < cutoff:
                continue
            seen.add(key)
            it['published'] = it.pop('_dt').strftime('%Y-%m-%d %H:%M')
            out.append(it)
        out = out[:self.MAX_NEWS]
        by_src = {s: sum(1 for x in out if x['source'] == s) for s in {x['source'] for x in out}}
        print(f"[NewsAnalyzer] {ticker}({company_name}) 뉴스 {len(out)}건 수집 {by_src}")
        return out

    @staticmethod
    def _fetch_naver_stock(ticker: str) -> list:
        code = ticker.split('.')[0]
        url = f"https://m.stock.naver.com/api/news/stock/{code}"
        try:
            resp = requests.get(url, params={'pageSize': 20, 'page': 1},
                                headers={'User-Agent': USER_AGENT}, timeout=5)
            resp.raise_for_status()
            out = []
            for group in resp.json() or []:
                for it in group.get('items', [])[:1]:          # 묶음 기사는 대표 1건만
                    title = _clean(it.get('titleFull') or it.get('title', ''))
                    dt = _parse_naver_dt(it.get('datetime', ''))
                    if title and dt:
                        out.append({'title': title, 'summary': _clean(it.get('body', ''))[:300],
                                    'source': 'naver_stock', 'press': it.get('officeName', ''), '_dt': dt})
            return out
        except Exception as e:
            print(f"[NewsAnalyzer] 네이버 증권 뉴스 오류: {e}")
            return []

    @staticmethod
    def _fetch_rss(url: str, params: dict, source: str, limit: int = 10) -> list:
        try:
            resp = requests.get(url, params=params, headers={'User-Agent': USER_AGENT}, timeout=5)
            resp.raise_for_status()
            out = []
            for e in feedparser.parse(resp.content).entries[:limit]:
                title = _clean(e.get('title', ''))
                dt = _parse_rss_dt(e)
                if title and dt:
                    out.append({'title': title, 'summary': _clean(e.get('summary', ''))[:300],
                                'source': source, 'press': '', '_dt': dt})
            return out
        except Exception as e:
            print(f"[NewsAnalyzer] {source} 오류: {e}")
            return []

    def _fetch_google(self, company_name: str) -> list:
        return self._fetch_rss('https://news.google.com/rss/search',
                               {'q': f'{company_name} 주식 when:{self.MAX_NEWS_AGE_DAYS}d',
                                'hl': 'ko', 'gl': 'KR', 'ceid': 'KR:ko'},
                               'google_news')

    def _fetch_bing(self, company_name: str) -> list:
        return self._fetch_rss('https://www.bing.com/news/search',
                               {'q': f'{company_name} 주식', 'format': 'rss', 'setlang': 'ko-KR', 'cc': 'KR'},
                               'bing_news')

    def analyze_sentiment(self, news_items: list, ticker: str, company_name: str) -> dict:
        """
        최신 N건을 한 번의 Gemini 호출로 묶어 기사별 점수를 받고 평균.
        (기사마다 따로 호출하면 무료 등급 분당 한도를 N배 빨리 소모함)
        주 모델이 실패하면 예비 모델 순서대로 시도, 전체 대기 상한을 넘으면 포기.
        """
        if not self.client or not news_items:
            return {'score': 0.0, 'reason': 'Gemini 미연결 또는 뉴스 없음', 'key_topics': [],
                    'analyzed': False, 'article_reasons': []}

        target = news_items[:self.ARTICLES_TO_ANALYZE]
        print(f"[NewsAnalyzer] {ticker} - {len(target)}건 묶음 분석 시작...")
        rows, model = self._call_batch(target, ticker, company_name)
        if not rows:
            return {'score': 0.0, 'reason': '뉴스 AI 분석 실패 (모든 모델 응답 없음)', 'key_topics': [],
                    'analyzed': False, 'article_reasons': []}

        scores, topics, article_reasons = [], [], []
        for r in rows:
            i = r.get('index')
            if not isinstance(i, int) or not 1 <= i <= len(target):
                continue
            score = max(-1.0, min(1.0, float(r.get('score', 0.0))))
            scores.append(score)
            topics.extend(r.get('key_topics') or [])
            article_reasons.append({'title': target[i - 1]['title'], 'score': round(score, 2),
                                    'reason': str(r.get('reason', '')).strip()})
        if not scores:
            return {'score': 0.0, 'reason': '뉴스 AI 응답 형식 오류', 'key_topics': [],
                    'analyzed': False, 'article_reasons': []}

        avg_score = max(-1.0, min(1.0, sum(scores) / len(scores)))
        final_sentiment = "긍정" if avg_score >= 0.2 else "부정" if avg_score <= -0.2 else "중립"
        print(f"[NewsAnalyzer] {ticker} 최종 평균 감성 점수: {avg_score:.2f} ({len(scores)}/{len(target)}건, {model})")
        return {
            'score': avg_score,
            'reason': f"{len(scores)}건의 뉴스 분석 후 평균 반영",
            'key_topics': list(dict.fromkeys(topics))[:5],
            'sentiment': final_sentiment,
            'analyzed': True,
            'article_reasons': article_reasons,
            'model': model,
        }

    def _call_batch(self, target: list, ticker: str, company_name: str):
        """기사 묶음 → ([{'index','score','reason','key_topics'}], 사용 모델) 또는 ([], None)"""
        articles = "\n\n".join(f"[{i}] 제목: {it['title']}\n내용: {it.get('summary', '')}"
                               for i, it in enumerate(target, 1))
        prompt = f"""당신은 주식 투자 전문 애널리스트입니다.
아래는 '{company_name}({ticker})' 종목에 관한 뉴스 기사 {len(target)}건입니다.
각 기사가 이 종목의 단기 주가에 미치는 영향을 기사별로 따로 평가하세요.

{articles}

기사마다 index(기사 번호), score(-1.0 매우 부정 ~ 0.0 중립 ~ +1.0 매우 긍정),
reason(판단 근거 한 줄), key_topics(핵심 키워드 1~3개)를 담은 JSON 배열로만 답하세요."""
        config = types.GenerateContentConfig(response_mime_type='application/json',
                                             response_schema=list[_ArticleScore])
        start = time.time()
        for model in self.models:
            if time.time() - start > self.GEMINI_TOTAL_BUDGET_SEC - self.GEMINI_TIMEOUT_MS / 1000:
                print(f"  -> 대기 상한 초과, {model} 이후 시도 생략")
                break
            try:
                resp = self.client.models.generate_content(model=model, contents=prompt, config=config)
                rows = resp.parsed
                if rows is None:                      # 스키마 파싱 실패 시 원문 JSON 시도
                    rows = json.loads(resp.text)
                rows = [r.model_dump() if hasattr(r, 'model_dump') else dict(r) for r in rows]
                print(f"  -> {model} 분석 완료 ({time.time() - start:.1f}s): "
                      + ", ".join(f"{r.get('score', 0):+.2f}" for r in rows))
                return rows, model
            except Exception as e:
                print(f"  -> {model} 실패 ({time.time() - start:.1f}s): {str(e)[:100]}")
        return [], None

    def get_news_score(self, ticker: str, company_name: str) -> dict:
        """전체 뉴스 분석 파이프라인 (종목별 캐시: 성공 1시간 / 실패 5분)"""
        now = time.time()
        with self._cache_lock:
            for k in [k for k, (exp, _) in self._cache.items() if exp <= now]:
                del self._cache[k]
            hit = self._cache.get(ticker)
        if hit:
            print(f"[NewsAnalyzer] 캐시 히트: {ticker}")
            return hit[1]

        news_items = self.fetch_news(ticker, company_name)
        sentiment = self.analyze_sentiment(news_items, ticker, company_name)
        result = {
            'score': sentiment.get('score', 0.0),
            'reason': sentiment.get('reason', ''),
            'key_topics': sentiment.get('key_topics', []),
            'sentiment': sentiment.get('sentiment', '중립'),
            'analyzed': sentiment.get('analyzed', False),
            'article_reasons': sentiment.get('article_reasons', []),
            'model': sentiment.get('model'),
            'news_count': len(news_items),
            'recent_headlines': [item['title'] for item in news_items[:4]]
        }
        ttl = CACHE_TTL_OK_SEC if result['analyzed'] else CACHE_TTL_FAIL_SEC
        with self._cache_lock:
            self._cache[ticker] = (time.time() + ttl, result)
        return result
