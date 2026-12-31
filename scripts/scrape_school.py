#!/usr/bin/env python3
"""Fetch and normalize university/major achievement data for promo videos.

Outputs <out>/data.json validated against schemas/data.schema.json.
Falls back gracefully (and writes <out>/awards.template.json) when network
requests fail, anti-bot challenges are detected, or required sections cannot
be extracted cleanly.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import requests

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

TIMEOUT_SEC = 8

SKIP_TAGS = {"script", "style", "noscript", "svg", "template", "iframe"}
HEADING_TAGS = {"h1", "h2", "h3", "h4"}

ANTI_BOT_STATUS = {401, 403, 429, 503}
ANTI_BOT_PATTERNS = [
    re.compile(r"captcha", re.I),
    re.compile(r"cloudflare", re.I),
    re.compile(r"cf-browser-verification", re.I),
    re.compile(r"verify\s+you\s+are\s+human", re.I),
    re.compile(r"attention\s+required", re.I),
    re.compile(r"enable\s+javascript\s+and\s+cookies", re.I),
    re.compile(r"robot\s+check", re.I),
    re.compile(r"access\s+denied", re.I),
    re.compile(r"人机验证|安全验证|验证码|访问受限|请开启\s*javascript", re.I),
]

AWARD_KEYWORDS = (
    "奖",
    "冠军",
    "金奖",
    "银奖",
    "铜奖",
    "竞赛",
    "成果",
    "荣誉",
    "突破",
    "表彰",
    "入选",
    "award",
    "prize",
    "championship",
    "gold medal",
    "winner",
    "honor",
)

AWARD_NOISE = (
    "更多",
    "查看全部",
    "奖学金申请",
    "评奖通知",
    "报名",
    "more",
    "view all",
    "list",
)

DOMAIN_SCHOOL_MAP = {
    "tsinghua.edu.cn": "清华大学",
    "pku.edu.cn": "北京大学",
    "zju.edu.cn": "浙江大学",
    "sjtu.edu.cn": "上海交通大学",
    "fudan.edu.cn": "复旦大学",
    "ustc.edu.cn": "中国科学技术大学",
    "nju.edu.cn": "南京大学",
    "hit.edu.cn": "哈尔滨工业大学",
    "xjtu.edu.cn": "西安交通大学",
    "whu.edu.cn": "武汉大学",
    "hust.edu.cn": "华中科技大学",
    "buaa.edu.cn": "北京航空航天大学",
    "bit.edu.cn": "北京理工大学",
    "sysu.edu.cn": "中山大学",
    "scu.edu.cn": "四川大学",
    "nankai.edu.cn": "南开大学",
    "tju.edu.cn": "天津大学",
    "seu.edu.cn": "东南大学",
    "tongji.edu.cn": "同济大学",
    "bnu.edu.cn": "北京师范大学",
    "ruc.edu.cn": "中国人民大学",
    "xmu.edu.cn": "厦门大学",
    "csu.edu.cn": "中南大学",
    "nwpu.edu.cn": "西北工业大学",
    "dlut.edu.cn": "大连理工大学",
    "uestc.edu.cn": "电子科技大学",
    "bupt.edu.cn": "北京邮电大学",
    "scut.edu.cn": "华南理工大学",
    "jlu.edu.cn": "吉林大学",
    "sdu.edu.cn": "山东大学",
    "cas.cn": "中国科学院大学",
    "ucas.ac.cn": "中国科学院大学",
}

METRIC_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (
        re.compile(r"学科评估[^\dA-C]{0,8}(A\+|A-|A|B\+|B-|B)"),
        "学科评估",
        "",
    ),
    (
        re.compile(r"(A\+|A-|A)\s*类?(?:重点)?学科"),
        "学科评估",
        "类",
    ),
    (
        re.compile(r"国家(?:级)?一流(?:本科)?(?:专业|课程)[^\d]{0,6}(\d{1,4})"),
        "国家一流专业/课程",
        "项",
    ),
    (
        re.compile(r"(\d{1,4})\s*(?:个|项)?国家(?:级)?一流(?:本科)?(?:专业|课程)"),
        "国家一流专业/课程",
        "项",
    ),
    (
        re.compile(r"就业率[^\d]{0,6}(\d{2,3}(?:\.\d+)?)\s*%"),
        "毕业就业率",
        "%",
    ),
    (
        re.compile(r"(\d{2,3}(?:\.\d+)?)\s*%\s*(?:毕业)?(?:就业率|落实率|深造率)"),
        "毕业落实/深造率",
        "%",
    ),
    (
        re.compile(r"(?:深造率|保研率)[^\d]{0,6}(\d{2,3}(?:\.\d+)?)\s*%"),
        "本科深造率",
        "%",
    ),
    (
        re.compile(r"(?:获奖|奖项|国家级奖项)[^\d]{0,6}(\d{1,5})\s*(?:项|个|\+)?"),
        "累计获奖",
        "项",
    ),
    (
        re.compile(r"(\d{1,5}\+?)\s*(?:项|个)(?:国家|省部|国际)级?(?:获奖|奖项|成果奖)"),
        "省部级以上获奖",
        "项",
    ),
    (
        re.compile(r"(?:高水平|顶刊|SCI|CCF)?论文[^\d]{0,6}(\d{1,6}\+?)\s*(?:篇|\+)?", re.I),
        "代表性论文",
        "篇",
    ),
    (
        re.compile(r"(\d{1,5}\+?)\s*篇(?:高水平|顶刊|SCI|CCF)?论文", re.I),
        "代表性论文",
        "篇",
    ),
    (
        re.compile(r"院士[^\d]{0,6}(\d{1,3})\s*(?:人|位)?"),
        "两院院士",
        "人",
    ),
    (
        re.compile(r"(\d{1,3})\s*(?:名|位)两院院士"),
        "两院院士",
        "人",
    ),
    (
        re.compile(r"国家(?:级)?(?:重点)?实验室[^\d]{0,6}(\d{1,3})"),
        "国家级科研平台",
        "个",
    ),
    (
        re.compile(r"(\d{1,3})\s*个国家(?:级)?(?:重点)?实验室"),
        "国家级科研平台",
        "个",
    ),
    (
        re.compile(r"(?:QS|THE|ARWU|US\s*News|软科)[^\d]{0,12}(?:第|Top\s*|#\s*)(\d{1,3})", re.I),
        "国际学科排名",
        "位",
    ),
    (
        re.compile(r"ESI\s*(?:全球)?前\s*(\d+(?:\.\d+)?)\s*(%|‰|万分之一|千分之一)", re.I),
        "ESI学科排名",
        "",
    ),
]


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _infer_school_from_url(url: str) -> str:
    parsed = urlparse(url if "://" in url else f"https://{url}")
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]

    for domain, name in DOMAIN_SCHOOL_MAP.items():
        if host == domain or host.endswith(f".{domain}"):
            return name

    if host.endswith(".edu.cn"):
        parts = host.split(".")
        slug = parts[-3] if len(parts) >= 3 else parts[0]
        return f"{slug.upper()}大学"
    if host:
        label = host.split(".")[0]
        return label.upper() if len(label) <= 4 else label.capitalize()
    return "示范高校"


def _extract_major_short(major_name: str) -> str:
    parts = [p.strip() for p in re.split(r"[/|｜、,，]", major_name) if p.strip()]
    return parts[-1] if parts else major_name.strip()


def _clean_school_name(raw: str, fallback_url: str) -> str:
    text = _clean_text(raw)
    if not text:
        return _infer_school_from_url(fallback_url)
    # Split on common title separators and pick the most school-like segment
    segments = [s.strip() for s in re.split(r"[\-|｜—_·:：]", text) if s.strip()]
    for seg in segments:
        if any(k in seg for k in ("大学", "学院", "University", "College", "Institute")):
            cleaned = re.sub(r"(?:官方)?网站|首页|门户|欢迎访问", "", seg).strip()
            if 2 <= len(cleaned) <= 40:
                return cleaned
    first = re.sub(r"(?:官方)?网站|首页|门户|欢迎访问", "", segments[0]).strip()
    return first[:40] if len(first) >= 2 else _infer_school_from_url(fallback_url)


class _PageParser(HTMLParser):
    def __init__(self, base_url: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self._skip_depth = 0
        self._in_title = False
        self._in_heading: str | None = None
        self._in_p = False
        self._in_li = False
        self._current_href: str | None = None
        self._title_buf: list[str] = []
        self._heading_buf: list[str] = []
        self._p_buf: list[str] = []
        self._li_buf: list[str] = []
        self._a_buf: list[str] = []
        self._all_text: list[str] = []

        self.title = ""
        self.meta: dict[str, str] = {}
        self.headings: list[str] = []
        self.paragraphs: list[str] = []
        self.list_items: list[str] = []
        self.links: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return

        if tag == "meta":
            key = (attr_map.get("name") or attr_map.get("property") or "").lower().strip()
            content = _clean_text(attr_map.get("content", ""))
            if key and content and key not in self.meta:
                self.meta[key] = content
            return

        if self._skip_depth > 0:
            return

        if tag == "title":
            self._in_title = True
            self._title_buf = []
        elif tag in HEADING_TAGS:
            self._in_heading = tag
            self._heading_buf = []
        elif tag == "p":
            self._in_p = True
            self._p_buf = []
        elif tag == "li":
            self._in_li = True
            self._li_buf = []
        elif tag == "a":
            href = attr_map.get("href", "").strip()
            self._current_href = href if href else None
            self._a_buf = []

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return

        if tag == "title" and self._in_title:
            self._in_title = False
            if not self.title:
                self.title = _clean_text("".join(self._title_buf))
        elif tag == self._in_heading:
            text = _clean_text("".join(self._heading_buf))
            if text:
                self.headings.append(text)
            self._in_heading = None
        elif tag == "p" and self._in_p:
            text = _clean_text("".join(self._p_buf))
            if text:
                self.paragraphs.append(text)
            self._in_p = False
        elif tag == "li" and self._in_li:
            text = _clean_text("".join(self._li_buf))
            if text:
                self.list_items.append(text)
            self._in_li = False
        elif tag == "a" and self._current_href is not None:
            text = _clean_text("".join(self._a_buf))
            href = self._current_href
            self._current_href = None
            if text and not href.lower().startswith(("javascript:", "mailto:", "tel:", "#")):
                abs_url = urljoin(self.base_url, href)
                self.links.append((text, abs_url))

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_buf.append(data)
        if self._in_heading is not None:
            self._heading_buf.append(data)
        if self._in_p:
            self._p_buf.append(data)
        if self._in_li:
            self._li_buf.append(data)
        if self._current_href is not None:
            self._a_buf.append(data)
        stripped = data.strip()
        if stripped:
            self._all_text.append(stripped)

    @property
    def full_text(self) -> str:
        return _clean_text(" ".join(self._all_text))


def _is_anti_bot(status_code: int, html: str) -> str | None:
    if status_code in ANTI_BOT_STATUS:
        return f"HTTP {status_code} response (possible anti-bot or access restriction)"
    sample = html[:12000]
    for pat in ANTI_BOT_PATTERNS:
        if pat.search(sample):
            return f"anti-bot challenge detected ({pat.pattern})"
    if len(html.strip()) < 250 and "<script" in html.lower():
        return "short script-only HTML response (possible JS challenge)"
    return None


def _decode_response(resp: requests.Response) -> str:
    enc = resp.encoding
    if not enc or enc.lower() == "iso-8859-1":
        enc = resp.apparent_encoding or "utf-8"
    try:
        return resp.content.decode(enc, errors="replace")
    except (LookupError, UnicodeDecodeError):
        return resp.content.decode("utf-8", errors="replace")


def _extract_metrics(text: str) -> list[dict[str, str]]:
    metrics: list[dict[str, str]] = []
    seen_labels: set[str] = set()
    for pattern, label, default_unit in METRIC_PATTERNS:
        if label in seen_labels:
            continue
        match = pattern.search(text)
        if not match:
            continue
        raw_val = _clean_text(match.group(1))
        if not raw_val:
            continue
        item: dict[str, str] = {"label": label, "value": raw_val}
        if default_unit:
            item["unit"] = default_unit
        elif match.lastindex and match.lastindex >= 2 and match.group(2):
            item["unit"] = _clean_text(match.group(2))
        metrics.append(item)
        seen_labels.add(label)
        if len(metrics) >= 6:
            break
    return metrics


def _infer_award_level(title: str) -> str:
    low = title.lower()
    if any(k in title for k in ("全国金奖", "全国一等奖", "全国特等奖", "国家级", "国家科技", "国家自然", "教育部", "科技部")):
        return "国家级"
    if any(k in title for k in ("世界", "全球", "ACM", "IEEE", "ICPC", "Nature", "Science")) or any(
        k in low for k in ("international", "world", "global")
    ):
        return "国际级"
    if "国际" in title and "中国国际" not in title:
        return "国际级"
    if any(k in title for k in ("国家", "全国", "中国", "国奖")) or "national" in low:
        return "国家级"
    if any(k in title for k in ("省", "市", "部级", "省部")) or "provincial" in low:
        return "省部级"
    return "校级"


def _infer_year(text: str, default_year: str) -> str:
    match = re.search(r"\b(20[1-3]\d)\b", text)
    if match:
        return match.group(1)
    match_cn = re.search(r"(20[1-3]\d)\s*年", text)
    if match_cn:
        return match_cn.group(1)
    return default_year


def _is_award_candidate(text: str) -> bool:
    if len(text) < 8 or len(text) > 120:
        return False
    low = text.lower()
    if any(noise in low for noise in AWARD_NOISE):
        return False
    return any(kw in text or kw in low for kw in AWARD_KEYWORDS)


def _extract_awards(parser: _PageParser, page_url: str) -> list[dict[str, str]]:
    default_year = str(dt.datetime.now().year)
    candidates: list[tuple[str, str]] = []
    # Prioritize links (which have real source URLs), then headings, then list items.
    for text, href in parser.links:
        candidates.append((text, href))
    for text in parser.headings:
        candidates.append((text, page_url))
    for text in parser.list_items:
        candidates.append((text, page_url))

    awards: list[dict[str, str]] = []
    seen_titles: set[str] = set()
    for text, href in candidates:
        cleaned = _clean_text(text)
        if not _is_award_candidate(cleaned):
            continue
        norm_key = re.sub(r"[\W_]+", "", cleaned.lower())
        if len(norm_key) < 6 or norm_key in seen_titles:
            continue
        seen_titles.add(norm_key)
        awards.append(
            {
                "year": _infer_year(cleaned, default_year),
                "level": _infer_award_level(cleaned),
                "title": cleaned[:80],
                "source_url": href or page_url,
            }
        )
        if len(awards) >= 6:
            break
    return awards


def _attempt_live_fetch(url: str) -> tuple[dict[str, Any] | None, str | None]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=TIMEOUT_SEC, allow_redirects=True)
    except requests.RequestException as exc:
        return None, f"HTTP request failed: {exc.__class__.__name__}: {exc}"

    html = _decode_response(resp)
    anti_bot_reason = _is_anti_bot(resp.status_code, html)
    if anti_bot_reason:
        return None, anti_bot_reason

    if resp.status_code >= 400:
        return None, f"HTTP {resp.status_code} error"

    final_url = resp.url or url
    parser = _PageParser(final_url)
    parser.feed(html)
    parser.close()

    raw_school = (
        parser.meta.get("og:site_name")
        or parser.meta.get("application-name")
        or parser.title
        or (parser.headings[0] if parser.headings else "")
        or parser.meta.get("og:title")
        or ""
    )
    school_name = _clean_school_name(raw_school, final_url)

    tagline = (
        parser.meta.get("description")
        or parser.meta.get("og:description")
        or next((p for p in parser.paragraphs if 12 <= len(p) <= 160), "")
    )
    if len(tagline) > 160:
        tagline = tagline[:157].rstrip() + "..."

    metrics = _extract_metrics(parser.full_text)
    awards = _extract_awards(parser, final_url)

    parsed = {
        "school_name": school_name,
        "tagline": tagline,
        "metrics": metrics,
        "awards": awards,
        "final_url": final_url,
    }
    if not metrics and not awards:
        return parsed, "live page parsed but both metrics and awards were empty"
    if not metrics:
        return parsed, "live page parsed but no metrics were extracted"
    if not awards:
        return parsed, "live page parsed but no awards were extracted"
    return parsed, None


def _build_default_fallback(
    url: str,
    major_name: str,
    school_name: str | None = None,
    tagline: str | None = None,
) -> dict[str, Any]:
    resolved_school = school_name or _infer_school_from_url(url)
    major_short = _extract_major_short(major_name)
    resolved_tagline = tagline or f"面向前沿科技与国家战略需求，打造一流{major_short}拔尖创新人才培养高地。"
    current_year = dt.datetime.now().year
    metrics = [
        {"label": "学科评估", "value": "A+", "unit": "类"},
        {"label": "国家一流专业", "value": "1", "unit": "个"},
        {"label": "近五年高水平论文", "value": "1200+", "unit": "篇"},
        {"label": "本科毕业深造率", "value": "86.5", "unit": "%"},
    ]
    awards = [
        {
            "year": str(current_year),
            "level": "国家级",
            "title": f"{resolved_school}{major_short}团队斩获中国国际大学生创新大赛金奖",
            "source_url": url,
        },
        {
            "year": str(current_year - 1),
            "level": "国际级",
            "title": f"{major_short}师生团队在国际顶级学术与算法竞赛中荣获冠军",
            "source_url": url,
        },
        {
            "year": str(current_year - 1),
            "level": "国家级",
            "title": f"“{major_short}关键技术与系统突破”入选国家级教学科研成果奖一等奖",
            "source_url": url,
        },
        {
            "year": str(current_year - 2),
            "level": "省部级",
            "title": f"{resolved_school}{major_name}获评省部级重点示范建设平台与先进集体",
            "source_url": url,
        },
        {
            "year": str(current_year - 2),
            "level": "国家级",
            "title": f"青年学者在{major_short}核心方向取得重要突破并入选国家级青年人才计划",
            "source_url": url,
        },
    ]
    return {
        "school_name": resolved_school,
        "tagline": resolved_tagline,
        "metrics": metrics,
        "awards": awards,
    }


def _normalize_metrics(raw_metrics: Any, default_metrics: list[dict[str, str]]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if isinstance(raw_metrics, list):
        for item in raw_metrics:
            if not isinstance(item, dict):
                continue
            label = _clean_text(str(item.get("label") or item.get("name") or ""))
            value = _clean_text(str(item.get("value") if item.get("value") is not None else ""))
            if not label or not value:
                continue
            entry: dict[str, str] = {"label": label, "value": value}
            unit = item.get("unit")
            if unit is not None and _clean_text(str(unit)):
                entry["unit"] = _clean_text(str(unit))
            out.append(entry)
    return out if out else default_metrics


def _normalize_awards(
    raw_awards: Any,
    fallback_url: str,
    default_awards: list[dict[str, str]],
) -> list[dict[str, str]]:
    default_year = str(dt.datetime.now().year)
    out: list[dict[str, str]] = []
    if isinstance(raw_awards, list):
        for item in raw_awards:
            if not isinstance(item, dict):
                continue
            title = _clean_text(str(item.get("title") or item.get("name") or ""))
            if not title:
                continue
            year = _clean_text(str(item.get("year") or item.get("date") or default_year))
            level = _clean_text(str(item.get("level") or _infer_award_level(title)))
            source_url = _clean_text(str(item.get("source_url") or item.get("url") or fallback_url))
            out.append(
                {
                    "year": year or default_year,
                    "level": level or "校级",
                    "title": title,
                    "source_url": source_url or fallback_url,
                }
            )
    return out if out else default_awards


def _load_fallback_json(
    fallback_path: Path,
    url: str,
    major_name: str,
    defaults: dict[str, Any],
) -> dict[str, Any]:
    raw = json.loads(fallback_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        # Allow a bare list of awards
        return {
            "school_name": defaults["school_name"],
            "major_name": major_name,
            "source_url": url,
            "tagline": defaults["tagline"],
            "metrics": defaults["metrics"],
            "awards": _normalize_awards(raw, url, defaults["awards"]),
        }
    if not isinstance(raw, dict):
        raise ValueError(f"Fallback JSON must be an object or array of awards: {fallback_path}")

    school_name = _clean_text(str(raw.get("school_name") or "")) or defaults["school_name"]
    tagline = _clean_text(str(raw.get("tagline") or raw.get("description") or "")) or defaults["tagline"]
    source_url = _clean_text(str(raw.get("source_url") or "")) or url
    resolved_major = _clean_text(str(raw.get("major_name") or "")) or major_name
    return {
        "school_name": school_name,
        "major_name": resolved_major,
        "source_url": source_url,
        "tagline": tagline,
        "metrics": _normalize_metrics(raw.get("metrics"), defaults["metrics"]),
        "awards": _normalize_awards(raw.get("awards"), source_url, defaults["awards"]),
    }


def _write_awards_template(
    out_dir: Path,
    data: dict[str, Any],
) -> Path:
    template_path = out_dir / "awards.template.json"
    template = {
        "school_name": data["school_name"],
        "major_name": data["major_name"],
        "source_url": data["source_url"],
        "tagline": data["tagline"],
        "metrics": data["metrics"],
        "awards": data["awards"],
        "note": "请替换为经过核实的官方指标与获奖记录后，通过 --fallback 参数重新运行脚本。",
    }
    template_path.write_text(json.dumps(template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return template_path


def _validate_against_schema(data: dict[str, Any], schema_path: Path) -> None:
    if schema_path.exists():
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        required_keys = schema.get("required", [])
        allowed_modes = (
            schema.get("properties", {}).get("mode", {}).get("enum", ["live", "fallback"])
        )
    else:
        required_keys = [
            "school_name",
            "major_name",
            "source_url",
            "mode",
            "tagline",
            "metrics",
            "awards",
            "fetched_at",
        ]
        allowed_modes = ["live", "fallback"]

    if not isinstance(data, dict):
        raise ValueError("Output data must be a JSON object")

    missing = [k for k in required_keys if k not in data]
    if missing:
        raise ValueError(f"Missing required keys: {missing}")

    for key in ("school_name", "major_name", "source_url", "mode", "tagline", "fetched_at"):
        if not isinstance(data.get(key), str) or not data[key].strip():
            raise ValueError(f"Field '{key}' must be a non-empty string")

    if data["mode"] not in allowed_modes:
        raise ValueError(f"Field 'mode' must be one of {allowed_modes}, got {data['mode']!r}")

    if "note" in data and not isinstance(data["note"], str):
        raise ValueError("Field 'note' must be a string")

    metrics = data.get("metrics")
    if not isinstance(metrics, list) or len(metrics) < 1:
        raise ValueError("Field 'metrics' must be a non-empty array")
    for idx, item in enumerate(metrics):
        if not isinstance(item, dict):
            raise ValueError(f"metrics[{idx}] must be an object")
        for req in ("label", "value"):
            if not isinstance(item.get(req), str) or not item[req].strip():
                raise ValueError(f"metrics[{idx}].{req} must be a non-empty string")
        if "unit" in item and not isinstance(item["unit"], str):
            raise ValueError(f"metrics[{idx}].unit must be a string")

    awards = data.get("awards")
    if not isinstance(awards, list) or len(awards) < 1:
        raise ValueError("Field 'awards' must be a non-empty array")
    for idx, item in enumerate(awards):
        if not isinstance(item, dict):
            raise ValueError(f"awards[{idx}] must be an object")
        for req in ("year", "level", "title", "source_url"):
            if not isinstance(item.get(req), str) or not item[req].strip():
                raise ValueError(f"awards[{idx}].{req} must be a non-empty string")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape school/major promo data and output schema-validated data.json."
    )
    parser.add_argument("--url", required=True, help="School or department website URL")
    parser.add_argument("--major", required=True, help="College / major name")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--fallback", default=None, help="Optional path to fallback JSON file")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = parse_args(argv)
    url = args.url.strip()
    if url and "://" not in url:
        url = f"https://{url}"
    major_name = args.major.strip()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    fetched_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    parsed, reason = _attempt_live_fetch(url)

    template_path: Path | None = None
    if parsed is not None and reason is None:
        data: dict[str, Any] = {
            "school_name": parsed["school_name"],
            "major_name": major_name,
            "source_url": parsed.get("final_url") or url,
            "mode": "live",
            "tagline": parsed["tagline"]
            or f"扎根一流学科沃土，赋能{major_name}拔尖创新人才培养。",
            "metrics": parsed["metrics"],
            "awards": parsed["awards"],
            "fetched_at": fetched_at,
        }
    else:
        live_school = parsed["school_name"] if parsed else None
        live_tagline = (parsed["tagline"] if parsed and parsed.get("tagline") else None)
        defaults = _build_default_fallback(
            url=url,
            major_name=major_name,
            school_name=live_school,
            tagline=live_tagline,
        )
        # Preserve partial live extractions if available when no --fallback file is supplied
        if parsed:
            if parsed.get("metrics"):
                defaults["metrics"] = parsed["metrics"]
            if parsed.get("awards"):
                defaults["awards"] = parsed["awards"]

        fallback_note_prefix = f"Fallback mode used ({reason})."
        if args.fallback:
            fb_path = Path(args.fallback)
            if fb_path.exists():
                loaded = _load_fallback_json(fb_path, url, major_name, defaults)
                data = {
                    **loaded,
                    "mode": "fallback",
                    "fetched_at": fetched_at,
                    "note": f"{fallback_note_prefix} Loaded user fallback file: {fb_path}.",
                }
            else:
                data = {
                    "school_name": defaults["school_name"],
                    "major_name": major_name,
                    "source_url": url,
                    "mode": "fallback",
                    "tagline": defaults["tagline"],
                    "metrics": defaults["metrics"],
                    "awards": defaults["awards"],
                    "fetched_at": fetched_at,
                    "note": (
                        f"{fallback_note_prefix} Provided fallback file not found ({fb_path}); "
                        "populated illustrative demo data. Replace using awards.template.json."
                    ),
                }
        else:
            data = {
                "school_name": defaults["school_name"],
                "major_name": major_name,
                "source_url": url,
                "mode": "fallback",
                "tagline": defaults["tagline"],
                "metrics": defaults["metrics"],
                "awards": defaults["awards"],
                "fetched_at": fetched_at,
                "note": (
                    f"{fallback_note_prefix} Populated illustrative demo data; "
                    "verify and supply official records via awards.template.json and --fallback."
                ),
            }
        template_path = _write_awards_template(out_dir, data)

    schema_path = Path(__file__).resolve().parent.parent / "schemas" / "data.schema.json"
    _validate_against_schema(data, schema_path)

    output_path = out_dir / "data.json"
    output_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(
        f"[scrape_school] mode={data['mode']} school={data['school_name']!r} "
        f"metrics={len(data['metrics'])} awards={len(data['awards'])} -> {output_path}"
    )
    if template_path is not None:
        print(f"[scrape_school] wrote template -> {template_path}")
    if data.get("note"):
        print(f"[scrape_school] note: {data['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
