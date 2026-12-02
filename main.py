"""把 QQ 分享卡片（OneBot 的 json 段）转成 AI 能读懂的文本，抓取链接正文，并保留卡片配图。

处理链：
    收到消息 → 遇到 Json 段
      ├─ 按 view/meta 优先级提取标题、摘要、链接（避免抓到不相干的同名字段）
      ├─ 有链接 → 调 DeepSeek fetch 拿正文（缓存 1 小时）
      ├─ 有配图 → 追加一个 Image 组件，交给下游多模态模型
      └─ 替换成 Plain 文本 → 后续插件和 AI 看到的就是正常内容
"""

from __future__ import annotations

import asyncio
import html as _html
import json
import re
import time
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.message_components import Forward, Image, Json, Node, Nodes, Plain, Reply
from astrbot.api.star import Context, Star, register

# ============ 可调参数 ============
FETCH_ENABLED = True           # 是否自动抓取卡片链接正文
FETCH_TIMEOUT = 10             # 抓取超时（秒）;B 站首刷偶尔超过 8 秒，别调太小
FETCH_RETRY = 1                # 超时后重试几次（B 站首次渲染慢，第二次基本命中缓存）
FETCH_MAX_CHARS = 0            # 正文最多拼多少字；0 = 不截断（不限长度）
FETCH_GROUPS: set[str] = set()  # 空集合 = 所有群都抓；要限制就填群号
CACHE_TTL = 3600               # 同一链接缓存多久（秒）
CACHE_MAX = 50                 # 缓存最多保留多少条，避免长跑吃内存

# 这些站点的正文抓不到（登录墙 / 纯前端渲染），直接跳过省时间
# 注意：B 站不走这里也不走 DeepSeek，它在 _convert 里单独走公开 API（见 fetch_bili_meta）。
# 抖音/公众号群里不用，暂不做。
SKIP_FETCH_HOSTS = (
    "douyin.com", "iesdouyin.com",
    "weibo.com", "weibo.cn", "t.cn",
    "zhihu.com", "zhimg.com",
)

# 这些站点页面是纯 JS 渲染、或必须登录，抓了也拿不到正文。
# 单独放一份、**不放进用户可改的名单**：用户改配置时不太会记得带上它们，
# 一旦漏掉，每条音乐卡片都要白等 2×10 秒（实测网易云抓取超时 21.6 秒）。
HARD_SKIP_HOSTS = (
    "music.163.com",          # 网易云音乐（含 y.music.163.com）
    "y.qq.com",               # QQ 音乐（含 i.y.qq.com / c.y.qq.com）
    "kugou.com", "kuwo.cn",   # 酷狗 / 酷我
    "kuaishou.com",           # 快手（含 v.kuaishou.com）
)

# B 站卡片统一走公开 API（比 DeepSeek 渲染一整页更快、更准、无界面噪音）
BILI_HOSTS = ("bilibili.com", "b23.tv")
BILI_API = "https://api.bilibili.com/x/web-interface/view?bvid="
BILI_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
           "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")


# 小红书：裸链接一定 404，必须用卡片里带 xsec_token 的完整 URL + 手机 UA 抓 SSR 页面
XHS_HOSTS = ("xiaohongshu.com", "xhslink.com")
XHS_UA = ("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
          "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 "
          "Mobile/15E148 Safari/604.1")
XHS_TIMEOUT = 10
XHS_IMAGE_CACHE_MAX = 20   # 小红书配图按这个数量抓取并缓存，真正发给模型时再按 max_images 截断

ATTACH_IMAGE = True            # 总开关：false = 一律不带图（保留给"我要全关"的场景）
MAX_IMAGES = 9                 # 卡片配图（小红书笔记图 / B 站动态配图）：0=不读，-1=不限，n=上限
FWD_MAX_IMAGES = 9             # 聊天记录里的图片：0=不读，-1=不限，n=上限
QUOTE_MAX_IMAGES = 9           # 引用里的图片：0=不读，-1=不限，n=上限

DUMP_RAW = True                # 调试用：打印卡片原始 JSON（确认字段结构后可关掉）
# ==================================

FIELD_ORDER = ("title", "prompt", "desc", "tag", "singer", "nickname")
WANTED_KEYS = set(FIELD_ORDER) | {
    "appname", "app", "summary", "qqdocurl", "docurl", "jumpUrl", "url",
}
URL_KEYS = ("jumpUrl", "url", "qqdocurl", "docurl")
IMAGE_KEYS = ("preview", "picUrl", "thumbUrl", "cover", "imageUrl", "pic_url")
MAX_FIELD_LEN = 0              # 单个字段（标题/摘要等）最多保留多少字；0 = 不截断

# 缓存：资源 id（小红书 note id / B 站 BV 号，取不到才用完整 URL）-> (时间, 正文, 配图)
_CACHE: dict[str, tuple[float, str, list[str]]] = {}

# 记上一次的三个图片上限：配置一变就清缓存。
# 否则 max_images=0 时缓存里存的是空图列表，之后改成 9 会在 TTL 内继续用旧缓存（只退回封面）。
_IMG_LIMITS_SEEN: tuple[int, int, int] | None = None


def _clip(text: str, limit: int) -> str:
    """按上限截断；limit <= 0 表示不截断。

    正文长度现在默认不限制（FETCH_MAX_CHARS = 0），需要时可以改回具体字数。
    """
    return text if limit is None or limit <= 0 else text[:limit]


def _load(data: Any) -> Any:
    """卡片数据可能是 dict，也可能是被转义过的 JSON 字符串（甚至编码了两层）。

    注意首字符判断要放 `"`：`json.dumps(json.dumps(obj))` 出来的字符串以引号开头，
    只认 `{` / `[` 会漏掉这种两层编码。
    """
    if isinstance(data, str):
        for _ in range(3):
            text = data.strip()
            if not text or text[0] not in '{["':
                break
            try:
                data = json.loads(text)
            except Exception:
                break
            if not isinstance(data, str):
                break
    return data


def _walk(obj: Any, sink: dict[str, list[str]], depth: int = 0) -> None:
    """收集所有候选值（同一字段可能出现在多个层级）。"""
    if depth > 10:
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str):
                if k in (WANTED_KEYS | set(IMAGE_KEYS)):
                    val = v.strip()
                    if val:
                        sink.setdefault(k, []).append(val)
            elif isinstance(v, (dict, list)):
                _walk(v, sink, depth + 1)
    elif isinstance(obj, list):
        for item in obj:
            _walk(item, sink, depth + 1)


def _candidates(data: Any) -> dict[str, list[str]]:
    data = _load(data)
    sink: dict[str, list[str]] = {}
    if isinstance(data, (dict, list)):
        _walk(data, sink)
    return sink


def _pick(data: Any, sink: dict[str, list[str]], names: tuple[str, ...]) -> str:
    """按「当前 view 的 meta → 任意 meta → 顶层 → 其它位置」的优先级取值。

    QQ 卡片里 title 这类通用字段可能出现多次，小红书/公众号卡片尤其容易
    在非正文位置也带一个 title，先遇到先用就会抓错。
    """
    data = _load(data)
    meta = data.get("meta") if isinstance(data, dict) else None
    view = data.get("view") if isinstance(data, dict) else None

    # 1) meta[view][name]
    if isinstance(meta, dict) and isinstance(view, str) and isinstance(meta.get(view), dict):
        for name in names:
            v = meta[view].get(name)
            if isinstance(v, str) and v.strip():
                return _clip(_html.unescape(v.strip()), MAX_FIELD_LEN)

    # 2) 任意 meta 子对象
    if isinstance(meta, dict):
        for sub in meta.values():
            if isinstance(sub, dict):
                for name in names:
                    v = sub.get(name)
                    if isinstance(v, str) and v.strip():
                        return _clip(_html.unescape(v.strip()), MAX_FIELD_LEN)

    # 3) 顶层
    if isinstance(data, dict):
        for name in names:
            v = data.get(name)
            if isinstance(v, str) and v.strip():
                return _clip(_html.unescape(v.strip()), MAX_FIELD_LEN)

    # 4) 兜底：遍历到的第一个
    for name in names:
        for v in sink.get(name, []):
            if v.strip():
                return _clip(_html.unescape(v.strip()), MAX_FIELD_LEN)
    return ""


def _clean_url(v: str) -> str:
    """卡片 JSON 里的 URL 可能被 HTML 转义（&amp;）或 JSON 转义，先还原。

    还要处理**协议相对地址**：`//i0.hdslb.com/x.jpg` 这种不带 scheme 的写法，
    不补 scheme 会因为「不以 http 开头」被当成无效链接丢掉（B 站封面/动态配图出现过）。
    """
    v = _html.unescape(v.strip())
    v = v.replace("\\u0026", "&").replace("\\/", "/").replace("\\u003D", "=")
    if v.startswith("//"):
        v = "https:" + v
    return v


_PLACEHOLDER_IMG_HINTS = (
    "transparent.png", "transparent.gif", "placeholder", "default_cover",
    "noface", "no_face", "default.png",
)


def _is_placeholder_image(url: str) -> bool:
    """判断是不是「占位图」（透明 PNG、默认封面这类）。

    B 站无封面时会返回 `.../transparent.png`（实测只有 123 字节），
    交给视觉模型纯属浪费一次调用，也占配图名额。
    """
    low = (url or "").lower()
    return any(h in low for h in _PLACEHOLDER_IMG_HINTS)


def _looks_like_image(url: str) -> bool:
    """判断一个 URL 是不是图片，用来避免把卡片封面当成网页去抓。"""
    low = (url or "").lower().split("?")[0].split("#")[0]
    if low.endswith((".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".ico", ".avif")):
        return True
    return any(k in low for k in ("/icon/", "avatar", "/logo"))


def extract_url(data: Any, sink: dict[str, list[str]] | None = None) -> str:
    """提取卡片里的完整链接。

    注意：不能走 _pick —— 那个函数会按 MAX_FIELD_LEN 截断，
    而小红书链接的 xsec_token 恰好在 160 字之后，一截就废。
    """
    sink = sink if sink is not None else _candidates(data)
    for name in URL_KEYS:
        for raw in sink.get(name, []):
            v = _clean_url(raw)
            if (v.startswith("http://") or v.startswith("https://")) and not _looks_like_image(v):
                return v
    # 兜底：任何以 http 开头的候选值，但要跳过图片字段和图片地址
    # （否则只有封面、没有链接的卡片会把封面当网页去抓，白等十几秒）
    for key, values in sink.items():
        if key in IMAGE_KEYS:
            continue
        for raw in values:
            v = _clean_url(raw)
            if (v.startswith("http://") or v.startswith("https://")) and not _looks_like_image(v):
                return v
    return ""


def extract_image(data: Any, sink: dict[str, list[str]] | None = None) -> str:
    sink = sink if sink is not None else _candidates(data)
    for name in IMAGE_KEYS:
        for raw in sink.get(name, []):
            v = _clean_url(raw)      # 还原转义 + 补全协议相对地址
            if v.startswith("http://") or v.startswith("https://"):
                # 排除明显是应用图标的
                low = v.lower()
                if any(x in low for x in ("icon", "avatar", "logo")) and "preview" not in low:
                    continue
                return v
    return ""


def card_to_text(data: Any, include_desc: bool = True) -> str:
    sink = _candidates(data)
    if not sink:
        return ""

    title = _pick(data, sink, ("title",))
    # 小红书这类卡片顶层还有 prompt，往往是「[分享]真实标题」
    prompt = _pick(data, sink, ("prompt",))
    desc = _pick(data, sink, ("desc", "summary"))
    tag = _pick(data, sink, ("tag",))
    singer = _pick(data, sink, ("singer", "nickname"))
    url = extract_url(data, sink)

    if not (title or prompt or desc or url):
        return ""

    parts = ["[分享卡片]"]
    if prompt and prompt not in (title or "") and len(prompt) > len(title or ""):
        title = prompt  # prompt 更完整时优先
    if title:
        parts.append("标题：" + _clean_title(title))
    if singer and singer not in title:
        parts.append("来源：" + singer)
    # include_desc=False：已经有完整正文时不再带卡片摘要（QQ 那份是截断版）
    if include_desc and desc and desc not in title:
        parts.append("摘要：" + desc)
    if tag and tag not in (title or "") and tag not in (desc or ""):
        parts.append("标签：" + tag)

    # 链接不参与截断：链接最长、排在最后，一截就断在半路，模型看到的 URL 直接不可用
    text = " ｜ ".join(parts)
    if url:
        text += " ｜ 链接：" + _display_url(url)
    return text


# 小红书分享卡片带的跟踪参数，几十上百个字符，对阅读没价值
_XHS_KEEP_PARAMS = ("xsec_token", "xsec_source")


def _display_url(url: str) -> str:
    """给模型看的链接：去掉小红书那一长串跟踪参数，只留能打开的必需项。

    只影响**展示**，抓取仍然用原始完整 URL。
    """
    u = (url or "").strip()
    if not u or "xiaohongshu.com" not in u:
        return u
    try:
        from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

        sp = urlsplit(u)
        if not sp.query:
            return u
        kept = [(k, v) for k, v in parse_qsl(sp.query, keep_blank_values=True)
                if k in _XHS_KEEP_PARAMS]
        if not kept:
            return urlunsplit((sp.scheme, sp.netloc, sp.path, "", ""))
        return urlunsplit((sp.scheme, sp.netloc, sp.path, urlencode(kept), ""))
    except Exception:
        return u


_NOISE_TITLE_PREFIX = re.compile(r"^\[(?:分享|分享视频|分享图片|网页分享)\]\s*")


def _clean_title(title: str) -> str:
    """去掉标题开头无意义的「[分享]」。

    QQ 分享卡片几乎都带这个前缀，它不提供任何信息，还占长度、影响模型理解。
    `[QQ小程序]` / `[QQ音乐]` 这类**保留**——它们能提示内容来源。
    """
    t = (title or "").strip()
    stripped = _NOISE_TITLE_PREFIX.sub("", t).strip()
    return stripped or t


def _host_of(url: str) -> str:
    """取小写主机名，并去掉末尾的点（`www.example.com.` 是合法 FQDN 写法）。"""
    try:
        from urllib.parse import urlparse

        return (urlparse(url).hostname or "").lower().rstrip(".")
    except Exception:
        return ""


def _norm_host(v: str) -> str:
    """把用户填的「域名」规范化成裸主机名。

    配置页里用户可能填成 `Weibo.com`、`https://weibo.com`、`www.weibo.com`、
    `.weibo.com`、`weibo.com/`——不规范化就会**静默失配**，跳过名单等于没配。
    """
    s = (v or "").strip().lower()
    if not s:
        return ""
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    s = s.strip(".")
    if s.startswith("www."):
        s = s[4:]
    return s.strip(".")


def _norm_host_list(values: list[str]) -> list[str]:
    out: list[str] = []
    for v in values:
        h = _norm_host(v)
        if h and h not in out:
            out.append(h)
    return out


def _skip_host(url: str) -> bool:
    """命中跳过名单的站点不抓正文（抓了也是空壳，白等 8 秒）。"""
    host = _host_of(url)
    return any(host == h or host.endswith("." + h)
               for h in tuple(SKIP_FETCH_HOSTS) + HARD_SKIP_HOSTS)


def _is_bili(url: str) -> bool:
    host = _host_of(url)
    return any(host == h or host.endswith("." + h) for h in BILI_HOSTS)


BODY_MARKERS = ("[网页正文]", "[小红书正文]")


def _norm_line(line: str) -> str:
    """把一行正文归一化，用来判断它是不是和卡片摘要重复。

    去掉分区标记、markdown 标题符号、字段前缀、B 站标题后缀和所有空白，
    这样「[网页正文] 标题_哔哩哔哩_bilibili」和卡片里的「标题」就能对上。
    """
    s = line.strip()
    for mk in BODY_MARKERS:
        if s.startswith(mk):
            s = s[len(mk):].strip()
            break
    if not s:
        return ""
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"^(标题|摘要|标签|来源|链接)[：:]", "", s)
    s = re.sub(r"_(哔哩哔哩_bilibili|游戏热门视频|哔哩哔哩)$", "", s)
    s = re.sub(r"\s+", "", s)
    return s.strip("。，、,.!！?？:：;；|｜")


def _dedupe_body(body: str, seeds: list[str]) -> str:
    """去掉正文里和卡片摘要重复的行，以及正文内部的重复行。

    B 站卡片尤其明显：标题在卡片、网页标题、markdown 大标题里各出现一次，
    简介和卡片「摘要」一字不差。只判断方向：正文行是摘要的**子集**才丢，
    反过来（正文比摘要长、是全文）必须保留 —— 否则会把刚拿到的全文又丢掉。
    标题被丢掉时保留「[网页正文]」这个分区标记。
    """
    # 两种比较分开：
    #   完全相等 —— 短 seed 也能用（「标签：音乐」对上 tag「音乐」）
    #   子串包含 —— 只长 seed 才用，否则短标签（「音乐」）会误删含它的正文行
    seed_all = {n for n in (_norm_line(x) for x in seeds if x) if n}
    seed_long = {s for s in seed_all if len(s) >= 6}
    seen: set[str] = set()
    out: list[str] = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line:
            continue

        marker = ""
        for mk in BODY_MARKERS:
            if line.startswith(mk):
                marker = mk
                line = line[len(mk):].strip()
                break
        if not line:                       # 只有标记
            if marker not in out:
                out.append(marker)
            continue

        n = _norm_line(line)
        if not n or n in seen:
            continue
        if n in seed_all or (len(n) >= 6 and any(n in s for s in seed_long)):
            if marker and marker not in out:   # 标题是重复的，但保留分区标记
                out.append(marker)
            continue
        seen.add(n)
        out.append(f"{marker} {line}".strip() if marker else line)

    # 只剩标记、没有实际内容时，把标记也去掉
    if all(l in BODY_MARKERS for l in out):
        return ""
    return "\n".join(out)


def _bili_bvid(url: str) -> str:
    m = re.search(r"(BV[0-9A-Za-z]{10})", url or "")
    return m.group(1) if m else ""


def _bili_dyn_id(url: str) -> str:
    """从动态链接里取 id：/opus/<数字>、t.bilibili.com/<数字>、dynamic_id=<数字>。"""
    u = url or ""
    m = (
        re.search(r"/opus/(\d+)", u)
        or re.search(r"t\.bilibili\.com/(\d+)", u)
        or re.search(r"[?&]dynamic_id=(\d+)", u)
    )
    return m.group(1) if m else ""


def _fmt_duration(sec: Any) -> str:
    """秒数 → 32:42 / 1:05:09；拿不到或为 0 返回空串。"""
    try:
        total = int(sec)
    except (TypeError, ValueError):
        return ""
    if total <= 0:
        return ""
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_pubdate(ts: Any) -> str:
    """发布时间戳 → 2026-11-07 01:20（按北京时间，容器默认是 UTC）。

    ts 缺失 / 为 0 / 负数时返回空串 —— 否则会显示成「1970-01-01 08:00 发布」。
    """
    try:
        n = int(ts)
    except (TypeError, ValueError):
        return ""
    if n <= 0:
        return ""
    try:
        from datetime import datetime, timedelta, timezone

        return datetime.fromtimestamp(
            n, timezone(timedelta(hours=8))
        ).strftime("%Y-%m-%d %H:%M")
    except (TypeError, ValueError, OSError):
        return ""


def _fmt_view(count: Any) -> str:
    """播放数 → 46.9万 / 9832。"""
    if not isinstance(count, int) or count <= 0:
        return ""
    return f"{count / 10000:.1f}万" if count >= 10000 else str(count)


BILI_DYN_API = "https://api.bilibili.com/x/polymer/web-dynamic/v1/detail?id="


async def fetch_bili_dynamic(url: str) -> tuple[str, list[str]]:
    """B 站动态（图文 / 专栏 / 转发）→ (正文, 配图列表)。

    动态不是视频，没有 BV 号，`view` 接口用不上。这里走动态详情接口：
        短链 → 302 到 m.bilibili.com/opus/<id> 或 t.bilibili.com/<id>
        → /x/polymer/web-dynamic/v1/detail?id=<id>
    公开动态返回 code=0；被删/仅粉丝可见会返回 4101152「动态不可见」。
    """
    headers = {"User-Agent": BILI_UA, "Referer": "https://www.bilibili.com/"}
    try:
        import aiohttp

        jar = aiohttp.CookieJar(unsafe=True)
        async with aiohttp.ClientSession(
            headers=headers, cookie_jar=jar, trust_env=True
        ) as session:
            dyn_id = _bili_dyn_id(url)
            if not dyn_id:
                # 短链：不跟随跳转，从 Location 里取 opus / dynamic id
                async with session.get(
                    url, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=8)
                ) as resp:
                    loc = resp.headers.get("Location", "") or ""
                dyn_id = _bili_dyn_id(loc)
            if not dyn_id:
                return "", []
            try:
                async with session.get(
                    "https://www.bilibili.com/", timeout=aiohttp.ClientTimeout(total=8)
                ) as warm:
                    await warm.read()
            except Exception:
                pass
            async with session.get(
                BILI_DYN_API + dyn_id, timeout=aiohttp.ClientTimeout(total=10)
            ) as resp:
                data = await resp.json(content_type=None)
    except Exception as exc:
        logger.info("[card_reader] B站动态接口失败（%s）: %s", type(exc).__name__, url)
        return "", []

    code = (data or {}).get("code")
    if code != 0:
        logger.info(
            "[card_reader] B站动态不可用（code=%s %s）: %s",
            code, str((data or {}).get("message"))[:30], url,
        )
        return "", []

    item = ((data.get("data") or {}).get("item")) or {}
    modules = item.get("modules") or {}
    author = modules.get("module_author") or {}
    dyn = modules.get("module_dynamic") or {}
    major = dyn.get("major") or {}
    stat = modules.get("module_stat") or {}

    # 正文：普通动态在 desc.text；专栏/opus 在 opus.summary 或 article 里
    desc_text = ((dyn.get("desc") or {}).get("text") or "").strip()
    opus = major.get("opus") or {}
    article = major.get("article") or {}
    title = (opus.get("title") or article.get("title") or "").strip()
    if not desc_text:
        desc_text = ((opus.get("summary") or {}).get("text") or "").strip()
    if not desc_text:
        desc_text = str(article.get("desc") or "").strip()

    # 配图：draw.items[].src / opus.pics[].url
    # 统一走 _clean_url：还原转义、把 http 升到 https、把 //host/x 补成 https://host/x
    images: list[str] = []
    for it in (major.get("draw") or {}).get("items") or []:
        u = _clean_url(str((it or {}).get("src") or ""))
        if u:
            images.append(u)
    for it in opus.get("pics") or []:
        u = _clean_url(str((it or {}).get("url") or ""))
        if u:
            images.append(u)
    images = [
        ("https://" + u[len("http://"):]) if u.startswith("http://") else u
        for u in images
        if u.startswith("http://") or u.startswith("https://")
    ]
    images = [u for u in images if not _is_placeholder_image(u)]

    if not (title or desc_text or images):
        return "", []

    parts = ["[网页正文] " + (title or "B站动态")]
    name = str(author.get("name") or "").strip()
    if name:
        parts.append("UP主：" + name)

    meta_bits: list[str] = []
    pub = _fmt_pubdate(author.get("pub_ts"))
    if pub:
        meta_bits.append(pub + " 发布")
    for label, key in (("赞", "like"), ("评论", "comment"), ("转发", "forward")):
        cnt = ((stat.get(key) or {}).get("count"))
        if isinstance(cnt, int) and cnt > 0:
            meta_bits.append(_fmt_view(cnt) + label)
    if meta_bits:
        parts.append(" ｜ ".join(meta_bits))

    if desc_text:
        parts.append(desc_text)

    # 先按上限截断，文本里的张数要和**实际上送的**一致。
    # 否则 max_images=0 时会写「配图 5 张」却一张都不给，max_images=2 时会写 10 张。
    kept_images = _clip_images(images, MAX_IMAGES)
    if kept_images:
        parts.append(f"[配图 {len(kept_images)} 张]")

    logger.info(
        "[card_reader] B站动态抓到 %d 字，配图 %d 张（%s）",
        len(desc_text), len(kept_images), dyn.get("major", {}).get("type") or item.get("type"),
    )
    return "\n".join(p for p in parts if p).strip(), kept_images


FWD_MAX_NODES = 60             # 合并转发最多读多少条
FWD_MAX_CHARS = 6000           # 合并转发转出来的文本上限（0 = 不限）
FWD_NEST_MAX_DEPTH = 3         # 聊天记录套聊天记录，最多再挖几层
FWD_API_CALL_LIMIT = 30        # 一次解析最多调多少回 get_forward_msg（防绕圈）


def _get_call_action(event: AstrMessageEvent):
    """拿到 OneBot 的 call_action（aiocqhttp 平台挂在 event.bot 上）。"""
    try:
        bot = getattr(event, "bot", None)
        if bot is None:
            return None
        fn = getattr(bot, "call_action", None)
        if callable(fn):
            return fn
        api = getattr(bot, "api", None)
        if api is not None:
            fn = getattr(api, "call_action", None)
            if callable(fn):
                return fn
    except Exception:
        pass
    return None


def _fwd_parse_json(raw: Any) -> Any:
    """字符串形式的 JSON 尽量解析；不是 JSON 返回 None。"""
    if not isinstance(raw, str):
        return None
    s = raw.strip().replace("&#44;", ",")
    if not s or s[0] not in "{[":
        return None
    try:
        return json.loads(s)
    except Exception:
        return None


def _fwd_multimsg_text(raw_json: Any) -> str:
    """聊天记录里夹的一条「转发聊天记录」（com.tencent.multimsg）→ 文本。"""
    parsed = raw_json if isinstance(raw_json, dict) else _fwd_parse_json(raw_json)
    if not isinstance(parsed, dict):
        return ""
    if parsed.get("app") != "com.tencent.multimsg":
        return ""
    config = parsed.get("config")
    if not isinstance(config, dict) or config.get("forward") != 1:
        return ""
    detail = (parsed.get("meta") or {}).get("detail")
    if not isinstance(detail, dict):
        return ""
    items = detail.get("news")
    if not isinstance(items, list):
        return ""
    texts: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        t = item.get("text")
        if isinstance(t, str):
            t = t.strip().replace("[图片]", "").strip()
            if t:
                texts.append(t)
    return "\n".join(texts).strip()


def _fwd_normalize_segments(raw: Any) -> list:
    """把一条消息的内容统一成「段列表」。兼容 list / 单个段 / JSON 字符串 / 纯文本。"""
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        if raw.get("type"):
            return [raw]
        # {"content": [...]} 这类包了一层的；值也可能是 JSON 字符串
        for key in ("content", "messages", "nodes", "nodeList", "message"):
            got = raw.get(key)
            if got is None:
                continue
            norm = _fwd_normalize_segments(got)
            if norm:
                return norm
        return []
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        parsed = _fwd_parse_json(s)
        if parsed is not None:
            got = _fwd_normalize_segments(parsed)
            if got:
                return got
        return [{"type": "text", "data": {"text": s}}]
    return []


def _fwd_segments_text(segments: Any) -> str:
    """把转发里一条消息的消息段拼成文本（不含嵌套转发，嵌套走异步版）。"""
    segs = _fwd_normalize_segments(segments)
    if not segs:
        return ""
    parts: list[str] = []
    for seg in segs:
        if isinstance(seg, str):
            parts.append(seg)
            continue
        if not isinstance(seg, dict):
            # 已经是 Plain/Image 之类的组件对象
            text = getattr(seg, "text", None)
            if isinstance(text, str):
                parts.append(text)
            elif type(seg).__name__ == "Image":
                parts.append("[图片]")
            continue
        stype = str(seg.get("type", "")).lower()
        data = seg.get("data") if isinstance(seg.get("data"), dict) else {}
        if stype in ("text", "plain"):
            t = data.get("text")
            if isinstance(t, str):
                parts.append(t)
        elif stype in ("image", "mface"):
            parts.append("[图片]")
        elif stype == "video":
            parts.append("[视频]")
        elif stype == "record":
            parts.append("[语音]")
        elif stype == "file":
            name = data.get("name") or data.get("file_name") or data.get("file") or "文件"
            parts.append(f"[文件:{name}]")
        elif stype == "face":
            parts.append("[表情]")
        elif stype == "at":
            qq = data.get("qq") or data.get("user_id") or ""
            name = data.get("name") or data.get("nickname") or ""
            if qq == "all":
                parts.append("@全体成员")
            elif name and name != str(qq):
                parts.append(f"@{name}")
            elif qq:
                parts.append(f"@未知用户(ID:{qq})")
        elif stype in ("forward", "forward_msg", "nodes"):
            parts.append("[嵌套聊天记录]")
        elif stype == "json":
            # 里面可能是一条「转发聊天记录」，能解就解出文字
            inner = _fwd_multimsg_text(data.get("data"))
            parts.append(inner if inner else "[卡片]")
        elif stype:
            # 未知类型不要静默丢弃，至少留个标记
            parts.append(f"[{stype}]")
    return "".join(parts).strip()


async def _fwd_nested_text(
    seg: dict,
    call_action,
    depth: int,
    images_out: list[str] | None,
    ctx: dict,
) -> str:
    """嵌套在聊天记录里的下一条聊天记录（最多再挖 FWD_NEST_MAX_DEPTH 层）。"""
    if depth <= 0 or call_action is None:
        return ""
    data = seg.get("data") if isinstance(seg.get("data"), dict) else {}

    # 情况一：内容内联（可能是 list，也可能是 JSON 字符串 / 包了一层的 dict）
    inline = None
    for key in ("content", "messages", "nodes", "nodeList", "message"):
        raw = data.get(key)
        got = _fwd_normalize_segments(raw) if raw is not None else []
        if got:
            inline = got
            break
    if inline:
        return await _render_forward_nodes_async(
            inline, call_action=call_action, depth=depth - 1,
            images_out=images_out, ctx=ctx,
        )

    # 情况二：只给 id，要再取一次
    fid = data.get("id") or data.get("message_id") or data.get("resid")
    if not fid:
        return ""
    fid = str(fid)

    cache = ctx.setdefault("cache", {})
    if fid in cache:
        # 同一条嵌套记录本次已经取过，直接复用，不再打接口
        nodes = cache[fid]
    else:
        if ctx.get("calls", 0) >= FWD_API_CALL_LIMIT:
            return "[嵌套聊天记录：接口调用次数已达上限]"
        ctx["calls"] = ctx.get("calls", 0) + 1
        nodes = None
        for params in ({"message_id": fid}, {"id": fid}):
            try:
                got = await call_action("get_forward_msg", **params)
            except Exception:
                continue
            nodes = _fwd_nodes_from_payload(got)
            if nodes:
                break
        cache[fid] = nodes

    if not nodes:
        return ""

    # 循环检测：A 里套 B、B 里又指回 A
    active = ctx.setdefault("active", set())
    if fid in active:
        return "[嵌套聊天记录：检测到循环引用，已跳过]"
    active.add(fid)
    try:
        body = await _render_forward_nodes_async(
            nodes, call_action=call_action, depth=depth - 1,
            images_out=images_out, ctx=ctx,
        )
    finally:
        active.discard(fid)
    return body


async def _render_forward_nodes_async(
    nodes: Any,
    *,
    call_action=None,
    depth: int = FWD_NEST_MAX_DEPTH,
    images_out: list[str] | None = None,
    ctx: dict | None = None,
) -> str:
    """渲染节点列表（异步版：会展开嵌套的聊天记录）。"""
    if ctx is None:
        ctx = {"calls": 0, "cache": {}, "active": set()}
    lines: list[str] = []
    count = 0
    for node in nodes or []:
        if count >= FWD_MAX_NODES:
            lines.append(f"……（共 {len(nodes)} 条，后面省略）")
            break
        segments = _fwd_normalize_segments(_fwd_node_segments(node))
        if images_out is not None and segments:
            for ref in _fwd_segments_images(segments):
                if ref not in images_out:
                    images_out.append(ref)

        text = _fwd_segments_text(segments)
        nested_parts: list[str] = []
        if segments and depth > 0:
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                if str(seg.get("type", "")).lower() not in ("forward", "forward_msg", "nodes"):
                    continue
                sub = await _fwd_nested_text(seg, call_action, depth, images_out, ctx)
                if sub:
                    nested_parts.append(sub)

        who = _fwd_sender_label(node)
        body = text
        if nested_parts:
            body = (body + "\n" if body else "") + "\n".join(
                "  " + line for n in nested_parts for line in n.splitlines()
            )
        if not body:
            continue
        lines.append(f"{who}: {body}" if who else body)
        count += 1

    out = "\n".join(lines).strip()
    if FWD_MAX_CHARS and len(out) > FWD_MAX_CHARS:
        out = out[:FWD_MAX_CHARS] + "\n……（已截断）"
    return out


def _fwd_nodes_from_payload(payload: Any) -> list:
    """从 get_forward_msg / get_msg 的返回里取出节点列表。

    实际实现差异很大，这里尽量全兼容：list、JSON 字符串、`data` 本身是 list、
    各种键名（messages / message / nodes / nodeList / content）、`type=node` 的内联。
    """
    if isinstance(payload, str):
        parsed = _fwd_parse_json(payload)
        return _fwd_nodes_from_payload(parsed) if parsed is not None else []

    if isinstance(payload, list):
        return payload

    if not isinstance(payload, dict):
        return []

    data = payload.get("data")
    if isinstance(data, list):
        return data
    if isinstance(data, str):
        parsed = _fwd_parse_json(data)
        if isinstance(parsed, list):
            return parsed
        if isinstance(parsed, dict):
            data = parsed

    for target in (data, payload):
        if not isinstance(target, dict):
            continue
        for key in ("messages", "message", "nodes", "nodeList", "content"):
            got = target.get(key)
            if isinstance(got, list):
                return got
            if isinstance(got, str):
                parsed = _fwd_parse_json(got)
                if isinstance(parsed, list):
                    return parsed
        if str(target.get("type", "")).lower() in ("node", "nodes"):
            inner = _fwd_normalize_segments(target.get("data"))
            if inner:
                return inner
    return []


def _fwd_node_sender(node: Any) -> str:
    """取转发里一条消息的发送者昵称，兼容几种节点形状。"""
    if not isinstance(node, dict):
        return ""
    holders = [node]
    inner = node.get("data")
    if isinstance(inner, dict):
        holders.append(inner)
    for holder in holders:
        sender = holder.get("sender")
        if isinstance(sender, dict):
            name = sender.get("card") or sender.get("nickname") or sender.get("name")
            if name:
                return str(name)
        # OneBot 的 node 形状：昵称直接挂在 data 上
        name = holder.get("card") or holder.get("nickname") or holder.get("name")
        if name:
            return str(name)
    return ""


def _fwd_node_sender_id(node: Any) -> str:
    """取转发里一条消息的发送者 QQ 号（聊天记录隐藏 ID 时会是空/0）。"""
    if not isinstance(node, dict):
        return ""
    holders = [node]
    inner = node.get("data")
    if isinstance(inner, dict):
        holders.append(inner)
    for holder in holders:
        sender = holder.get("sender")
        if isinstance(sender, dict):
            for key in ("user_id", "uin", "qq", "id"):
                v = sender.get(key)
                if v not in (None, "", 0, "0"):
                    return str(v)
        # node 自己的 id 可能是节点 id，不当作 QQ 号
        for key in ("user_id", "uin", "qq"):
            v = holder.get(key)
            if v not in (None, "", 0, "0"):
                return str(v)
    return ""


def _fwd_sender_label(node: Any) -> str:
    """「昵称(ID:123456)」；没有 ID 就只显示昵称，都没有返回空。"""
    name = _fwd_node_sender(node)
    uid = _fwd_node_sender_id(node)
    if uid and name:
        return f"{name}(ID:{uid})"
    if uid:
        return f"ID:{uid}"
    return name


def _fwd_node_segments(node: Any) -> Any:
    if not isinstance(node, dict):
        return None
    for key in ("message", "content", "messages"):
        if node.get(key) is not None:
            return node[key]
    inner = node.get("data")
    if isinstance(inner, dict):
        for key in ("content", "message"):
            if inner.get(key) is not None:
                return inner[key]
    return None


def _fwd_segments_images(segments: Any) -> list[str]:
    """把转发里一条消息中的图片引用取出来（优先 url，其次 path，最后 file）。"""
    segs = _fwd_normalize_segments(segments)
    if not segs:
        return []
    refs: list[str] = []
    for seg in segs:
        if not isinstance(seg, dict):
            if type(seg).__name__ == "Image":
                for attr in ("url", "file", "path"):
                    v = getattr(seg, attr, None)
                    if isinstance(v, str) and v.strip():
                        refs.append(v.strip())
                        break
            continue
        if str(seg.get("type", "")).lower() not in ("image", "mface"):
            continue
        data = seg.get("data") if isinstance(seg.get("data"), dict) else {}
        for key in ("url", "path", "file"):
            v = data.get(key)
            if isinstance(v, str) and v.strip():
                refs.append(v.strip())
                break
    return refs


def _existing_image_refs(chain: Any) -> set[str]:
    """消息链里已经挂着的图片引用（用于去重，避免和 group_chat_plus 重复挂）。"""
    refs: set[str] = set()
    for comp in chain or []:
        if not isinstance(comp, Image):
            continue
        for attr in ("file", "url", "path"):
            v = getattr(comp, attr, None)
            if isinstance(v, str) and v.strip():
                refs.add(v.strip())
    return refs


async def _resolve_forward_image(call_action, ref: str) -> str:
    r = (ref or "").strip()
    if not r:
        return ""
    if r.startswith(("http://", "https://", "base64://", "file://")):
        return r
    for params in ({"file": r}, {"file_id": r}, {"id": r}):
        try:
            data = await call_action("get_image", **params)
        except Exception:
            continue
        if isinstance(data, dict):
            inner = data.get("data") if isinstance(data.get("data"), dict) else data
            for key in ("url", "file"):
                got = inner.get(key)
                if isinstance(got, str) and got.startswith("http"):
                    return got
    return r


async def fetch_forward_text(
    event: AstrMessageEvent,
    forward_id: str,
    images_out: list[str] | None = None,
) -> str:
    """合并转发（聊天记录）→ 文本。群里/私聊都走这里。

    images_out 不为 None 时，把聊天记录里的图片引用收集进去（由调用方挂到消息上）。
    """
    fid = str(forward_id or "").strip()
    if not fid:
        return ""
    call_action = _get_call_action(event)
    if call_action is None:
        logger.info("[card_reader] 平台不支持 get_forward_msg，跳过合并转发")
        return ""

    params_list: list[dict] = [{"message_id": fid}, {"id": fid}]
    if fid.isdigit():
        params_list.extend([{"message_id": int(fid)}, {"id": int(fid)}])

    # 本次解析共用的上下文：接口调用计数、已取过的 id、正在展开的 id（防循环）
    ctx: dict = {"calls": 0, "cache": {}, "active": {fid}}

    for params in params_list:
        try:
            result = await call_action("get_forward_msg", **params)
        except Exception:
            continue
        nodes = _fwd_nodes_from_payload(result)
        ctx["cache"][fid] = nodes
        text = await _render_forward_nodes_async(
            nodes, call_action=call_action, images_out=images_out, ctx=ctx,
        )
        if text:
            if images_out:
                # 拿到 URL 才能下载；只有文件名的先用 get_image 换（0 = 不限，全换）
                for i, ref in enumerate(_clip_images(images_out, FWD_MAX_IMAGES)):
                    images_out[i] = await _resolve_forward_image(call_action, ref)
            logger.info(
                "[card_reader] 合并转发解析成功：%d 条 · %d 字 · 图片 %d 张",
                len(nodes), len(text), len(images_out or []),
            )
            return text

    # 兜底：有些实现只给 get_msg
    for params in params_list:
        try:
            result = await call_action("get_msg", **params)
        except Exception:
            continue
        nodes = _fwd_nodes_from_payload(result)
        text = await _render_forward_nodes_async(
            nodes, call_action=call_action, images_out=images_out, ctx=ctx,
        )
        if text:
            logger.info("[card_reader] 合并转发（get_msg 兜底）解析成功：%d 字", len(text))
            return text

    logger.info("[card_reader] 合并转发取不到内容（id=%s）", fid[:24])
    return ""


async def fetch_bili_meta(url: str) -> tuple[str, str]:
    """B 站：只走公开 API，返回（正文, 封面图 url）。

    B 站页面本身有反爬，直连会返回「出错啦」页面；但公开 API 只要先访问一次首页
    拿到 buvid cookie 就能调。相比 DeepSeek 渲染整页：快 20 倍，没有界面文案噪音，
    播放量也是准确的。

    封面用 API 的 pic（B 站原图），调用方拿不到时再退回卡片自带的 preview。
    """
    headers = {"User-Agent": BILI_UA, "Referer": "https://www.bilibili.com/"}
    try:
        import aiohttp

        jar = aiohttp.CookieJar(unsafe=True)
        async with aiohttp.ClientSession(
            headers=headers, cookie_jar=jar, trust_env=True
        ) as session:
            bvid = _bili_bvid(url)
            if not bvid:
                # b23 短链：不跟随跳转，只从 Location 里读 BV 号
                async with session.get(
                    url, allow_redirects=False, timeout=aiohttp.ClientTimeout(total=8)
                ) as resp:
                    loc = resp.headers.get("Location", "") or ""
                bvid = _bili_bvid(loc)
            if not bvid:
                logger.info("[card_reader] B站：链接里没有 BV 号，按动态处理 %s", url)
                return "", ""
            try:
                async with session.get(
                    "https://www.bilibili.com/", timeout=aiohttp.ClientTimeout(total=8)
                ) as warm:
                    await warm.read()          # 预热拿 buvid cookie，没有它会返回「出错啦」
            except Exception:
                pass

            # B 站风控偶尔返回 412 / 非 JSON（实测偶发），整页重试一次：
            # 重新建 session 再预热，命中率明显比原样重放高。
            data = None
            for attempt in (1, 2):
                async with session.get(
                    BILI_API + bvid, timeout=aiohttp.ClientTimeout(total=8)
                ) as resp:
                    try:
                        data = await resp.json(content_type=None)
                    except Exception as exc:
                        logger.info(
                            "[card_reader] B站接口非 JSON（%s，第 %d 次）: %s",
                            type(exc).__name__, attempt, url,
                        )
                        data = None
                if isinstance(data, dict) and data.get("code") == 0:
                    break
                if attempt == 1:
                    try:
                        async with session.get(
                            "https://www.bilibili.com/",
                            timeout=aiohttp.ClientTimeout(total=8),
                        ) as warm2:
                            await warm2.read()
                    except Exception:
                        pass
    except Exception as exc:
        logger.info("[card_reader] B站接口失败（%s）: %s", type(exc).__name__, url)
        return "", ""

    if not isinstance(data, dict) or data.get("code") != 0:
        logger.info("[card_reader] B站接口返回异常: %s", str(data)[:120])
        return "", ""

    d = data.get("data") or {}
    title = str(d.get("title") or "").strip()
    desc = str(d.get("desc") or "").strip()
    owner = str(((d.get("owner") or {}).get("name")) or "").strip()
    view = (d.get("stat") or {}).get("view")
    tname = str(d.get("tname") or "").strip()

    # 封面：pic 是 B 站原图。http 升到 https，协议相对（//host/x）也补齐
    cover = _clean_url(str(d.get("pic") or ""))
    if cover.startswith("http://"):
        cover = "https://" + cover[len("http://"):]
    if not cover.startswith("https://"):
        cover = ""
    # B 站会用 transparent.png 这类占位图当「无封面」，交给模型没有任何信息量
    if cover and _is_placeholder_image(cover):
        cover = ""

    if not (title or desc):
        return "", cover

    parts = ["[网页正文] " + (title or "")]
    if owner:
        parts.append("UP主：" + owner)
    if tname:
        parts.append("分区：" + tname)

    meta_bits: list[str] = []
    dur = _fmt_duration(d.get("duration"))
    if dur:
        meta_bits.append("时长 " + dur)
    pub = _fmt_pubdate(d.get("pubdate"))
    if pub:
        meta_bits.append(pub + " 发布")
    views = _fmt_view(view)
    if views:
        meta_bits.append(views + "播放")
    danmaku = _fmt_view((d.get("stat") or {}).get("danmaku"))
    if danmaku:
        meta_bits.append(danmaku + "弹幕")
    if meta_bits:
        parts.append(" ｜ ".join(meta_bits))

    if desc:
        parts.append(desc)
    return "\n".join(p for p in parts if p).strip(), cover


def _body_covers(desc: str, body: str) -> bool:
    """卡片摘要是不是已经被正文完整覆盖了。

    QQ 给的摘要通常是截断版（末尾带 …），正文才是全文。只要摘要开头那句能在
    正文里找到，就没必要再显示一份残缺的摘要 —— 否则同一段出现两遍。
    比较前先按 # 切开，避免「前半句 + 话题标签」因为标签写法不同而匹配不上。
    """
    d = _norm_line(desc).rstrip("…")
    b = _norm_line(body)
    if not d or not b:
        return False
    # 优先只看 # 之前那句正文。以前 head 太短时会退回**带话题标签的整段** d，
    # 那段几乎不可能在正文里出现 → 判断失效，摘要和正文重复显示。
    head = d.split("#")[0].strip("。，、,.!！?？:：;；|｜")
    if not head:
        head = d.replace("#", "")
    probe = head[:40]
    # 中文 2 个字以上就足够判断（正文本来就是同一条笔记的内容）
    return len(probe) >= 2 and probe in b


def _who(event: AstrMessageEvent) -> str:
    """日志用：这条消息来自哪个聊天、哪个人。

    群聊显示「群<群号>」，私聊显示「私聊」；后面跟发送者昵称和 QQ 号。
    加这个是为了排查时能分清「同一条卡片在群里和私聊各发了一次」
    和「同一条消息被处理了两次」——以前这两种情况在日志里长得一模一样。
    """
    gid = ""
    try:
        gid = str(getattr(event.message_obj, "group_id", "") or "")
    except Exception:
        pass
    chat = ("群" + gid) if gid else "私聊"

    name = ""
    sid = ""
    try:
        sid = str(event.get_sender_id() or "")
    except Exception:
        pass
    try:
        raw_name = event.get_sender_name()
        name = str(raw_name) if raw_name else ""
    except Exception:
        pass

    person = f"{name}({sid})" if name else f"({sid})"
    return f"{chat} / {person}"


def _cache_key(url: str) -> str:
    """缓存 key 用内容 id，而不是完整 URL。

    同一条小红书笔记换个 xsec_token 就是另一条 URL，按 URL 缓存等于没缓存；
    B 站短链也有各种分享参数。取不到 id 才退回完整 URL。
    """
    try:
        nid = _xhs_note_id(url)
        if nid:
            return "xhs:" + nid
        bv = _bili_bvid(url)
        if bv:
            return "bili:" + bv
    except Exception:
        pass
    return url


async def fetch_page(url: str, key: str, timeout: int = FETCH_TIMEOUT) -> str:
    """调用 DeepSeek fetch 接口抓网页正文；失败返回空串，绝不抛异常。

    B 站这类页面要服务端渲染，首次偶尔会超过 10 秒。超时后**再试一次**
    （同样 10 秒）——实测第二次基本是命中对方缓存，几毫秒就回来。
    超时不重试会白丢一次正文；返回 404/403 则不重试，那种重试也没用。
    """
    now = time.time()
    ckey = _cache_key(url)
    cached = _CACHE.get(ckey)
    if cached and now - cached[0] < CACHE_TTL:
        return cached[1]

    data = None
    for attempt in range(1 + FETCH_RETRY):
        t0 = time.time()
        try:
            import aiohttp

            async with aiohttp.ClientSession(trust_env=True) as session:
                async with session.post(
                    "https://api.deepseek.com/v1/tools/fetch",
                    json={"url": url},
                    headers={
                        "Authorization": "Bearer " + key,
                        "Content-Type": "application/json",
                    },
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as resp:
                    if resp.status != 200:
                        logger.info("[card_reader] 抓取返回 %s（不重试）: %s", resp.status, url)
                        return ""
                    data = await resp.json()
            break
        except (asyncio.TimeoutError, TimeoutError):
            logger.info(
                "[card_reader] 抓取超时 %.1fs（第 %d/%d 次）: %s",
                time.time() - t0, attempt + 1, 1 + FETCH_RETRY, url,
            )
        except Exception as exc:
            # 注意：超时类异常的 str() 是空的，只打 exc 会得到「抓取失败 url: 」
            logger.info(
                "[card_reader] 抓取失败（%s，第 %d/%d 次）: %s",
                type(exc).__name__, attempt + 1, 1 + FETCH_RETRY, url,
            )
    if data is None:
        return ""

    content = str(data.get("content") or "").strip()
    if not content:
        return ""

    title = str(data.get("title") or "").strip()
    head = "[网页正文] " + (title + "\n" if title else "")
    text = (head + _clip(content, FETCH_MAX_CHARS)).strip()

    # 写入缓存，超过上限就淘汰最早的一条（长跑不吃内存）
    if len(_CACHE) >= CACHE_MAX:
        try:
            oldest = min(_CACHE.items(), key=lambda kv: kv[1][0])[0]
            _CACHE.pop(oldest, None)
        except Exception:
            _CACHE.clear()
    _CACHE[ckey] = (now, text, [])
    return text


def _is_xhs(url: str) -> bool:
    host = _host_of(url)
    return any(host == h or host.endswith("." + h) for h in XHS_HOSTS)


def _xhs_note_region(html: str, note_id: str = "") -> str:
    """尽量把范围缩到「这篇笔记」的数据块里。

    整页里还有推荐位、评论、用户资料，它们也可能带 `"desc"` 字段。
    直接在全页里取第一个 desc，会拿到别人的描述（实测会串）。
    优先用笔记 id 定位（最准），其次用 `noteDetailMap` / `noteData` 这类标记。
    """
    if note_id:
        i = html.find(note_id)
        if i >= 0:
            return html[i:i + 60000]
    for marker in ('"noteDetailMap"', '"noteData"', '"noteDetail"'):
        i = html.find(marker)
        if i >= 0:
            return html[i:i + 60000]
    return html


def _xhs_unescape_json_str(raw: str) -> str:
    """把正则抠出来的 JSON 字符串片段还原成真实文本。"""
    try:
        return json.loads('"' + raw + '"')
    except Exception:
        return raw


def _pick_from_xhs_html(html: str, note_id: str = "") -> str:
    """从小红书 SSR 页面里抠出笔记正文。

    页面把数据塞在 window.__INITIAL_STATE__ 里，但里面含 undefined/NaN，
    不是合法 JSON，所以先用正则粗取，取不到再尝试修补后整体解析。
    """
    if not html:
        return ""

    title = ""
    desc = ""

    # 方式一：正则直接抠。先只在「笔记数据块」里找，避免命中推荐位/评论的 desc；
    # 找不到再退回整页（兼容页面结构变化）。
    region = _xhs_note_region(html, note_id)
    m = re.search(r'"desc"\s*:\s*"((?:[^"\\]|\\.){1,20000})"', region)
    if not m and region is not html:
        m = re.search(r'"desc"\s*:\s*"((?:[^"\\]|\\.){1,20000})"', html)
    if m:
        desc = _xhs_unescape_json_str(m.group(1))

    m2 = re.search(r'"title"\s*:\s*"((?:[^"\\]|\\.){1,2000})"', region)
    if not m2 and region is not html:
        m2 = re.search(r'"title"\s*:\s*"((?:[^"\\]|\\.){1,2000})"', html)
    if m2:
        title = _xhs_unescape_json_str(m2.group(1))

    # 方式二：修掉 undefined 之后整体解析（正则漏网时兜底）。
    # 注意：结尾可能有 `;`，所以 `\}\s*;?\s*</script>`；且 `_walk` 产出的是
    # dict[str, list[str]]，取值要取第一个元素，不能当字符串直接用。
    if not (title and desc):
        m3 = re.search(
            r"window\.__INITIAL_STATE__\s*=\s*(\{.*\})\s*;?\s*</script>", html, re.S)
        if m3:
            raw = m3.group(1).replace("undefined", "null")
            try:
                data = json.loads(raw)
                sink = _candidates(data)
                if not title:
                    title = (sink.get("title") or [""])[0]
                if not desc:
                    desc = (sink.get("desc") or [""])[0]
            except Exception:
                pass

    if not (title or desc):
        return ""

    lines = ["[小红书正文]"]
    if title and title not in desc:
        lines.append("标题：" + title.strip())
    if desc:
        lines.append(desc.strip())
    return _clip("\n".join(lines).strip(), FETCH_MAX_CHARS)


def _xhs_note_id(url: str) -> str:
    """从 URL 里取笔记 ID，用于校验抓回来的页面是不是同一篇。"""
    m = re.search(r"/(?:explore|discovery/item|item)/([0-9a-fA-F]{16,})", url or "")
    return m.group(1) if m else ""


def _xhs_token(url: str) -> str:
    """从卡片 URL 里取 xsec_token（授权凭证）。"""
    m = re.search(r"[?&]xsec_token=([^&#]+)", url or "")
    return m.group(1) if m else ""


def _xhs_img_key(url: str) -> str:
    """取图片的「文件名」当去重键。

    同一张图在 xhscdn 上有多个镜像地址：目录里的 hash 不一样，结尾文件名一样，例如
        /202611182305/514baad8.../1040g008327n41hn26i00
        /202611182305/5fb0e170.../1040g008327n41hn26i00
    按完整 URL 去重会把同一张图当成两张，按结尾文件名才不会重复。
    """
    try:
        from urllib.parse import urlparse

        name = (urlparse(url).path or "").rsplit("/", 1)[-1]
    except Exception:
        name = (url or "").rsplit("/", 1)[-1]
    return name.split("!", 1)[0].lower()


def _clip_images(images: list[str], limit: int) -> list[str]:
    """按上限截断配图。语义（三条路径统一）：

        0  = 不读（返回空）
        -1 = 不限（全部返回）
        n>0 = 最多 n 张
    """
    if limit is None:
        return list(images)
    limit = int(limit)
    if limit == 0:
        return []
    if limit < 0:
        return list(images)
    return list(images[:limit])


def _xhs_images(html: str, limit: int = XHS_IMAGE_CACHE_MAX) -> list[str]:
    """从 SSR 页面里抽笔记配图（按笔记顺序，最多 limit 张）。

    页面里每张图会同时出现 urlDefault / url 等多个字段，同一张图还有不同 CDN 镜像，
    所以按 _xhs_img_key() 的文件名去重，否则一张图会被当成两三张塞给模型。

    页面里的图片地址是转义过的，形如：
        "url":"http:\\u002F\\u002Fsns-webpic-qc.xhscdn.com\\u002F2026...!nd_dft_wlteh_webp_3"
    所以要先还原转义，再统一升到 https。
    """
    urls: list[str] = []
    seen: set[str] = set()
    for m in re.finditer(r'"(?:urlDefault|url)"\s*:\s*"([^"]{20,600})"', html):
        u = m.group(1).replace("\\u002F", "/").replace("\\/", "/")
        if not u.startswith("http"):
            continue
        if u.startswith("http://"):
            u = "https://" + u[len("http://"):]
        if not any(k in u for k in ("sns-webpic", "ci.xiaohongshu", "sns-img")):
            continue
        if any(k in u for k in ("avatar", "user/profile", "undefined")):
            continue
        key = _xhs_img_key(u) or u
        if key in seen:
            continue
        seen.add(key)
        urls.append(u)
        if limit > 0 and len(urls) >= limit:
            break
    return urls

# 小红书长连接：cookie 预热一次就复用，不必每张卡片都重新访问首页
_XHS_STATE: dict[str, Any] = {"session": None, "warmed": False}


def _xhs_reset() -> None:
    """丢掉当前复用的小红书会话（出错或事件循环换了的时候）。"""
    sess = _XHS_STATE.get("session")
    _XHS_STATE["session"] = None
    _XHS_STATE["warmed"] = False
    if sess is not None:
        try:
            asyncio.create_task(sess.close())
        except Exception:
            pass


async def _xhs_session():
    """拿到（必要时新建）小红书会话，并确保已经预热过 cookie。

    没有 a1 cookie 时笔记页必然 404，所以第一次要访问一下首页。预热成功后
    一直复用同一个会话；预热失败则下次再试。
    """
    import aiohttp

    sess = _XHS_STATE.get("session")
    if sess is None or sess.closed:
        sess = aiohttp.ClientSession(
            headers={
                "User-Agent": XHS_UA,
                "Referer": "https://www.xiaohongshu.com/",
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh-Hans;q=0.9",
            },
            cookie_jar=aiohttp.CookieJar(unsafe=True),
            trust_env=True,
        )
        _XHS_STATE["session"] = sess
        _XHS_STATE["warmed"] = False

    if not _XHS_STATE["warmed"]:
        jar = sess.cookie_jar
        for path in ("/", "/explore"):
            if len(jar) > 0:
                break
            try:
                async with sess.get(
                    "https://www.xiaohongshu.com" + path,
                    timeout=aiohttp.ClientTimeout(total=8),
                ) as warm:
                    await warm.read()
            except Exception as exc:
                logger.info(
                    "[card_reader] 小红书预热失败(%s): %s", path, type(exc).__name__
                )
        _XHS_STATE["warmed"] = len(jar) > 0
        logger.info("[card_reader] 小红书预热 cookie 数: %s", len(jar))
    return sess


async def fetch_xhs(url: str) -> tuple[str, list[str]]:
    """抓小红书笔记正文和多图。

    实测要点（缺一不可）：
    1. 必须用 /discovery/item/<id> 路径，/explore/ 会 302 跳走
    2. 必须先访问首页拿到 a1 cookie，否则笔记页直接返回 404
    3. 手机 UA + Referer
    4. URL 只用 id + xsec_token 重建，卡片里那串杂乱参数带进来反而容易触发 404
    """
    now = time.time()
    ckey = _cache_key(url)
    cached = _CACHE.get(ckey)
    if cached and now - cached[0] < CACHE_TTL:
        return cached[1], list(cached[2])

    note_id = _xhs_note_id(url)
    token = _xhs_token(url)
    if not note_id or not token:
        logger.info("[card_reader] 小红书链接缺少 id 或 token，跳过")
        return "", []

    req_url = (
        "https://www.xiaohongshu.com/discovery/item/%s?xsec_token=%s&xsec_source=app_share"
        % (note_id, token)
    )

    try:
        import aiohttp

        session = await _xhs_session()
        async with session.get(
            req_url, timeout=aiohttp.ClientTimeout(total=XHS_TIMEOUT)
        ) as resp:
            status = resp.status
            final_url = str(resp.url)
            html = await resp.text()
    except Exception as exc:
        logger.info("[card_reader] 小红书抓取失败（%s）: %s", type(exc).__name__, exc)
        _xhs_reset()
        return "", []

    if status != 200:
        logger.info("[card_reader] 小红书返回 %s", status)
        return "", []

    # 笔记不可见时会跳 /404/，页面里塞的是"推荐笔记"，必须挡掉
    if "/404/" in final_url or "error_code=" in final_url:
        logger.info("[card_reader] 小红书跳转到 404 页（笔记不可见或 token 失效）")
        return "", []

    if note_id not in html:
        logger.info("[card_reader] 页面里没有目标笔记 %s", note_id)
        return "", []

    text = _pick_from_xhs_html(html, note_id)
    if not text:
        # 常见原因是「需要登录」或「笔记已删除/私密」，日志里给个线索，省得每次都要翻页面
        hint = ""
        low = html.lower()
        if "登录" in html or "login" in low:
            hint = "（疑似需要登录）"
        elif "不存在" in html or "已删除" in html or "私密" in html:
            hint = "（疑似已删除或私密）"
        logger.info("[card_reader] 小红书页面 %d 字节，未解析出正文%s", len(html), hint)
        return "", []

    # 抓多少张（缓存用，取用时再按 MAX_IMAGES 截）：
    #   MAX_IMAGES == 0  → 不抓（不读图）
    #   MAX_IMAGES  < 0  → 传 -1 给 _xhs_images，页面有多少抓多少（-1 = 不限）
    #   MAX_IMAGES  > 0  → 至少够用，再多留缓存余量
    if MAX_IMAGES == 0:
        img_limit = 0
    elif MAX_IMAGES < 0:
        img_limit = -1
    else:
        img_limit = max(XHS_IMAGE_CACHE_MAX, MAX_IMAGES)
    images = _xhs_images(html, img_limit) if img_limit != 0 else []
    logger.info("[card_reader] 小红书正文抓到 %d 字，配图 %d 张", len(text), len(images))
    if len(_CACHE) >= CACHE_MAX:
        try:
            oldest = min(_CACHE.items(), key=lambda kv: kv[1][0])[0]
            _CACHE.pop(oldest, None)
        except Exception:
            _CACHE.clear()
    _CACHE[ckey] = (now, text, images)
    return text, images


def _apply_config(cfg: dict) -> None:
    """把插件配置（_conf_schema.json）覆盖到模块级常量上。

    好处是面板里改完即时生效，不用改代码；没配的项保持当前默认值。
    """
    global FETCH_ENABLED, FETCH_TIMEOUT, FETCH_RETRY, FETCH_MAX_CHARS
    global FETCH_GROUPS, CACHE_TTL, CACHE_MAX, SKIP_FETCH_HOSTS
    global ATTACH_IMAGE, MAX_IMAGES, MAX_FIELD_LEN, DUMP_RAW
    global FWD_MAX_IMAGES, QUOTE_MAX_IMAGES

    def as_bool(v):
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("1", "true", "yes", "on")

    def as_int(v):
        try:
            return int(v)
        except (TypeError, ValueError):
            return None

    def as_list(v):
        if isinstance(v, (list, tuple)):
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str):
            return [x.strip() for x in v.replace("，", ",").split(",") if x.strip()]
        return []

    if "fetch_enabled" in cfg:
        FETCH_ENABLED = as_bool(cfg["fetch_enabled"])
    if "fetch_timeout" in cfg:
        n = as_int(cfg["fetch_timeout"])
        if n and n > 0:
            FETCH_TIMEOUT = n
    if "fetch_retry" in cfg:
        n = as_int(cfg["fetch_retry"])
        if n is not None and 0 <= n <= 3:
            FETCH_RETRY = n
    if "fetch_max_chars" in cfg:
        n = as_int(cfg["fetch_max_chars"])
        if n is not None and n >= 0:
            FETCH_MAX_CHARS = n
    if "fetch_groups" in cfg:
        FETCH_GROUPS = set(as_list(cfg["fetch_groups"]))
    if "cache_ttl" in cfg:
        n = as_int(cfg["cache_ttl"])
        if n and n > 0:
            CACHE_TTL = n
    if "cache_max" in cfg:
        n = as_int(cfg["cache_max"])
        if n and n > 0:
            CACHE_MAX = n
    if "skip_fetch_hosts" in cfg:
        hosts = _norm_host_list(as_list(cfg["skip_fetch_hosts"]))
        if hosts:
            SKIP_FETCH_HOSTS = tuple(hosts)
    if "attach_image" in cfg:
        ATTACH_IMAGE = as_bool(cfg["attach_image"])
    if "max_images" in cfg:
        n = as_int(cfg["max_images"])
        if n is not None and n >= -1:
            MAX_IMAGES = n          # 0=不读，-1=不限，n=上限
    if "fwd_max_images" in cfg:
        n = as_int(cfg["fwd_max_images"])
        if n is not None and n >= -1:
            FWD_MAX_IMAGES = n      # 0=不读，-1=不限，n=上限
    if "quote_max_images" in cfg:
        n = as_int(cfg["quote_max_images"])
        if n is not None and n >= -1:
            QUOTE_MAX_IMAGES = n    # 0=不读，-1=不限，n=上限
    if "max_field_len" in cfg:
        n = as_int(cfg["max_field_len"])
        if n is not None and n >= 0:
            MAX_FIELD_LEN = n
    if "dump_raw" in cfg:
        DUMP_RAW = as_bool(cfg["dump_raw"])

    # 三个图片上限任意一个变了，就清掉内容缓存：
    # max_images=0 时抓取阶段不抓图，缓存里是空图列表；改大后不清缓存会在 TTL 内继续用旧的
    global _IMG_LIMITS_SEEN
    seen = (MAX_IMAGES, FWD_MAX_IMAGES, QUOTE_MAX_IMAGES)
    if _IMG_LIMITS_SEEN is not None and seen != _IMG_LIMITS_SEEN:
        _CACHE.clear()
    _IMG_LIMITS_SEEN = seen


def _image_ref(comp: Any) -> str:
    """取一个 Image 组件的引用（优先 file，其次 url）。"""
    return str(getattr(comp, "file", "") or getattr(comp, "url", "") or "").strip()


def _dedupe_images_across_chains(event: AstrMessageEvent) -> int:
    """最后兜一道：同一个图片 URL 在**所有**链里只保留第一次出现。

    图片可能来自不同通路（主链卡片、主链聊天记录、引用图片、引用卡片、引用聊天记录），
    各条通路分别算过上限，但跨通路仍可能撞同一个 URL
    （例如同一条转发既被引用又被转发）。AstrBot 最终是按**下载后的文件路径**去重的，
    同一 URL 下两次下载文件名不同，拦不住 —— 所以必须在这里按 URL 去重。
    """
    msg = getattr(getattr(event, "message_obj", None), "message", None)
    if not isinstance(msg, list):
        return 0
    seen: set[str] = set()
    removed = 0
    keep_main: list = []
    for comp in msg:
        if isinstance(comp, Image):
            ref = _image_ref(comp)
            if ref and ref in seen:
                removed += 1
                continue
            if ref:
                seen.add(ref)
            keep_main.append(comp)
        elif isinstance(comp, Reply):
            try:
                inner = comp.chain or []
            except Exception:
                inner = []
            if isinstance(inner, list) and any(isinstance(c, Image) for c in inner):
                kept: list = []
                for c in inner:
                    if isinstance(c, Image):
                        ref = _image_ref(c)
                        if ref and ref in seen:
                            removed += 1
                            continue
                        if ref:
                            seen.add(ref)
                    kept.append(c)
                try:
                    comp.chain = kept
                except Exception:
                    pass
            keep_main.append(comp)
        else:
            keep_main.append(comp)
    if removed:
        try:
            event.message_obj.message = keep_main
        except Exception:
            pass
        logger.info("[card_reader] 跨通路去重：移除重复图片 %d 张 [%s]", removed, _who(event))
    return removed


@register("card_reader", "local", "卡片转文字 + 抓正文 + 保留配图", "1.7.20")
class CardReader(Star):
    def __init__(self, context: Context, config: dict | None = None):
        super().__init__(context)
        self.config = config or {}
        _apply_config(self.config)
        self._warn_quoted_fallback()

    def _warn_quoted_fallback(self) -> None:
        """提醒：AstrBot 自己还有一层「引用图片兜底提取」，能绕过本插件的开关。

        我们清空 Reply.chain 里的图片后，AstrBot 会走 fallback：
        按 reply id 重新去取引用消息的图片，上限是它的
        provider_settings.max_quoted_fallback_images（线上默认 20）。
        所以要真正「不读引用图」，得把这个值也设成 0 —— 这属于 AstrBot 全局配置，
        插件没法改，只能在启动时提示一句。
        """
        if ATTACH_IMAGE and QUOTE_MAX_IMAGES != 0 and FWD_MAX_IMAGES != 0:
            return
        try:
            cfg = self.context.get_config() or {}
            raw = (cfg.get("provider_settings") or {}).get("max_quoted_fallback_images")
            limit = int(raw) if raw is not None else 20
        except Exception:
            limit = 20
        if limit > 0:
            logger.info(
                "[card_reader] 注意：本插件已限制引用/聊天记录图片"
                "（attach_image=%s / quote_max_images=%d / fwd_max_images=%d），"
                "但 AstrBot 的 max_quoted_fallback_images=%d 会兜底重新抓取引用图片；"
                "要彻底关闭请在 AstrBot 全局配置里把它设为 0",
                ATTACH_IMAGE, QUOTE_MAX_IMAGES, FWD_MAX_IMAGES, limit,
            )

    async def terminate(self) -> None:
        """插件被卸载/重载时，关掉复用的那个小红书会话，避免连接泄漏。"""
        sess = _XHS_STATE.get("session")
        _XHS_STATE["session"] = None
        _XHS_STATE["warmed"] = False
        if sess is not None:
            try:
                await sess.close()
            except Exception:
                pass

    def _deepseek_key(self) -> str:
        """取 DeepSeek API Key。

        AstrBot 里这项是**列表**（可配多个 key），但配置被手改成字符串时，
        直接 `keys[0]` 会取到第一个**字符**（"sk-xxx" → "s"），等于所有抓取都用错 key。
        这里把字符串也当单个 key 处理。
        """
        try:
            cfg = self.context.get_config() or {}
            keys = (cfg.get("provider_settings") or {}).get("websearch_deepseek_key")
            if isinstance(keys, str):
                return keys.strip()
            if isinstance(keys, (list, tuple)):
                for k in keys:
                    if isinstance(k, str) and k.strip():
                        return k.strip()
            return ""
        except Exception:
            return ""

    def _group_allowed(self, event: AstrMessageEvent) -> bool:
        if not FETCH_GROUPS:
            return True
        gid = str(getattr(event.message_obj, "group_id", "") or "")
        return gid in FETCH_GROUPS

    async def _convert(self, comp: Json, event: AstrMessageEvent) -> list:
        """把一张卡片转换成 [Plain, Image?] 组件列表。"""
        card_data = getattr(comp, "data", None)
        if DUMP_RAW:
            try:
                raw = json.dumps(card_data, ensure_ascii=False)
            except Exception:
                raw = str(card_data)
            logger.info("[card_reader] 原始卡片: %s", raw[:700])

        sink = _candidates(card_data)
        text = card_to_text(card_data)
        if not text:
            # 只有图、没有标题/摘要/链接的卡片（表情包、图片分享）：
            # 以前直接返回空，卡片原样留着 → 模型只看到 [Json]，图也丢了。
            # 现在：max_images 允许读图就发图；不读也留个文字标记，别让模型看到 [Json]。
            cover = extract_image(card_data, sink)
            if ATTACH_IMAGE and cover and _clip_images([cover], MAX_IMAGES):
                logger.info(
                    "[card_reader] 卡片无文字但有配图，只发图 [%s]", _who(event)
                )
                return [Plain(text="[图片卡片]"), Image(file=cover)]
            if cover:
                return [Plain(text="[图片卡片]")]
            return []
        url = extract_url(card_data, sink)
        body = ""
        note_images: list[str] = []
        bili_cover = ""            # B 站 API 的原图封面，优先于卡片预览图
        dyn_images: list[str] = []  # B 站动态的配图（动态没有封面概念，直接多图）
        if FETCH_ENABLED and url and self._group_allowed(event):
            # 各抓取函数内部都有 try/except，但**不能假设**它们一定不抛：
            # 一旦抛出去，整条消息的转换都会失败，模型就只能看到 [Json]。
            # 这里逐条兜住，失败就退回「只用卡片自带的文字」。
            try:
                if _is_xhs(url):
                    body, note_images = await fetch_xhs(url)   # 小红书：正文 + 多图
                elif _is_bili(url):
                    # B 站：只走公开 API。实测 DeepSeek 渲染一页要 10 秒，还带一堆
                    # 界面文案和错的播放量；API 0.5 秒就能拿到标题/UP主/完整简介/播放量
                    body, bili_cover = await fetch_bili_meta(url)
                    if not body:
                        # 没有 BV 号 = 不是视频，可能是动态 / 专栏 / opus
                        body, dyn_images = await fetch_bili_dynamic(url)
                elif not _skip_host(url):
                    key = self._deepseek_key()
                    if key:
                        body = await fetch_page(url, key)      # 其它站点走 DeepSeek
            except Exception as exc:
                logger.info(
                    "[card_reader] 抓取异常，退回卡片文字（%s）: %s [%s]",
                    type(exc).__name__, url, _who(event),
                )
                body, note_images, bili_cover, dyn_images = "", [], "", []
            if body:
                # 正文里和卡片标题重复的行去掉（B 站标题在正文里又出现一次）。
                # 注意：不拿卡片「摘要」当去重依据 —— QQ 的摘要是截断版，拿它去比
                # 会把正文里完整的那句当成重复删掉（小红书就踩过这个坑）。
                title_val = _pick(card_data, sink, ("title",))
                seeds = [
                    title_val,
                    _pick(card_data, sink, ("prompt",)),
                    _pick(card_data, sink, ("tag",)),
                ]
                raw_body = body
                body = _dedupe_body(body, seeds)
                if body:
                    desc_val = _pick(card_data, sink, ("desc", "summary"))
                    # 卡片摘要已被正文覆盖时就不再显示，避免同一段出现两遍且残缺
                    text = card_to_text(
                        card_data, include_desc=not _body_covers(desc_val, body)
                    )
                    text = text + "\n" + body
                logger.info(
                    "[card_reader] 正文 %d 字（去重后 %d 字）[%s] %s",
                    len(raw_body), len(body), _who(event), url[:100],
                )

        out: list = [Plain(text=text)]

        if ATTACH_IMAGE and MAX_IMAGES != 0:
            # 优先用笔记里的图（多图笔记能带出真正的内容图），没有才退回封面。
            # 笔记图已经按图片 id 去重过，而卡片封面就是笔记第一张，所以有笔记图时
            # 不再追加封面——否则同一张图会出现两遍。
            # B 站卡片：封面优先用 API 的 pic（原图），拿不到才用卡片 preview（QQ 缩略图）。
            # 配图优先级：小红书笔记图 > B 站动态配图 > B 站视频封面 > 卡片 preview
            # MAX_IMAGES：0=不读（前面已挡掉），-1=不限，n=上限
            candidates = _clip_images(note_images, MAX_IMAGES) if note_images else []
            if not candidates and dyn_images:
                candidates = _clip_images(dyn_images, MAX_IMAGES)
            if not candidates:
                cover = bili_cover or extract_image(card_data, sink)
                if cover:
                    candidates = _clip_images([cover], MAX_IMAGES)
            # 占位图（transparent.png 之类）不交给模型，也不占名额
            candidates = [u for u in candidates if not _is_placeholder_image(u)]
            for img in candidates:
                try:
                    out.append(Image(file=img))
                    logger.info("[card_reader] 附带配图: %s", img[:100])
                except Exception as exc:
                    logger.info("[card_reader] 配图组件创建失败: %s", exc)

        return out

    async def _rewrite_quote(self, event: AstrMessageEvent, reply) -> tuple[list, bool]:
        """处理「引用」里那条被引用的消息，返回需要挂到当前消息上的图片。

        两种情形：
        1. 引用的是**卡片**：适配器把原消息放进 Reply.chain（里面是 Json），
           而 AstrBot 的引用解析只认文字 → 模型看到空的 <Quoted Message>。
           这里把 Json 换成 Plain（+Image）并同步 message_str。
        2. 引用的是**图片**：Reply.chain 里是 Image，message_str 是空串，
           group_chat_plus 只会打印「(无法获取引用内容)」，图片本身也进不了请求。
           这里把图片原样返回，由调用方挂到当前消息上，当作普通图片处理
           （这条路径本机实测可用：直接发图她能看见）。
        """
        inner = getattr(reply, "chain", None) or []
        images: list = []

        # 情形 0：引用合并转发（聊天记录）
        if isinstance(inner, list) and any(
            isinstance(c, (Forward, Nodes)) for c in inner
        ):
            text_parts: list[str] = []
            fwd_refs: list[str] = []
            for comp in inner:
                if isinstance(comp, Forward):
                    try:
                        got = await fetch_forward_text(
                            event, getattr(comp, "id", ""), images_out=fwd_refs
                        )
                    except Exception as exc:
                        logger.info(
                            "[card_reader] 引用聊天记录解析异常（%s）[%s]",
                            type(exc).__name__, _who(event),
                        )
                        got = ""
                    if got:
                        text_parts.append(got)
                elif isinstance(comp, Nodes):
                    try:
                        got = await _render_forward_nodes_async(
                            [n.toDict() if hasattr(n, "toDict") else n for n in comp.nodes],
                            call_action=_get_call_action(event),
                            images_out=fwd_refs,
                        )
                    except Exception as exc:
                        logger.info(
                            "[card_reader] 引用合并转发解析异常（%s）[%s]",
                            type(exc).__name__, _who(event),
                        )
                        got = ""
                    if got:
                        text_parts.append(got)
            if text_parts:
                quoted = "\n".join(text_parts).strip()
                # 和主链那条通路保持一致，带上 [聊天记录] 前缀，模型才知道这是转发内容
                if quoted:
                    quoted = "[聊天记录]\n" + quoted
                try:
                    reply.message_str = quoted
                except Exception:
                    pass
                # 关键：Reply.chain 里留着 Forward，AstrBot 的引用解析会读到
                # "[Forward Message]" 占位符并优先用它，把我们写的文本顶掉。
                # 所以要把 chain 里的 Forward/Nodes 换成 Plain。
                try:
                    reply.chain = [
                        Plain(text=quoted)
                        if isinstance(c, (Forward, Nodes))
                        else c
                        for c in inner
                    ]
                except Exception:
                    pass
                logger.info(
                    "[card_reader] 引用里的聊天记录已转文本（%d 字 · 图 %d 张）[%s]",
                    len(quoted), len(fwd_refs), _who(event),
                )
            # 聊天记录里的图片也放进 Reply.chain（和引用图片同一套思路）：
            #   1. AstrBot 会从 chain 里读图，模型照样看得到；
            #   2. chain 里有 Image 时，AstrBot 就不会走「按 reply id 重新抓引用图片」的
            #      fallback —— 否则聊天记录里的图会被再抓一遍，和主链那份重复。
            # FWD_MAX_IMAGES：0=不读，-1=不限，n=上限
            already = _existing_image_refs(getattr(event.message_obj, "message", None))
            for ref in (_clip_images(fwd_refs, FWD_MAX_IMAGES) if ATTACH_IMAGE else []):
                if ref in already:
                    continue
                images.append(Image(file=ref))
                already.add(ref)
            if images:
                try:
                    reply.chain = list(reply.chain or []) + images
                except Exception:
                    pass
            return [], True

        # 情形 2：引用图片
        if isinstance(inner, list) and any(isinstance(c, Image) for c in inner) \
                and not any(isinstance(c, Json) for c in inner):
            all_imgs = [c for c in inner if isinstance(c, Image)]
            # QUOTE_MAX_IMAGES：0=不读（只留文字占位），-1=不限，n=上限
            images = _clip_images(all_imgs, QUOTE_MAX_IMAGES) if ATTACH_IMAGE else []
            # 关键：引用图片也会被 AstrBot 从 Reply.chain 里读走，只清主链不够。
            # 这里把 chain 里的 Image 也削到允许的数量（关闭时全删），否则
            # attach_image=False 或 quote_max_images=0 都会被 chain 绕过。
            keep_ids = {id(c) for c in images}
            try:
                reply.chain = [
                    c for c in inner
                    if not isinstance(c, Image) or id(c) in keep_ids
                ]
            except Exception:
                pass
            note = f"[引用图片 {len(all_imgs)} 张]" if len(all_imgs) > 1 else "[引用图片]"
            try:
                reply.message_str = note
            except Exception:
                pass
            logger.info(
                "[card_reader] 引用里发现 %d 张图片，保留 %d 张在引用链 [%s]",
                len(all_imgs), len(images), _who(event),
            )
            # 注意：**不要**再把 images 挂到主链。
            # AstrBot 会把主链图片和 Reply.chain 图片各下载一次（临时文件名不同），
            # 最后的去重是按文件路径做的，同一张图会被当成两张送给模型 —— 白花一倍视觉 token。
            # 只留在 reply.chain 就够了，AstrBot 会从那里读。
            return [], True

        # 情形 1：引用卡片
        try:
            if not isinstance(inner, list) or not any(isinstance(c, Json) for c in inner):
                return [], False

            # 被引用的消息里可能既有卡片又有独立的图片（卡片 + 图片混发）。
            # 独立那张属于「引用图片」，要受 quote_max_images 管；卡片自己带的图由
            # max_images 管。这里先算出独立图片允许留几张，构建时据此过滤。
            pre_images = [c for c in inner if isinstance(c, Image)]
            keep_pre = _clip_images(pre_images, QUOTE_MAX_IMAGES) if ATTACH_IMAGE else []
            keep_pre_ids = {id(c) for c in keep_pre}

            new_inner: list = []
            changed = False
            for comp in inner:
                if isinstance(comp, Image):
                    # 独立图片：只保留允许的数量
                    if id(comp) in keep_pre_ids:
                        new_inner.append(comp)
                    else:
                        changed = True
                    continue
                if not isinstance(comp, Json):
                    new_inner.append(comp)
                    continue
                try:
                    converted = await self._convert(comp, event)
                except Exception as exc:
                    # 单张卡片出错不能拖垮整条引用
                    logger.info(
                        "[card_reader] 引用卡片转换异常（%s）[%s]",
                        type(exc).__name__, _who(event),
                    )
                    converted = []
                if converted:
                    new_inner.extend(converted)
                    changed = True
                else:
                    new_inner.append(comp)
            if not changed:
                return [], False

            reply.chain = new_inner
            rebuilt = " ".join(
                c.text for c in new_inner
                if isinstance(c, Plain) and getattr(c, "text", None)
            ).strip()
            if rebuilt:
                try:
                    reply.message_str = rebuilt
                except Exception:
                    pass
            logger.info(
                "[card_reader] 引用里的卡片已转文本（%d 字 · %s 张图）[%s]",
                len(rebuilt), len([c for c in new_inner if isinstance(c, Image)]),
                _who(event),
            )
            return [], True
        except Exception as exc:
            logger.info("[card_reader] 处理引用卡片失败: %s", exc)
            return [], False

    @filter.event_message_type(filter.EventMessageType.ALL)
    async def rewrite_cards(self, event: AstrMessageEvent):
        """把消息链里的 Json 段（QQ 分享卡片）改写成纯文本，必要时附带配图。

        除了当前消息里的卡片，也会处理「引用」里那张卡片（Reply.chain 里的 Json）。
        """
        try:
            message_obj = event.message_obj
            chain = getattr(message_obj, "message", None)
            if not chain:
                return

            # 先处理引用：引用卡片时当前消息里通常没有 Json，只有 Reply；
            # 引用图片时把图片捞出来挂到当前消息（否则模型拿不到那张图）
            attached: list = []
            quote_handled = False
            for comp in chain:
                if isinstance(comp, Reply):
                    imgs, handled = await self._rewrite_quote(event, comp)
                    attached.extend(imgs)
                    quote_handled = quote_handled or handled
            if attached:
                chain.extend(attached)
                message_obj.message = chain

            # 诊断：引用了东西、既没被我们处理、也拿不到任何文字时，才记下来。
            # （引用普通文字由 AstrBot 自己处理，不必刷日志）
            if not quote_handled:
                for comp in chain:
                    if not isinstance(comp, Reply):
                        continue
                    inner = getattr(comp, "chain", None) or []
                    inner = inner if isinstance(inner, list) else []
                    has_text = bool((getattr(comp, "message_str", "") or "").strip()) or any(
                        isinstance(c, Plain) and (getattr(c, "text", "") or "").strip()
                        for c in inner
                    )
                    if has_text:
                        break
                    logger.info(
                        "[card_reader] 引用里没有任何文字：chain=%s | message_str=%r [%s]",
                        [type(c).__name__ for c in inner] or "空",
                        (getattr(comp, "message_str", "") or "")[:60],
                        _who(event),
                    )
                    break

            # 当前消息本身是合并转发（聊天记录）→ 转成文本
            if any(isinstance(c, (Forward, Nodes)) for c in chain):
                new_chain: list = []
                fwd_done = False
                fwd_refs: list[str] = []
                for comp in chain:
                    if isinstance(comp, Forward):
                        try:
                            got = await fetch_forward_text(
                                event, getattr(comp, "id", ""), images_out=fwd_refs
                            )
                        except Exception as exc:
                            logger.info(
                                "[card_reader] 聊天记录解析异常（%s）[%s]",
                                type(exc).__name__, _who(event),
                            )
                            got = ""
                        if got:
                            new_chain.append(Plain(text="[聊天记录]\n" + got))
                            fwd_done = True
                            continue
                    elif isinstance(comp, Nodes):
                        try:
                            got = await _render_forward_nodes_async(
                                [n.toDict() if hasattr(n, "toDict") else n for n in comp.nodes],
                                call_action=_get_call_action(event),
                                images_out=fwd_refs,
                            )
                        except Exception as exc:
                            logger.info(
                                "[card_reader] 合并转发解析异常（%s）[%s]",
                                type(exc).__name__, _who(event),
                            )
                            got = ""
                        if got:
                            new_chain.append(Plain(text="[聊天记录]\n" + got))
                            fwd_done = True
                            continue
                    if isinstance(comp, (Forward, Nodes)):
                        # 读不出来也得留个明确占位：原样留着 Forward 会让模型
                        # 完全不知道这里有内容（静默丢失），比占位更糟
                        new_chain.append(Plain(text="[聊天记录]（读取失败）"))
                        fwd_done = True
                        logger.info(
                            "[card_reader] 聊天记录读取失败，补占位 [%s]", _who(event)
                        )
                        continue
                    new_chain.append(comp)
                if fwd_done:
                    # 聊天记录里的图片也挂上，模型才看得到。
                    # FWD_MAX_IMAGES：0=不读，-1=不限，n=上限
                    already = _existing_image_refs(new_chain)
                    for ref in (_clip_images(fwd_refs, FWD_MAX_IMAGES)
                                if ATTACH_IMAGE else []):
                        if ref in already:
                            continue
                        new_chain.append(Image(file=ref))
                        already.add(ref)
                    message_obj.message = new_chain
                    # 关键：模型读的是 message_str，只换链不改字符串等于白干
                    rebuilt_fwd = " ".join(
                        c.text for c in new_chain
                        if isinstance(c, Plain) and getattr(c, "text", None)
                    ).strip()
                    try:
                        message_obj.message_str = rebuilt_fwd
                    except Exception:
                        pass
                    try:
                        event.message_str = rebuilt_fwd
                    except Exception:
                        pass
                    chain = new_chain
                    logger.info(
                        "[card_reader] 当前消息的聊天记录已转文本（%d 字 · 图 %d 张）[%s]",
                        len(rebuilt_fwd), len(_clip_images(fwd_refs, FWD_MAX_IMAGES)), _who(event),
                    )

            if not any(isinstance(c, Json) for c in chain):
                _dedupe_images_across_chains(event)   # 只有引用也可能重复
                return  # 普通消息（或只有引用），不处理

            who = _who(event)
            logger.info("[card_reader] 收到卡片 [%s]", who)

            new_chain: list = []
            changed = False
            for comp in chain:
                if not isinstance(comp, Json):
                    new_chain.append(comp)
                    continue
                try:
                    converted = await self._convert(comp, event)
                except Exception as exc:
                    # 单张卡片出异常不能拖垮整条消息（否则模型只能看到 [Json]）
                    logger.info(
                        "[card_reader] 卡片转换异常（%s）[%s]",
                        type(exc).__name__, _who(event),
                    )
                    converted = []
                if converted:
                    new_chain.extend(converted)
                    changed = True
                else:
                    new_chain.append(comp)  # 解析不出内容就原样保留

            if not changed:
                return

            message_obj.message = new_chain
            rebuilt = " ".join(
                c.text for c in new_chain if isinstance(c, Plain) and getattr(c, "text", None)
            ).strip()
            try:
                message_obj.message_str = rebuilt
            except Exception:
                pass
            try:
                event.message_str = rebuilt
            except Exception:
                pass

            imgs = [c.file for c in new_chain if isinstance(c, Image) and getattr(c, "file", None)]
            _dedupe_images_across_chains(event)
            logger.info(
                "[card_reader] 卡片已转文本（配图 %d 张 · %s）: %s",
                len(imgs), who, rebuilt[:240],
            )

            # 不再回写 platform_message_history：实测平台写库用的是改写后的事件链，
            # 历史里本来就是正确文本；私聊那张表根本不记录。回写只会白等 2.4 秒
            # 并可能误改旧行，已整体删除（0.7.0）。
        except Exception as exc:  # 不让插件错误影响正常收发
            logger.error("[card_reader] 处理卡片失败: %s", exc)