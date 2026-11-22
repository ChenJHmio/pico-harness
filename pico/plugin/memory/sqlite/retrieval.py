"""Small explicit key aliases and lexical query plans, without model calls.

Aliases describe memory fields, not their values. They never rewrite stored
facts or decide that two statements supersede one another.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class KeyGroup:
    name: str
    keys: tuple[str, ...]
    questions: tuple[str, ...]
    anchors: tuple[str, ...] = ()


KEY_GROUPS = (
    KeyGroup(
        "reply_language",
        ("回复语言", "回答语言", "输出语言", "响应语言", "response_language", "reply_language", "answer_language"),
        (
            r"(?:回复|回答|输出|交流).{0,12}(?:什么|哪种|哪门|哪个).{0,4}语言",
            r"(?:什么|哪种|哪门|哪个).{0,4}语言.{0,12}(?:回复|回答|输出|交流)",
            r"\b(?:reply|respond|answer|response)\b.{0,25}\blanguage\b",
            r"\blanguage\b.{0,25}\b(?:reply|respond|answer|response)\b",
        ),
    ),
    KeyGroup(
        "test_command",
        ("测试命令", "单测命令", "测试指令", "test_command", "testing_command", "test command"),
        (
            r"(?:怎么|如何|怎样).{0,6}(?:运行|执行|跑).{0,4}(?:测试|单测)",
            r"(?:测试|单测).{0,6}(?:怎么|如何|怎样).{0,4}(?:运行|执行|跑)",
            r"\b(?:run|execute)\b.{0,12}\b(?:tests|testing|unit tests)\b",
        ),
    ),
    KeyGroup(
        "coding_workflow",
        (
            "修改前流程",
            "修改前确认",
            "代码修改策略",
            "修改代码策略",
            "改代码流程",
            "coding_workflow",
            "code_change_policy",
        ),
        (
            r"(?:动代码|改代码|修改代码|修改文件).{0,3}(?:之前|以前|前)",
            r"\bbefore\b.{0,20}\b(?:editing|modifying|changing)\b.{0,10}\b(?:code|files)\b",
        ),
        ("修改", "代码", "沟通", "讨论", "确认", "方案"),
    ),
    KeyGroup(
        "response_style",
        ("回答风格", "回复风格", "回答长度", "回复长度", "response_style", "answer_style"),
        (
            r"(?:回答|回复).{0,8}(?:简洁|详细|简短|长短)",
            r"\b(?:answer|reply|response)\b.{0,16}\b(?:style|length|concise|verbose)\b",
        ),
    ),
    KeyGroup(
        "package_manager",
        ("包管理器", "依赖管理工具", "package_manager", "package manager"),
        (r"(?:用什么|用哪个|如何).{0,8}(?:管理|安装).{0,4}依赖",),
    ),
    KeyGroup(
        "database_backend",
        ("数据库", "数据库类型", "数据库选型", "存储后端", "database_backend", "database engine", "storage_backend"),
        (r"(?:用什么|用哪个|选择什么|选择哪个).{0,4}数据库", r"数据库.{0,4}(?:用什么|用哪个|选什么|选哪个)"),
    ),
)

# A bare "database" topic must not hijack a question about its password/port.
_EXACT_ONLY_ALIASES = {"数据库"}
_ASPECT_GROUPS = (
    ("密码", "口令", "password"),
    ("密钥", "api_key", "apikey", "secret"),
    ("端口", "port"),
    ("地址", "address"),
    ("原理", "principle", "theory"),
    ("实现", "implementation", "implemented"),
)
_FILLERS = (
    "这个项目",
    "这个仓库",
    "请问",
    "之前",
    "以前",
    "我的",
    "我们",
    "应该",
    "是什么",
    "是多少",
    "什么",
    "如何",
    "怎样",
    "怎么",
    "哪个",
    "哪种",
    "的值",
    "我",
    "的",
    "吗",
)


def normalize_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def _mentioned(query: str, alias: str) -> bool:
    if alias in _EXACT_ONLY_ALIASES:
        return query.strip(" ?？!！。") == alias
    if re.search(r"[a-z]", alias):
        return re.search(r"(?<![a-z0-9_])" + re.escape(alias) + r"(?![a-z0-9_])", query) is not None
    return alias in query


@dataclass(frozen=True)
class QueryPlan:
    exact_slots: tuple[str, ...]
    alias_slots: tuple[str, ...]
    groups: tuple[KeyGroup, ...]
    original_terms: tuple[str, ...]
    term_groups: tuple[tuple[str, ...], ...]
    expanded_terms: tuple[str, ...]
    required_aspects: tuple[tuple[str, ...], ...]


def plan_query(query: str, tokenize: Callable[[str], list[str]]) -> QueryPlan:
    query = normalize_key(query[:4000]).strip(" ?？!！。")
    direct = [query] if query and len(query) <= 80 else []
    stripped = re.sub(r"^(?:请问)?(?:我的|项目的|这个项目的)?", "", query)
    stripped = re.sub(r"(?:的值)?(?:是什么|是多少)$", "", stripped).strip()
    if stripped and len(stripped) <= 80:
        direct.append(stripped)
    english = re.fullmatch(r"what is (?:my |our |the )?(.{1,80})", query)
    if english:
        direct.append(english.group(1))
    groups = tuple(
        group
        for group in KEY_GROUPS
        if any(_mentioned(query, normalize_key(alias)) for alias in group.keys)
        or any(re.search(pattern, query) for pattern in group.questions)
    )
    exact = tuple(dict.fromkeys("key:" + normalize_key(key) for key in direct))
    aliases = tuple(dict.fromkeys("key:" + normalize_key(key) for group in groups for key in group.keys))
    informative = query
    for filler in _FILLERS:
        informative = informative.replace(filler, " ")
    original = tuple(tokenize(informative)[:64])
    term_groups = tuple(
        tuple(tokenize(part)[:64]) for part in re.split(r"(?:以及|还有|和|\band\b)", informative) if tokenize(part)
    )
    # Keep ordinary query terms in the SQL candidate pool; use the cleaned terms
    # only for post-filtering one-bigram accidents on long natural-language queries.
    expanded = list(tokenize(query))
    for group in groups:
        for alias in (*group.keys, *group.anchors):
            expanded.extend(tokenize(alias))
    aspects = tuple(group for group in _ASPECT_GROUPS if any(_mentioned(query, term) for term in group))
    return QueryPlan(exact, aliases, groups, original, term_groups, tuple(dict.fromkeys(expanded))[:128], aspects)


def matches_required_aspects(row, plan: QueryPlan) -> bool:
    """Shared lexical/semantic field guard; never infer a missing attribute."""
    content = normalize_key(row["text"] + " " + (row["fact_key"] or ""))
    return not any(not any(_mentioned(content, term) for term in group) for group in plan.required_aspects)


def candidate_priority(row, plan: QueryPlan, tokenize: Callable[[str], list[str]]) -> tuple | None:
    """Exact keys, known aliases, then lexical matches. No confidence claims."""
    if not matches_required_aspects(row, plan):
        return None
    slot = row["fact_slot"]
    rank = row["rank"] if row["rank"] is not None else 0.0
    if slot in plan.exact_slots:
        return (0, 0, rank, -row["id"], "exact_key")
    if slot in plan.alias_slots:
        return (1, 0, rank, -row["id"], "alias_key")
    terms = set(tokenize(row["text"] + " " + (row["fact_key"] or "")))
    coverage = max((len(set(group) & terms) / len(set(group)) for group in plan.term_groups), default=0.0)
    if coverage >= 0.6:
        return (2, -coverage, rank, -row["id"], "fts")
    # A bounded domain alias also helps an unkeyed imperative such as "先沟通再改代码".
    # Require two independent anchors; a random mention of "代码" alone is insufficient.
    if row["fact_key"] is None and any(
        sum(anchor in row["text"] for anchor in group.anchors) >= 2 for group in plan.groups if group.anchors
    ):
        return (2, 0, rank, -row["id"], "alias_text")
    return None
