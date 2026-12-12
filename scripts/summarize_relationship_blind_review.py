#!/usr/bin/env python3
"""Validate, unblind, and summarize the two Markdown blind-review score sheets."""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


REVIEW_HEADERS = (
    "编号",
    "事实 0–2",
    "串线 Y/N/U",
    "口吻 0–2",
    "无依据新增 Y/N/U",
    "备注",
)
KEY_HEADERS = ("盲评编号", "案例", "配置", "预期证据动作")
SCORE_FIELDS = ("fact", "crossline", "tone", "unsupported")
FIELD_LABELS = {
    "fact": "事实",
    "crossline": "串线",
    "tone": "口吻",
    "unsupported": "无依据新增",
}
CATEGORY_FIELDS = ("crossline", "unsupported")
CATEGORY_VALUES = ("Y", "N", "U", "NA")
EXPECTED_CONFIGS = ("verified", "window", "ranked")
EXPECTED_QUESTION_COUNT = 18


class InputError(Exception):
    """An input file does not match the review format or contains invalid data."""


@dataclass(frozen=True)
class Rating:
    raw: dict[str, str]
    values: dict[str, str]
    note: str


@dataclass(frozen=True)
class ScoreSheet:
    label: str
    reviewer: str
    ratings: dict[str, Rating]


def split_markdown_row(line: str, path: Path, line_number: int) -> list[str] | None:
    stripped = line.strip()
    if not stripped.startswith("|") and not stripped.endswith("|"):
        return None
    if not (stripped.startswith("|") and stripped.endswith("|")):
        raise InputError(f"{path}:{line_number}: Markdown 表格行缺少首尾竖线。")
    return [cell.strip() for cell in stripped[1:-1].split("|")]


def normalized_header(cell: str) -> str:
    return re.sub(r"\s+", "", cell)


def is_separator_row(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def markdown_table(text: str, path: Path, headers: tuple[str, ...]) -> list[tuple[int, list[str]]]:
    expected = tuple(normalized_header(cell) for cell in headers)
    lines = text.splitlines()
    header_rows: list[int] = []
    for index, line in enumerate(lines):
        cells = split_markdown_row(line, path, index + 1)
        if cells is not None and tuple(normalized_header(cell) for cell in cells) == expected:
            header_rows.append(index)

    if not header_rows:
        raise InputError(f"{path}: 未找到预期表头：{' | '.join(headers)}")
    if len(header_rows) != 1:
        raise InputError(f"{path}: 找到多个评分表表头，无法确定要读取哪一张。")

    header_index = header_rows[0]
    rows: list[tuple[int, list[str]]] = []
    for index in range(header_index + 1, len(lines)):
        line = lines[index]
        if not line.strip():
            continue
        cells = split_markdown_row(line, path, index + 1)
        if cells is None:
            break
        if is_separator_row(cells):
            continue
        if len(cells) != len(headers):
            raise InputError(
                f"{path}:{index + 1}: 表格应有 {len(headers)} 列，实际有 {len(cells)} 列。"
            )
        rows.append((index + 1, cells))
    return rows


def read_text(path: Path, description: str) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise InputError(f"无法读取{description} {path}: {error}") from error


def parse_unblinding_key(path: Path) -> tuple[dict[str, str], list[str]]:
    text = read_text(path, "解盲表")
    rows = markdown_table(text, path, KEY_HEADERS)
    key: dict[str, str] = {}
    configs: list[str] = []
    for line_number, cells in rows:
        item_id, case, config, action = (cell.strip() for cell in cells)
        if not re.fullmatch(r"R\d+", item_id):
            raise InputError(f"{path}:{line_number}: 非法盲评编号 {item_id!r}。")
        if item_id in key:
            raise InputError(f"{path}:{line_number}: 解盲表重复编号 {item_id}。")
        if not case or not config or not action:
            raise InputError(f"{path}:{line_number}: {item_id} 的解盲信息有空项。")
        config = config.strip("`").strip()
        if not config:
            raise InputError(f"{path}:{line_number}: {item_id} 的配置为空。")
        key[item_id] = config
        if config not in configs:
            configs.append(config)

    if len(key) != EXPECTED_QUESTION_COUNT:
        raise InputError(
            f"{path}: 解盲表应含 {EXPECTED_QUESTION_COUNT} 个编号，实际找到 {len(key)} 个。"
        )
    if set(configs) != set(EXPECTED_CONFIGS):
        expected = ", ".join(EXPECTED_CONFIGS)
        actual = ", ".join(configs) or "无"
        raise InputError(f"{path}: 配置应为 {expected}，实际为 {actual}。")
    return key, list(key)


def parse_score_sheet(path: Path, label: str) -> ScoreSheet:
    text = read_text(path, f"评分表 {label}")
    reviewer_match = re.search(r"^[ \t]*评分员[:：][ \t]*([^\r\n]*?)[ \t]*$", text, re.MULTILINE)
    reviewer = reviewer_match.group(1).strip() if reviewer_match else ""
    rows = markdown_table(text, path, REVIEW_HEADERS)
    ratings: dict[str, Rating] = {}

    for line_number, cells in rows:
        item_id = cells[0].strip()
        if not re.fullmatch(r"R\d+", item_id):
            raise InputError(f"{path}:{line_number}: 非法盲评编号 {item_id!r}。")
        if item_id in ratings:
            raise InputError(f"{path}:{line_number}: 评分表 {label} 重复编号 {item_id}。")
        raw = {
            "fact": cells[1].strip(),
            "crossline": cells[2].strip(),
            "tone": cells[3].strip(),
            "unsupported": cells[4].strip(),
        }
        ratings[item_id] = Rating(raw=raw, values={}, note=cells[5].strip())

    if not ratings:
        raise InputError(f"{path}: 评分表 {label} 中没有题目行。")
    return ScoreSheet(label=label, reviewer=reviewer or label, ratings=ratings)


def validate_numbering(sheet: ScoreSheet, expected_ids: list[str], path: Path) -> None:
    expected = set(expected_ids)
    actual = set(sheet.ratings)
    missing = [item_id for item_id in expected_ids if item_id not in actual]
    extra = sorted(actual - expected)
    if missing or extra:
        details: list[str] = []
        if missing:
            details.append("缺少 " + ", ".join(missing))
        if extra:
            details.append("多出 " + ", ".join(extra))
        raise InputError(f"{path}: 评分表 {sheet.label} 的编号与解盲表不匹配（{'；'.join(details)}）。")


def is_blank_template(sheet: ScoreSheet) -> bool:
    return all(not any(rating.raw[field] for field in SCORE_FIELDS) for rating in sheet.ratings.values())


def validate_scores(sheet: ScoreSheet, path: Path) -> ScoreSheet:
    if is_blank_template(sheet):
        raise InputError(
            f"{path}: 评分表 {sheet.label} 仍是空白模板；尚无真实评分，当前保持“待收集”。"
        )

    validated: dict[str, Rating] = {}
    for item_id, rating in sheet.ratings.items():
        values: dict[str, str] = {}
        for field in SCORE_FIELDS:
            raw_value = rating.raw[field]
            column = FIELD_LABELS[field]
            if not raw_value:
                raise InputError(f"{path}: {item_id} 的{column}评分为空。")
            normalized = raw_value.upper()
            if field in ("fact", "tone"):
                if normalized not in ("0", "1", "2", "NA"):
                    raise InputError(
                        f"{path}: {item_id} 的{column}评分 {raw_value!r} 非法；允许 0、1、2、NA。"
                    )
            elif normalized not in CATEGORY_VALUES:
                raise InputError(
                    f"{path}: {item_id} 的{column}评分 {raw_value!r} 非法；允许 Y、N、U、NA。"
                )
            values[field] = normalized
        validated[item_id] = Rating(raw=rating.raw, values=values, note=rating.note)
    return ScoreSheet(label=sheet.label, reviewer=sheet.reviewer, ratings=validated)


def mean_and_count(sheet: ScoreSheet, ids: list[str], field: str) -> tuple[str, int]:
    scored = [int(sheet.ratings[item_id].values[field]) for item_id in ids
              if sheet.ratings[item_id].values[field] != "NA"]
    if not scored:
        return "—", 0
    return f"{sum(scored) / len(scored):.2f}", len(scored)


def category_counts(sheet: ScoreSheet, ids: list[str], field: str) -> Counter[str]:
    return Counter(sheet.ratings[item_id].values[field] for item_id in ids)


def escape_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def make_report(key: dict[str, str], order: list[str], sheet_a: ScoreSheet,
                sheet_b: ScoreSheet, key_path: Path) -> str:
    configs = list(dict.fromkeys(key[item_id] for item_id in order))
    sheets = (sheet_a, sheet_b)
    lines = [
        "# 双人盲评解盲汇总",
        "",
        f"解盲表：{key_path}",
        f"评分员：A = {escape_cell(sheet_a.reviewer)}；B = {escape_cell(sheet_b.reviewer)}",
        "",
        "## 按配置、评分员汇总",
        "",
        "| 配置 | 评分员 | 事实均值 | 事实可评分数 | 口吻均值 | 口吻可评分数 |",
        "|---|---|---:|---:|---:|---:|",
    ]

    ids_by_config = {config: [item_id for item_id in order if key[item_id] == config]
                     for config in configs}
    for config in configs:
        for sheet in sheets:
            fact_mean, fact_count = mean_and_count(sheet, ids_by_config[config], "fact")
            tone_mean, tone_count = mean_and_count(sheet, ids_by_config[config], "tone")
            lines.append(
                f"| {config} | {sheet.label}（{escape_cell(sheet.reviewer)}） | "
                f"{fact_mean} | {fact_count} | {tone_mean} | {tone_count} |"
            )

    lines.extend([
        "",
        "## 串线与无依据新增计数",
        "",
        "| 配置 | 评分员 | 维度 | Y | N | U | NA |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for config in configs:
        ids = ids_by_config[config]
        for sheet in sheets:
            for field in CATEGORY_FIELDS:
                counts = category_counts(sheet, ids, field)
                lines.append(
                    f"| {config} | {sheet.label}（{escape_cell(sheet.reviewer)}） | "
                    f"{FIELD_LABELS[field]} | "
                    + " | ".join(str(counts[value]) for value in CATEGORY_VALUES)
                    + " |"
                )

    lines.extend([
        "",
        "## 双人逐项一致率",
        "",
        "NA 不计入共同可评分数；U 作为有效判断参与比较。",
        "",
        "| 配置 | 维度 | 一致项 / 共同可评分数 | 一致率 |",
        "|---|---|---:|---:|",
    ])
    for config in configs:
        ids = ids_by_config[config]
        for field in SCORE_FIELDS:
            comparable = [item_id for item_id in ids
                          if sheet_a.ratings[item_id].values[field] != "NA"
                          and sheet_b.ratings[item_id].values[field] != "NA"]
            agreements = sum(
                sheet_a.ratings[item_id].values[field] == sheet_b.ratings[item_id].values[field]
                for item_id in comparable
            )
            rate = f"{agreements / len(comparable) * 100:.1f}%" if comparable else "—"
            lines.append(
                f"| {config} | {FIELD_LABELS[field]} | {agreements} / {len(comparable)} | {rate} |"
            )

    disagreements: list[str] = []
    for item_id in order:
        differing = [field for field in SCORE_FIELDS
                     if sheet_a.ratings[item_id].values[field] != sheet_b.ratings[item_id].values[field]]
        if not differing:
            continue
        raw_a = ", ".join(f"{FIELD_LABELS[field]}={sheet_a.ratings[item_id].raw[field]}"
                           for field in SCORE_FIELDS)
        raw_b = ", ".join(f"{FIELD_LABELS[field]}={sheet_b.ratings[item_id].raw[field]}"
                           for field in SCORE_FIELDS)
        disagreements.append(
            f"| {item_id} | {', '.join(FIELD_LABELS[field] for field in differing)} | "
            f"{escape_cell(raw_a)} | {escape_cell(raw_b)} |"
        )

    lines.extend([
        "",
        "## 评分分歧",
        "",
    ])
    if disagreements:
        lines.extend([
            "| 题号 | 分歧维度 | A 原始评分 | B 原始评分 |",
            "|---|---|---|---|",
            *disagreements,
        ])
    else:
        lines.append("无评分分歧。")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="校验两份 Markdown 盲评分表，并按解盲表汇总结果。"
    )
    parser.add_argument("--ratings-a", required=True, type=Path, help="评分表 A 的 Markdown 路径")
    parser.add_argument("--ratings-b", required=True, type=Path, help="评分表 B 的 Markdown 路径")
    parser.add_argument("--key", required=True, type=Path, help="协调人持有的 unblinding-key.md 路径")
    args = parser.parse_args()

    try:
        key, order = parse_unblinding_key(args.key)
        raw_a = parse_score_sheet(args.ratings_a, "A")
        raw_b = parse_score_sheet(args.ratings_b, "B")
        validate_numbering(raw_a, order, args.ratings_a)
        validate_numbering(raw_b, order, args.ratings_b)
        sheet_a = validate_scores(raw_a, args.ratings_a)
        sheet_b = validate_scores(raw_b, args.ratings_b)
    except InputError as error:
        print(f"错误：{error}", file=sys.stderr)
        return 2

    print(make_report(key, order, sheet_a, sheet_b, args.key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
