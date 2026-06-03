"""Convert cMedQA2 CSV files into sharded Markdown documents for local RAG."""

from __future__ import annotations

import csv
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
CMEDQA2_DIR = Path(os.getenv("CMEDQA2_DIR", PROJECT_ROOT / "cMedQA2-master" / "cMedQA2-master"))
DOCS_DIR = PROJECT_ROOT / "docs"
SHARD_DIR = DOCS_DIR / "cmedqa2_shards"
GENERATED_DIR = PROJECT_ROOT / "generated"
OLD_SINGLE_FILE = DOCS_DIR / "cMedQA2_qa.md"
SHARD_SIZE = 1000

QUESTION_CSV = CMEDQA2_DIR / "question" / "question.csv"
ANSWER_CSV = CMEDQA2_DIR / "answer" / "answer.csv"


def validate_dataset() -> None:
    if QUESTION_CSV.exists() and ANSWER_CSV.exists():
        return
    raise SystemExit(
        "未找到 cMedQA2 数据文件。请先下载并解压 cMedQA2，然后设置 CMEDQA2_DIR 指向包含 "
        "question/question.csv 和 answer/answer.csv 的目录。\n\n"
        "PowerShell 示例：\n"
        '$env:CMEDQA2_DIR="D:\\datasets\\cMedQA2-master\\cMedQA2-master"\n'
        "python convert_cmedqa2.py"
    )


def archive_old_single_file() -> None:
    if not OLD_SINGLE_FILE.exists():
        return

    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    archived = GENERATED_DIR / "cMedQA2_qa.monolith.md"
    try:
        OLD_SINGLE_FILE.replace(archived)
        print(f"已移出旧的单体大文件，避免自动入库：{archived}")
    except PermissionError:
        print(f"旧的单体大文件正在被占用，暂时无法移动；入库程序会跳过它：{OLD_SINGLE_FILE}")


def clear_old_shards() -> None:
    for old_shard in SHARD_DIR.glob("cMedQA2_qa_*.md"):
        old_shard.unlink()


def load_questions() -> dict[str, str]:
    with QUESTION_CSV.open("r", encoding="utf-8-sig", newline="") as file:
        return {row["question_id"]: row["content"].strip() for row in csv.DictReader(file)}


def main() -> None:
    validate_dataset()

    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    SHARD_DIR.mkdir(parents=True, exist_ok=True)
    archive_old_single_file()
    clear_old_shards()

    questions = load_questions()
    count = 0
    shard_index = 0
    fout = None

    try:
        with ANSWER_CSV.open("r", encoding="utf-8-sig", newline="") as fin:
            for row in csv.DictReader(fin):
                question = questions.get(row["question_id"], "").strip()
                answer = row["content"].strip()
                if not question or not answer:
                    continue

                if count % SHARD_SIZE == 0:
                    if fout:
                        fout.close()
                    shard_index += 1
                    shard_path = SHARD_DIR / f"cMedQA2_qa_{shard_index:04d}.md"
                    fout = shard_path.open("w", encoding="utf-8", newline="\n")

                fout.write(f"【健康咨询】患者提问：{question}\n")
                fout.write(f"【医生解答】临床建议：{answer}\n")
                fout.write("---\n\n")
                count += 1
    finally:
        if fout:
            fout.close()

    print(f"完成转换：{count} 条问答，输出目录：{SHARD_DIR}，分片数量：{shard_index}")


if __name__ == "__main__":
    main()
