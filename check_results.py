import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

PACK_ROOT = Path(__file__).resolve().parent
ENGINE_DIR = PACK_ROOT / "engine"
TASKS_CSV = ENGINE_DIR / "data" / "tasks_30.csv"
SOLUTIONS_DIR = PACK_ROOT / "solutions"
RESULTS_DIR = PACK_ROOT / "results"


def clean_bsl_text(raw: str) -> str:
    if not raw:
        return ""
    text = raw.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    m = re.search(r"```(?:1c|bsl)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return text


def auto_detect_1c():
    designer = os.getenv("DESIGNER_PATH", "").strip()
    if not designer or not os.path.exists(designer):
        candidates = sorted(glob.glob(r"C:\Program Files\1cv8\*\bin\1cv8.exe"), reverse=True)
        if not candidates:
            candidates = sorted(glob.glob(r"C:\Program Files (x86)\1cv8\*\bin\1cv8.exe"), reverse=True)
        designer = candidates[0] if candidates else ""

    db = os.getenv("DATABASE_PATH", "").strip()
    if not db or not os.path.exists(db):
        home_ib = Path.home() / "Documents" / "InfoBase"
        if home_ib.exists():
            db = str(home_ib)
        else:
            db = ""

    return designer, db


def build_submission_from_solutions(model_name: str, solutions_dir: Path = SOLUTIONS_DIR) -> tuple[Path, int]:
    df = pd.read_csv(TASKS_CSV).fillna("")
    outputs = []
    found_count = 0
    for _, row in df.iterrows():
        tid = row["task_id"]
        bsl_path = solutions_dir / f"{tid}.bsl"
        txt_path = solutions_dir / f"{tid}.txt"
        code = ""
        if bsl_path.exists():
            code = clean_bsl_text(bsl_path.read_text(encoding="utf-8-sig", errors="replace"))
        elif txt_path.exists():
            code = clean_bsl_text(txt_path.read_text(encoding="utf-8-sig", errors="replace"))
        if code:
            found_count += 1
        outputs.append(code)

    df["output"] = outputs
    df["thinking"] = ""
    RESULTS_DIR.mkdir(exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_") or "model"
    sub_path = RESULTS_DIR / f"submission_{safe_name}.csv"
    df.to_csv(sub_path, index=False)
    return sub_path, found_count


def write_human_report(model_name: str, stats: dict, sub_path: Path, report_md_path: Path) -> None:
    df = pd.read_csv(TASKS_CSV).fillna("")
    comp_map = dict(zip(df["task_id"], df["complexity"]))
    succ_set = set(stats["success_succeeded_ids"])
    comp_set = set(stats["compile_succeeded_ids"])

    total = stats["number_of_samples"]
    lines = [
        f"# Результаты проверки 1С: {model_name}",
        "",
        f"- **Всего задач:** {total}",
        f"- **Запустилось в 1С (компиляция):** **{stats['compile_rate']:.1%}** ({len(comp_set)}/{total})",
        f"- **Прошло эталонную проверку (корректность):** **{stats['success_rate']:.1%}** ({len(succ_set)}/{total})",
        "",
        "## Разбивка по сложности задач",
        "",
        "| Сложность | Задач | Запустилось в 1С | Прошло проверку |",
        "| :--- | :---: | :---: | :---: |",
    ]

    for lvl, label in [("low", "Простые"), ("mid", "Средние"), ("high", "Сложные")]:
        ids = [tid for tid, c in comp_map.items() if c == lvl]
        if not ids:
            continue
        c_cnt = sum(1 for tid in ids if tid in comp_set)
        s_cnt = sum(1 for tid in ids if tid in succ_set)
        lines.append(
            f"| {label} | {len(ids)} | {c_cnt/len(ids):.1%} ({c_cnt}/{len(ids)}) | {s_cnt/len(ids):.1%} ({s_cnt}/{len(ids)}) |"
        )

    lines.extend(["", "## Задачи, не прошедшие проверку", ""])
    failed_items = [r for r in stats["task_results"] if r["status"] != "success"]
    if not failed_items:
        lines.append("Все задачи пройдены успешно!")
    else:
        for r in failed_items:
            tid = r["task_id"]
            lvl = comp_map.get(tid, "")
            err = r.get("error", "").replace("\n", " ")[:180]
            lines.append(f"- `{tid}` ({lvl}) — **{r['status']}**: {err}")

    lines.extend(["", f"*Исходная таблица ответов:* `{sub_path.name}`"])
    report_md_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    load_dotenv(PACK_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Собрать и проверить 30 решений 1С")
    parser.add_argument("--model", "-m", default="", help="Название тестируемой модели (например, claude-opus-4.6 или gpt-5)")
    parser.add_argument("--csv", "-c", default="", help="Путь к готовому submission_*.csv (если проверяете чужой файл)")
    parser.add_argument("--solutions-dir", "-s", default="", help="Путь к папке с .bsl файлами (по умолчанию solutions/)")
    args = parser.parse_args()

    model_name = args.model.strip()
    if not model_name and not args.csv:
        model_name = input("Введите название модели (например, claude-code или codex-gpt5): ").strip() or "custom_model"
    elif not model_name and args.csv:
        model_name = Path(args.csv).stem.replace("submission_", "")

    if args.csv:
        sub_path = Path(args.csv).resolve()
        df = pd.read_csv(sub_path).fillna("")
        found_count = int((df["output"].astype(str).str.strip() != "").sum())
    else:
        sol_dir = Path(args.solutions_dir).resolve() if args.solutions_dir.strip() else SOLUTIONS_DIR
        sub_path, found_count = build_submission_from_solutions(model_name, sol_dir)

    print(f"\nНайдено решений: {found_count} / 30")
    print(f"Файл ответов сохранён: {sub_path}")

    if found_count == 0:
        print("Папка solutions/ пуста. Сначала прогоните задачи через агента или API.")
        return

    designer, db = auto_detect_1c()
    if not designer or not db:
        print("\n[!] Локальная 1С или демо-база InfoBase на этом ПК не найдены.")
        print(f"Просто отправьте файл '{sub_path}' коллеге с установленной 1С для проверки.")
        return

    print(f"1С найдена: {designer}")
    print(f"База найдена: {db}")
    print("Запускаю проверку в 1С (займёт ~1–1.5 минуты)...\n")

    os.environ["DESIGNER_PATH"] = designer
    os.environ["DATABASE_PATH"] = db
    os.environ["USER_NAME"] = os.getenv("USER_NAME", "Admin")
    os.environ["PROCESSING_NAME"] = "SampleProcessor"
    os.environ["OPENER_PATH"] = str(ENGINE_DIR / "SampleOpener.epf")
    os.environ["TASKS_PATH"] = str(ENGINE_DIR / "tasks")
    os.environ["TASK_LOG_PATH"] = str(ENGINE_DIR / "tasks" / "logs" / "benchmark_1c.log")
    os.environ["PROCESSING_STORAGE_PATH"] = str(ENGINE_DIR / "processing_storage")
    os.environ["LOCAL_1C"] = "true"

    sys.path.insert(0, str(ENGINE_DIR))
    from bench.benchmark_runner import BenchmarkRunner

    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_") or "model"
    json_path = RESULTS_DIR / f"report_{safe_name}.json"
    md_path = RESULTS_DIR / f"ИТОГИ_{safe_name}.md"

    runner = BenchmarkRunner()
    stats = runner.run(filename=str(sub_path), dry_run=False, output_path=str(json_path))
    write_human_report(model_name, stats, sub_path, md_path)

    print("\n================ ИТОГИ ================")
    print(f"Модель:                 {model_name}")
    print(f"Запустилось в 1С:       {stats['compile_rate']:.2%} ({len(stats['compile_succeeded_ids'])}/30)")
    print(f"Прошло проверку (тест): {stats['success_rate']:.2%} ({len(stats['success_succeeded_ids'])}/30)")
    print(f"Подробный отчёт:        {md_path}")
    print("=======================================")


if __name__ == "__main__":
    main()
