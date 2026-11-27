import os
import re
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

PACK_ROOT = Path(__file__).resolve().parent
load_dotenv(PACK_ROOT / ".env")

SYSTEM_PROMPT = "Вы профессиональный разработчик 1С, который пишет код на языке 1С."
USER_PROMPT_MD = """
Дана следующая задача:
[task]

Контекстная информация о структуре конфигурации 1С:
```
[context]
```

Ваша задача - написать полное решение на 1С, которое реализует требуемую функциональность.
Пишите чистый, эффективный код, следуя лучшим практикам 1С.
Требования:
- начинай секцию кода с "```1c" и заканчивай "```"
- ВСЕГДА выделяй новую строку в текстах запросов символом |
- Текст запроса должен начинаться так:
Запрос.Текст =
"ВЫБРАТЬ ...
|<вторая строка запроса>

Код:"""


def extract_code(output: str) -> str:
    if not output:
        return ""
    text = output.strip()
    if "</think>" in text:
        text = text.split("</think>", 1)[1].strip()
    m = re.search(r"```(?:1c|bsl)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else text


def call_model(provider: str, model_id: str, prompt: str) -> str:
    effort = os.getenv("REASONING_EFFORT", "").strip().lower()
    if provider == "anthropic":
        import anthropic
        client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
        msg = client.messages.create(
            model=model_id,
            max_tokens=8192,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    from openai import OpenAI
    if provider == "openrouter":
        client = OpenAI(api_key=os.getenv("OPENROUTER_API_KEY"), base_url="https://openrouter.ai/api/v1")
    elif provider == "vllm":
        client = OpenAI(api_key=os.getenv("VLLM_API_KEY", "EMPTY"), base_url=os.getenv("VLLM_BASE_URL"))
    else:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    kwargs = dict(
        model=model_id,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        max_tokens=10000,
    )
    if effort in ("low", "medium", "high"):
        kwargs["reasoning_effort"] = effort
    chat = client.chat.completions.create(**kwargs)
    return chat.choices[0].message.content or ""


def main():
    provider = os.getenv("PROVIDER_TYPE", "openai").strip().lower()
    model_id = os.getenv("MODEL_ID", "gpt-5").strip()
    sol_dir = PACK_ROOT / "solutions"
    sol_dir.mkdir(exist_ok=True)
    df = pd.read_csv(PACK_ROOT / "engine" / "data" / "tasks_30.csv").fillna("")

    for _, row in tqdm(df.iterrows(), total=len(df)):
        tid = row["task_id"]
        out_file = sol_dir / f"{tid}.bsl"
        if out_file.exists() and out_file.read_text(encoding="utf-8").strip():
            continue
        prompt = USER_PROMPT_MD.replace("[task]", row["task"]).replace("[context]", row["context"])
        for attempt in range(1, 4):
            try:
                raw = call_model(provider, model_id, prompt)
                code = extract_code(raw)
                if code:
                    out_file.write_text(code, encoding="utf-8")
                    break
            except Exception as e:
                print(f"{tid} attempt {attempt} error: {e}")
                time.sleep(2)

    print("Готово! Запустите check_results.py (или ПРОВЕРИТЬ_В_1С.bat) для проверки.")


if __name__ == "__main__":
    main()
