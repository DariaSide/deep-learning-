"""Generate the report from completed, full MASSIVE experiments."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

RUNS = {
    "scratch": "--model scratch",
    "frozen": "--model pretrained",
    "finetune": "--model pretrained --unfreeze-backbone",
}
ROOT = Path("results/nlp")


def read_run(name, test):
    folder = ROOT / name
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    config = metrics["config"]
    if config["fast"] or config["epochs"] != 10:
        raise ValueError(f"{name}: expected a full 10-epoch run")
    for key in ("train_loss", "val_loss", "val_acc"):
        if len(metrics[key]) != config["epochs"]:
            raise ValueError(f"{name}: invalid history length for {key}")
    for filename in ("loss_curve.png", "confusion_matrix.png"):
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)
    with (folder / "predictions.csv").open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    ids = {row["id"] for row in rows}
    if len(rows) != len(test) or ids != set(test):
        raise ValueError(f"{name}: incomplete or duplicate test IDs")
    labels = {row["label"] for row in test.values()}
    if any(row["label"] != test[row["id"]]["label"] or row["pred"] not in labels for row in rows):
        raise ValueError(f"{name}: invalid labels or predictions")
    accuracy = sum(row["label"] == row["pred"] for row in rows) / len(rows)
    if abs(accuracy - metrics["test_acc"]) > 1e-6:
        raise ValueError(f"{name}: accuracy mismatch")
    return metrics, rows


def escape(text):
    return str(text).replace("|", r"\|").replace("\n", " ")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hardware", required=True, help="Hardware used for training")
    args = parser.parse_args()
    split = load_dataset("mteb/amazon_massive_scenario", "ru")["test"]
    test = {str(row["id"]): row for row in split}
    runs = {name: read_run(name, test) for name in RUNS}
    ranked = sorted(runs, key=lambda name: runs[name][0]["test_acc"], reverse=True)
    best = ranked[0]
    best_metrics, predictions = runs[best]
    errors = [row for row in predictions if row["label"] != row["pred"]]
    pairs = Counter((row["label"], row["pred"]) for row in errors)
    common = pairs.most_common(3)
    examples = []
    for (label, pred), _ in common:
        examples.append(next(row for row in errors if row["label"] == label and row["pred"] == pred))

    scores = {name: runs[name][0]["test_acc"] for name in RUNS}
    table = "\n".join(
        f"| `{name}` | `{command}` | {runs[name][0]['test_acc']:.6f} | "
        f"{runs[name][0]['training_time_sec']:.1f} | {runs[name][0]['num_trainable_params']:,} |"
        for name, command in RUNS.items()
    )
    order = " → ".join(f"{name} ({scores[name]:.4f})" for name in ranked)
    frozen_delta = (scores["frozen"] - scores["scratch"]) * 100
    tune_delta = (scores["finetune"] - scores["frozen"]) * 100
    pair_text = "; ".join(f"`{label} → {pred}` ({count})" for (label, pred), count in common) or "ошибок нет"
    error_table = "\n".join(
        f"| {escape(test[row['id']]['text'])} | {row['label']} | {row['pred']} |"
        for row in examples
    )
    if not error_table:
        error_table = "| Нет ошибок | — | — |"
    scenario_meanings = {
        "alarm": "будильники", "audio": "громкость и управление звуком",
        "calendar": "события и напоминания", "cooking": "приготовление еды",
        "datetime": "дата и время", "email": "почта и контакты",
        "general": "общение и общие запросы", "iot": "умный дом",
        "lists": "списки дел и покупок", "music": "информация о музыке и управление плеером",
        "news": "новости", "play": "запуск воспроизведения",
        "qa": "ответы на фактические вопросы", "recommendation": "советы и рекомендации",
        "social": "социальные сети", "takeaway": "доставка готовой еды",
        "transport": "поездки и транспорт", "weather": "погода",
    }
    interpretations = " ".join(
        f"В паре {label} → {pred} истинная метка относится к теме "
        f"«{scenario_meanings[label]}», а предсказанная — к теме «{scenario_meanings[pred]}»."
        for (label, pred), _ in common
    )

    cls_text = ("Проверка с CLS не проводилась, поэтому численно сравнить способы pooling нельзя. "
                "Mean pooling агрегирует признаки всех настоящих токенов, включая специальные, "
                "а CLS использует только первый вектор. В замороженной модели качество зависит от того, "
                "насколько эти исходные признаки уже линейно разделяют сценарии; преимущество любого "
                "способа заранее не гарантировано.")
    if (ROOT / "frozen_cls" / "metrics.json").is_file():
        cls, _ = read_run("frozen_cls", test)
        delta = (cls["test_acc"] - scores["frozen"]) * 100
        cls_text += (f" В дополнительном запуске CLS accuracy составила {cls['test_acc']:.6f} "
                     f"против {scores['frozen']:.6f} у mean, разница {delta:+.2f} п.п.")

    text = f"""# Отчёт по разделу 4N

Где обучали: {args.hardware}.

## Результаты трёх запусков

| Запуск | Команда | Test accuracy | Время обучения, сек | Обучаемых параметров |
|---|---|---:|---:|---:|
{table}

Baseline (всегда calendar): 0.135. Accuracy пересчитана по всем {len(test)} примерам test.

## Вопросы

### 1. Почему порядок качества у трёх запусков именно такой?

Фактический порядок по убыванию test accuracy: {order}.
Замороженный rubert-tiny2 по сравнению со scratch изменил accuracy на {frozen_delta:+.2f} п.п.,
а полное дообучение по сравнению с frozen — на {tune_delta:+.2f} п.п.
Предобучение даёт контекстные представления и знание русского языка до знакомства с MASSIVE,
но замороженный энкодер не адаптирует эти признаки специально к 18 сценариям.
Fine-tuning обновляет представления под целевую разметку с небольшим learning rate;
модель scratch вынуждена изучать представления по 11 514 фразам.
Графики [scratch](scratch/loss_curve.png), [frozen](frozen/loss_curve.png) и
[finetune](finetune/loss_curve.png) показывают динамику обучения и валидации.
Наблюдаемые значения описывают один запуск с seed=42, а не гарантированный порядок для любых seed.

### 2. Какие сценарии лучшая модель путает чаще всего?

Лучшая модель: `{best}`, test accuracy = {best_metrics['test_acc']:.6f}.
По [матрице ошибок]({best}/confusion_matrix.png) наиболее частые направленные ошибки: {pair_text}.
Они составляют {sum(count for _, count in common)} из {len(errors)} неверных ответов.

| Фраза | Верный сценарий | Предсказание |
|---|---|---|
{error_table}

Примеры выбраны из реальных ошибочных предсказаний наиболее частых пар.
Границы сценариев определяются действием пользователя, а не только темой запроса:
слова, общие для разных сценариев, могут привести к неверной классификации.
{interpretations} Это возможное объяснение путаницы, а не доказанная причина решения модели.

### 3. Что изменится при переходе mean ↔ cls у замороженной модели?

{cls_text}
"""
    (ROOT / "report.md").write_text(text, encoding="utf-8")
    print("Report saved:", ROOT / "report.md")


if __name__ == "__main__":
    main()
