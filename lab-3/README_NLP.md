# Лабораторная работа 3. NLP

Классификация сценариев голосового ассистента на MASSIVE (ru).

## Запуск

[Google Colab](https://colab.research.google.com/github/DariaSide/deep-learning-/blob/lab-3/lab-3/hw3_nlp_run_all.ipynb)

```bash
pip install -r requirements-nlp-cpu.txt
python -m scripts.train_text --model scratch
python -m scripts.train_text --model pretrained
python -m scripts.train_text --model pretrained --unfreeze-backbone
```

Метрики, графики и предсказания сохраняются в `results/nlp/`. Бонус: B1.
