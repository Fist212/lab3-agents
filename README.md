# lab3-ai-agents — LayerNorm (учебная реализация)

Оператор `LayerNorm` (`src/ops/layernorm.py`) — нормализация по последнему
измерению с affine-параметрами, написанная на чистом PyTorch
(Triton-ядер в репозитории нет).

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Или через Docker (базовый образ `pytorch/pytorch`):

```bash
docker build -t lab3-ai-agents .
```

## Запуск тестов

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

В Docker:

```bash
docker run --rm lab3-ai-agents
```

## Структура

- `src/ops/layernorm.py` — реализация оператора `LayerNorm`
- `tests/test_layernorm.py` — сгенерированные тесты (эталон `torch.nn.LayerNorm`)
- `requirements.txt` — зафиксированные версии зависимостей
- `Dockerfile` — контейнер для воспроизводимого запуска
