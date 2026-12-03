# Базовый образ: официальный PyTorch (CUDA runtime + Python)
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# Предсказуемый вывод и отсутствие .pyc в контейнере
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Сначала зависимости — слой кэшируется, пока не меняется requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Источники и тесты
COPY src/ ./src/
COPY tests/ ./tests/

# Запуск тестов по умолчанию
CMD ["pytest", "tests/", "-v", "--cov=src", "--cov-report=term-missing"]
