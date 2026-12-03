
#!/bin/bash

# Скриптовый конвейер: тесты -> среда -> запуск -> аудит покрытия
set -e
mkdir -p logs

echo "== Этап 1: генерация тестов =="
opencode run --agent test-designer \
"Проанализируй src/ops/layernorm.py, создай тесты в tests/. Порог не нужен."

echo "== Этап 2: конфигурирование среды =="
opencode run --agent env-engineer \
"Создай requirements.txt и Dockerfile для проекта."

echo "== Этап 3: запуск автотестов =="
opencode run --agent test-runner \
"Установи зависимости и запусти pytest с покрытием (coverage.xml)."

echo "== Этап 4: аудит покрытия =="
opencode run --agent coverage-auditor \
"Прочитай coverage.xml. Порог 80. Создай pipeline_result.json."

cat pipeline_result.json

