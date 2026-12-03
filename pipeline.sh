
#!/usr/bin/env bash

# Скриптовый конвейер: тесты -> среда -> запуск -> аудит покрытия

set -euo pipefail

LOG_DIR="logs/scripted"

mkdir -p "$LOG_DIR"

SESSION_LOG="$LOG_DIR/pipeline_session.log"

# Записываем полный вывод скриптового прогона
: > "$SESSION_LOG"
exec > >(tee -a "$SESSION_LOG") 2>&1

echo "== Этап 1: генерация тестов =="

opencode run --agent test-designer \
"Проанализируй src/ops/layernorm.py, создай тесты в tests/. Порог не нужен."

echo "== Этап 2: конфигурирование среды =="

opencode run --agent env-engineer \
"Создай requirements.txt и Dockerfile для проекта."

echo "== Этап 3: запуск автотестов =="

opencode run --agent test-runner \
"Установи зависимости и запусти pytest с покрытием. LOG_PATH=logs/scripted/last_run.log. Сохрани последние 50 строк вывода последней команды."

echo "== Этап 4: аудит покрытия =="

opencode run --agent coverage-auditor \
"Проанализируй coverage.xml. LOG_PATH=logs/scripted/last_run.log. Порог 80. Создай pipeline_result.json."

echo "== Результат конвейера =="

cat pipeline_result.json

