#!/usr/bin/env bash

set -Eeuo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

LOG_DIR="logs/scripted"
mkdir -p "$LOG_DIR"

SESSION_LOG="$LOG_DIR/pipeline_session.log"

# Удаляем только результаты предыдущего текущего прогона.
# Резервные attempt_01_* и интерактивные результаты сохраняются.
rm -f "$LOG_DIR/last_run.log"
rm -f "$LOG_DIR/coverage.xml"
rm -f "$LOG_DIR/pipeline_result.json"
rm -f coverage.xml pipeline_result.json

: > "$SESSION_LOG"
exec > >(tee -a "$SESSION_LOG") 2>&1

# Проверяем конфигурацию агентов.
for agent in test-designer env-engineer test-runner coverage-auditor; do
    FILE=".opencode/agent/${agent}.md"

    if [[ ! -s "$FILE" ]]; then
        echo "ОШИБКА: отсутствует $FILE"
        exit 1
    fi

    if [[ "$(head -n 1 "$FILE")" != "---" ]]; then
        echo "ОШИБКА: некорректный frontmatter в $FILE"
        exit 1
    fi

    if ! grep -qx 'mode: all' "$FILE"; then
        echo "ОШИБКА: $agent должен иметь mode: all"
        exit 1
    fi
done

# Запуск агента с проверкой ошибок маршрутизации.
run_agent() {
    local agent="$1"
    local prompt="$2"

    echo
    echo "===== Агент: $agent ====="

    opencode run --agent "$agent" "$prompt"

    if grep -Eq 'is a subagent, not a primary agent|Invalid Tool' "$SESSION_LOG"; then
        echo "ОШИБКА: обнаружена проблема запуска агента $agent."
        exit 1
    fi
}

echo "===== Этап 1: генерация тестов ====="

run_agent test-designer \
"Проанализируй src/ops/layernorm.py. Создай или обнови tests/test_layernorm.py строго по своему контракту. Не запускай тесты и не используй терминал."

echo
echo "===== Этап 2: подготовка окружения ====="

run_agent env-engineer \
"Следуй своему контракту. Подготовь requirements.txt, Dockerfile и README.md с учётом структуры проекта. Не изменяй src/ и не используй терминал."

echo
echo "===== Этап 3: запуск автотестов ====="

run_agent test-runner \
"Строго следуй инструкциям .opencode/agent/test-runner.md. LOG_PATH=logs/scripted/last_run.log. Установи зависимости командой .venv/bin/python -m pip install -r requirements.txt. Запусти тесты ТОЧНО командой .venv/bin/python -m pytest tests/ -v --cov=src --cov-report=xml --cov-report=term. Не изменяй параметры команды и не заменяй XML-отчёт терминальным. Обязательно проверь создание coverage.xml. При ошибке остановись и верни FAIL."

# Проверяем результаты test-runner.
if [[ ! -s "$LOG_DIR/last_run.log" ]]; then
    echo "ОШИБКА: журнал test-runner отсутствует."
    exit 1
fi

if ! grep -Eq '[0-9]+ passed' "$LOG_DIR/last_run.log"; then
    echo "ОШИБКА: успешное завершение тестов не подтверждено."
    exit 1
fi

if grep -Eq '[1-9][0-9]* failed|[1-9][0-9]* error' "$LOG_DIR/last_run.log"; then
    echo "ОШИБКА: обнаружены упавшие тесты."
    exit 1
fi

if [[ ! -s coverage.xml ]]; then
    echo "ОШИБКА: coverage.xml не создан."
    exit 1
fi

echo "XML-отчёт покрытия успешно создан."

echo
echo "===== Этап 4: аудит покрытия ====="

run_agent coverage-auditor \
"Следуй своему контракту. Проанализируй coverage.xml из корня проекта. LOG_PATH=logs/scripted/last_run.log. Порог покрытия 80%. Создай pipeline_result.json. Используй только данные XML-отчёта."

# Проверяем итоговый JSON.
if [[ ! -s pipeline_result.json ]]; then
    echo "ОШИБКА: pipeline_result.json не создан."
    exit 1
fi

python3 -m json.tool pipeline_result.json > /dev/null

STATUS="$(python3 -c 'import json; print(json.load(open("pipeline_result.json", encoding="utf-8")).get("status", ""))')"

if [[ "$STATUS" != "PASS" && "$STATUS" != "FAIL" ]]; then
    echo "ОШИБКА: неизвестный статус аудита: $STATUS"
    exit 1
fi

# Сохраняем результаты отдельно от корневых файлов.
cp coverage.xml "$LOG_DIR/coverage.xml"
cp pipeline_result.json "$LOG_DIR/pipeline_result.json"

echo
echo "===== Результат конвейера ====="
cat pipeline_result.json

if [[ "$STATUS" != "PASS" ]]; then
    echo
    echo "КОНВЕЙЕР ЗАВЕРШЁН С FAIL."
    exit 1
fi

echo
echo "КОНВЕЙЕР ЗАВЕРШЁН УСПЕШНО."
