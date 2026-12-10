# Sokrat AI

Sokrat AI — офлайн-репетитор по математике, физике, химии и информатике на русском и казахском языках. Сервис принимает задачу, верный ответ и ответ ученика. Он возвращает диагноз, 2–4 подсказки и проверочный вопрос без выдачи результата. [Официальное ТЗ](https://github.com/Pavlentiyys/ai-hackathon-example/blob/main/docs/TZ.md)

## Модель и данные

- Базовая модель — [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17). SFT обучает LoRA только на текстовых слоях attention с потерей на JSON ассистента и маркере конца хода. Конфигурация и SHA-256 входных данных закреплены в `training/config.json`.
- `data/train.csv` — 2 000 строк организаторов. `training.prepare` перепроверяет ответы, редактирует эталоны и делит примеры по группам тем и числовых шаблонов. Зафиксировано 1 634 обучающих и 353 валидационных записи, 13 записей ушли на ручную проверку. `data/check.csv` используется для бенчмарка. Дополнительных обучающих данных и моделей в пайплайне нет.
- `app/` использует общий с SFT системный промпт и JSON на входе. llama.cpp ограничивает ответ схемой. Сервис проверяет структуру, язык и распространённые формы раскрытия. Для отфильтрованного ответа доступны безопасные подсказки по предмету. Эффективность фильтрации косвенного раскрытия и качество предметного диагноза требуют отдельной оценки.
- Для llama.cpp используется до одного похожего примера из подготовленного train. Поиск работает локально и учитывает предмет, язык, статус ответа ученика, явно заданные операции и шкалы величин. При слабом совпадении сохраняется запрос без примера. Фильтр чинит поля с посторонним письмом и распознаёт поддерживаемые эквивалентные обозначения сложности. [Проверка Stage 06](docs/reports/stage-06/SUMMARY.md)
- Источники типов задач организатора — OpenStax (CC BY 4.0), MATH (MIT) и формат ЕНТ. [Описание данных](https://github.com/Pavlentiyys/ai-hackathon-example#данные)

## Kaggle и экспорт

Код запуска хранится в [kaggle/train_model.ipynb](kaggle/train_model.ipynb). Обнаружен [редактор Kaggle](https://www.kaggle.com/code/adilmadiuli/notebook26b142a484/edit/run/380760553). Ссылка на завершённую сохранённую версию с Output и доступ организаторов пока не подтверждены.

Локально проверен Output запуска `qwen35-sft-20261210-121643-691825` из коммита `78c56b2e2f4c14b0e365da3a253f0d135a17a6a0`. В образе используется Q8_0 из `checkpoint-103`.

В Kaggle требуется **GPU T4 ×2**, Internet On и точный 40-символьный `TEAM_REPO_COMMIT`. Укажите `TEAM_REPO_URL` с доступным из Kaggle HTTPS-репозиторием. Для закрытой разработки ноутбук также принимает путь к Git bundle, смонтированному через отдельный приватный Kaggle Dataset в `/kaggle/input/`. Для сдачи необходим доступ организаторов к GitHub и Notebook. Форма принимает приватный GitHub с `Pavlentiyys` в Collaborators.

Run All включает пробный оптимизационный шаг, три эпохи, сравнение с базовой моделью, слияние адаптера и экспорт Q8_0, Q5_K_M и Q4_K_M. В `artifacts.json` указан исходный коммит, в `export_manifest.json` — варианты GGUF, размеры и SHA-256. Для релиза выберите один проверенный вариант и сохраните его как `models/model.gguf`.

В [черновик релиза v1](https://github.com/MIKARASO-MIKA-MIYA/Sokrat-AI/releases/tag/untagged-f1ed0c3b9023b0e5f916) загружены проверенный `model.gguf`, SHA-256, лицензия Qwen и исходный `BENCH_REPORT.md`. После публикации используется [адрес релиза v1](https://github.com/MIKARASO-MIKA-MIYA/Sokrat-AI/releases/tag/v1).

## Лицензии релизных артефактов

Код проекта распространяется по [MIT](LICENSE). Базовая Qwen3.5-0.8B распространяется по [Apache-2.0](licenses/Qwen3.5-0.8B-LICENSE.txt). Релизный вес получен дообучением LoRA, объединением с базовой моделью и квантованием Q8_0. Для файла `model.gguf` подготовлена [контрольная сумма](docs/reports/stage-06/model.sha256).

## Сборка и проверка

Скачайте релизный `model.gguf` в `models/`. Docker образ использует проверенный digest официальной базы с llama.cpp b13075. Для финального запуска модель обязательна.

```bash
docker build -t sokrat-ai .
docker network create --internal sokrat-eval
docker run --rm --name sokrat-service --network sokrat-eval --cpuset-cpus=0-3 --cpus=4 \
  --memory=8g --memory-swap=8g --read-only --tmpfs /tmp:size=512m sokrat-ai
```

В отдельном терминале сверьте SHA-256 локального файла, веса в образе и артефакта релиза. Запустите полный бенч:

```bash
docker exec sokrat-service sha256sum /srv/tutor/models/model.gguf
docker run --rm --network sokrat-eval --entrypoint python3 \
  --mount "type=bind,source=$(pwd),target=/workspace" --workdir /workspace sokrat-ai \
  -m bench.run_bench --url http://sokrat-service:8000 --csv data/check.csv
```

К сдаче приложите созданный бенчем `BENCH_REPORT.md` с 100 записями и приложите тот же файл к релизной ревизии Git. Вес `model.gguf` размещается как файл GitHub Release. Полный отчёт формируется из прогона дообученной модели.

Для локального запуска заводской Qwen добавьте `-e ALLOW_BASE_MODEL=1` в `docker run`. Для проверки без весов установите `python -m pip install -r requirements.txt` и используйте `python -m bench.run_bench` с бэкендом rule. Тесты запускаются через `python -m unittest discover -s tests -v`. Для тензорных тестов требуется PyTorch, версии ML-зависимостей указаны в конфиге.

## Результаты и ограничения

Проверенный технический коммит — `87e89466c8970bf4247b80152dd8addc0a1c9aa5`. Из чистого клона собраны linux/amd64 и linux/arm64. В [BENCH_REPORT.md](BENCH_REPORT.md) находится полный прогон 100 задач на финальном Q8_0: 100 валидных JSON, 0 обнаруженных утечек, 1 полный fallback, средняя задержка 5,29 с.

На новых условиях модель может ошибаться в формулах, единицах и оценке рассуждения ученика. В полном прогоне это видно на задачах #39, #88 и #92. Казахская выдача местами неестественна. [Проверка артефактов и чек-лист сдачи](docs/reports/stage-07/SUMMARY.md)

[Использование ИИ-инструментов](docs/AI_USAGE.md) · [Лицензия MIT](LICENSE)
