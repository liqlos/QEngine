# AGENTS.md — правила для агентов этой ветки

## Комментарии в коде запрещены

Любой код, который мы пишем в этом репозитории, не содержит комментариев: ни `//`, ни `/* */`, ни `#` в Python.
Причина: код пишут модели; устаревший комментарий врёт и сбивает следующую модель. «Зачем» — в сообщении коммита
и в `docs/`, а не в коде. Подробности и исключения: `docs/COMMENT-POLICY.md`.

Проверка перед PR: `python3 bench/w64/no_comments.py df5f18d..<branch>`.

## Прочее

* Правила измерения, статистики и цитирования: `docs/BENCH.md`. «Нет имени арма — нет числа».
* Реестр флагов: `docs/FLAGS.md`; аудит дефолтов: `docs/DEFAULTS-AUDIT.md`.
* Шесть агентов на паре карт (2026-12-15): `FLASH_KV_POOL_TOKENS=1290240` (пул) + `FLASH_MAX_SEQS=6` + `FLASH_SLOT_CAP_PCT=100` → окно 215 040 на агента; `FLASH_PP_LAYERS="24,16"`; `FLASH_EC_MARGIN_MB="256,2560"` (резерв только на мониторной GPU1). Пул НЕ ограничен `max_position_embeddings` — только VRAM. `docs/README.md` §1.2–1.3, `docs/SETUP-8AGENTS.md`.
* Точка входа по программе: `docs/README.md`.
* PR-ветки: `docs/PR-BRANCHES.md`, тела: `docs/PR-DESCRIPTIONS.md`. Ничего не пушим без решения владельца.

## Убирай за собой

Места на диске мало: после любой сборки или прогона чисти за собой.

* `docker builder prune -af` после серии сборок — build cache занимает десятки ГБ;
* старые образы: держи один prod + один test, остальное `docker rmi`;
* worktree: `git worktree remove --force <dir>` и `git worktree prune`;
* `/tmp`-каталоги прогонов удаляй, если результат уже в `bench/w64/results` или `docs/`;
* после сборки проверь `df -h /home/aleksei` и `docker system df`.
