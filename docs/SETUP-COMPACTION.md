# SETUP-COMPACTION — компакция контекста для агентов на жёстких слотах ~100–200K

DSH 0.3.0-rc.1 (`@deepseek-ai/dsh-base` + `dsh-web-app`), профиль `desktop`. Движок компакции
не имеет (400 `context_length_exceeded` / `prompt is too long`), историю сжимает клиент.

## 1. Плагин и схема

- id `compaction-basic`, пакет `@deepseek-ai/dsh-compaction-basic` (`src/config.ts`,
  `src/types.ts`, README = таблица полей и формула). Поля: `thresholdRatio`,
  `headroomTokens`, `retainRatio`, `retainTokens`, `summarizationProvider`,
  `summarizationModel`, `maxTokens`, `compactionRetries`, `maxOverflowRetries`,
  `modelPolicies[]`, `auto`. Дефолты: 0.8 / 65536 / 0.16 / — / =`headroomTokens` / 1 / 1 / true.
- `modelPolicies` — `{provider, model, ...политика}` по ТОЧНОЙ паре; поля `contextWindow` в ней нет — окно берётся только из записи модели у адаптера.
- `thresholdTokens = floor(min(W * thresholdRatio, W - O - headroomTokens))`,
  `retainTokens = retainTokens ?? floor((W - O) * retainRatio)`, где `W` = `contextWindow`,
  `O` = `maxTokens` запроса (иначе `model.maxTokens`), `headroomTokens` (B) — бюджет вывода
  саммари (`maxTokens` по умолчанию = B). Невалидный конфиг отклоняет загрузку плагина.
- Активный экземпляр — в агент-пресете: `preset-ptc.config.plugins` → группа `compaction`
  (`isolate: compaction/toolResultPruner`) → строка `compaction-basic` без `config`. Хостовая копия
  выключена в `@deepseek-ai/dsh-web-app/cordis.patch.yml` (`- id: compaction-basic` `disabled: true`,
  там же `command-compact`), в `plugin_manager list_plugins` — `enabled: false`; топ-левел
  `- id: compaction-basic` в `cordis.patch.yml` правит ВЫКЛЮЧЕННУЮ копию и на агентов не влияет.

## 2. Модель: что зарегистрировано сейчас

`~/.dsh/profiles/desktop/cordis.patch.yml`, строка `- id: llm-pi-ai`, `providers.local-broker`
→ `models[].id: local`: `baseURL: http://homelab-1.tail24562f.ts.net:8096/v1` (broker),
`maxTokens: 16384`, **`contextWindow: 430000`**. Записи с `127.0.0.1:18090` в профиле нет.

При `430000` порог = min(344000, 430000−16384−65536) = 344000: компакция не начнётся до 344K,
а слот отдаст 400 уже на ~128K; `maxOverflowRetries` не спасёт, ведь саммари-запрос идёт по тому
же маршруту и в то же окно и тоже не влезает. `contextWindow` обязан равняться окну СЛОТА.

## 3. Арифметика (2026-12-15: окно 215 040; ниже — старые числа для 131 072)

**Окно 215 040** (6 слотов, 2026-12-15): W=215040, O=16384, B=16384 → threshold = min(0.8×215040=172032, 215040−32768=182272) = **172 032** (80 % окна), retainTokens 32768 < 172032. В профиле: thresholdRatio 0.8, headroomTokens 16384, maxTokens 8192, retainTokens 32768, compactionRetries 2, maxOverflowRetries 2; contextWindow 215040 (было 131072 → 146944 → 163840 → 215040).

## 3b. Арифметика для слота 131072 (старое окно)

`W = 131072`, `O = 16384`, `B = headroomTokens = 16384`, `thresholdRatio = 0.7`, `retainTokens = 32768`, `maxTokens` (саммари) `= 8192`:

- `0.7 × 131072` = **91750**; `W − O − B` = 98304 → порог = **91750** (70% окна); хвост 32768
  дословно → в саммари уходит ~58982 токена (45% окна).
- Саммари-запрос: вход ≤ 91750 + вывод 8192 = 99942 = 76% окна, запас 21130 покрывает
  пересборку system prompt и tools; обычный запрос на пороге 91750 + 16384 = 108134 (82.5%).
- Почему не 0.95: порог клампится до `W − O − B`, а при малом B саммари-запрос вылезет за `W`;
  правила `thresholdRatio <= 1 − (O+B)/W` (здесь 0.75) и `maxTokens <= headroomTokens <= B`.
- Дефолты на 128K плохи: порог = min(104857, 49152) = 49152 (37.5%), хвост 18350, саммари 65536.
- Другие окна: 102400 → B 8192, O 8192, ratio 0.7 (порог 69632), хвост 24576; 204800 → B 16384, O 16384, ratio 0.7 (порог 143360), хвост 32768.

## 4. Готовый конфиг

Правка A — одна строка в СУЩЕСТВУЮЩЕМ блоке `llm-pi-ai` (второй блок того же id не добавлять, `config` заменяется целиком):

```yaml
# providers.local-broker.models[local]
            contextWindow: 131072   # было 430000 = окно пула, не слота
            maxTokens: 16384        # O; выше ~16K не поднимать, иначе порог падает
```

Правка B — `config:` на строке `compaction-basic` внутри группы `compaction` пресета (проще через
редактор пресетов в UI: он сам перезапишет `preset-ptc.config.plugins`; руками это `- id:
preset-ptc` с полным списком `plugins`, где меняется только этот блок):

```yaml
          - id: compaction-basic
            name: '@deepseek-ai/dsh-compaction-basic'
            config:
              compactionRetries: 2        # глобально; 1M-облака остаются на 0.8/65536
              modelPolicies:
                - provider: local-broker
                  model: local
                  thresholdRatio: 0.7     # порог 91750 при W = 131072
                  headroomTokens: 16384   # B: вывод саммари + запас
                  maxTokens: 8192         # лимит вывода саммари (<= B)
                  retainTokens: 32768     # хвост дословно (24–32K рабочему агенту)
                  compactionRetries: 2
                  maxOverflowRetries: 2
```

Слотов под разными id (`local-a`…`local-h`) — своя запись `modelPolicies` на каждый (ключ точный).
`command-compact` уже в пресете → `/compact` работает; `tool-result-pruner` (8192/4096/1024) режет
крупные tool-output бесплатно, до вызова саммари.

## 5. Эквивалент в Claude Code

`CLAUDE_CODE_AUTO_COMPACT_WINDOW` — АБСОЛЮТНЫЙ порог в токенах: минимум 100000, не выше окна
модели, суффиксы `k`/`M` с v2.1.304+, дефолт ~400K на 1M-моделях с v2.1.334. В DSH это
`thresholdTokens`, т.е. `ratio = T / W` при `T <= W − O − B` (91750 при 131072 → 0.7); минимум
100K у Claude Code на 128K-слоте оставляет саммари ~28K, у DSH при 0.7 — ~39K.

## 6. Чек-лист проверки

1. `contextWindow` = 131072, загрузка без `TargetPressureConfigError` / `no context capacity`.
2. Налить сессию до ~91.7K измеренного давления (крупные tool-output, повторные чтения).
3. РОВНО одна компакция: карточка в чате + события `compaction/start` → `compaction/summary`
   → `compaction/end` в `~/.dsh/sessions/<ws>/session-<id>/session.v4.jsonl.zstd`
   (`zstd -dc ... | grep -c compaction/summary`).
4. Саммари-запрос без 400: нет `CONTEXT_WINDOW_EXCEEDED`, отчёт о сжатии даёт токены.
5. 3+ хода после: каждый запрос проходит, второй компакции сразу нет, агент помнит задачу.
6. `/compact` вручную — сжимает ниже порога и не падает.
7. Негатив: временно `contextWindow: 262144` → 400; `maxOverflowRetries` отрабатывает, если текст
   400 матчится `prompt is too long` / `context_length_exceeded` / `maximum context length is N`.
8. 8 параллельных агентов: у каждого свой слот, давление пула на порог не влияет.
