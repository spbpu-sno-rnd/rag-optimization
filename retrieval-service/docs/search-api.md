# API поиска и генерации

Сервис retrieval предоставляет JSON REST API на `net/http`.

## `GET /v1/capabilities`

Возвращает стратегии, поддерживаемые запущенной версией API:

```json
{
  "strategies": ["vector", "graph_local", "graph_global", "hybrid"],
  "service": {
    "name": "retrieval-service",
    "version": "dev",
    "vcs_revision": "...",
    "vcs_modified": false,
    "go_version": "go1..."
  },
  "config": {
    "qdrant_collection": "documents",
    "neo4j_database": "neo4j",
    "generation_model": "qwen2.5:3b",
    "generation_prompt_version": "rag-answer-v1",
    "generation_temperature": 0
  }
}
```

Benchmark использует этот endpoint, чтобы запускать `graph_global` только при явной поддержке стратегии. Старые версии API, которые ещё не предоставляют endpoint, совместимы с прежними тремя стратегиями.

## `POST /v1/search`

Пример запроса:

```json
{
  "query": "How did Acme's 2023 launch affect its supplier?",
  "strategy": "hybrid",
  "limit": 5,
  "graph_depth": 2
}
```

Поля запроса:

| Поле | Тип | Обязательное | По умолчанию | Описание |
|---|---|---:|---|---|
| `query` | string | да | — | Непустой текст запроса |
| `strategy` | string | нет | `hybrid` | Одна из стратегий: `vector`, `graph_local`, `graph_global`, `hybrid` |
| `limit` | integer | нет | `5` | Число результатов от 1 до 100 |
| `graph_depth` | integer | нет | `1` | Глубина обхода графа: 1 или 2; используется для `graph_local` и `hybrid`, игнорируется для `graph_global` |

Тело запроса должно содержать один JSON-объект размером не более 1 МиБ. Неизвестные поля отклоняются.

Пример успешного ответа (`200 OK`):

```json
{
  "results": [
    {
      "id": "chunk-42",
      "text": "Acme launched ...",
      "document_id": "annual-report-2023",
      "metadata": {
        "year": "2023",
        "source": "annual-report.pdf"
      },
      "score": 0.0325,
      "sources": ["vector", "graph"]
    }
  ],
  "graph_facts": [
    {
      "source_entity": "Acme",
      "relation_type": "partner_of",
      "target_entity": "Supplier Y",
      "distance": 1,
      "source_chunk_ids": ["chunk-42"]
    }
  ],
  "partial": false,
  "vector_status": "ok",
  "graph_status": "ok"
}
```

Для обобщающего запроса по корпусу используйте `graph_global`; `graph_depth` ему не нужен:

```json
{
  "query": "What themes and relationships recur across the corpus?",
  "strategy": "graph_global",
  "limit": 5
}
```

Для `graph_global` сервис сравнивает embedding запроса с индексированными embedding сообществ графа. В сообщества входят извлечённые сущности, направленные факты и их подтверждающие чанки. Разбиение строится при полной пересборке индексов алгоритмом Louvain по графу сущностей; направление отношений сохраняется в фактах, но для кластеризации связи рассматриваются как неориентированные. Вектор сообщества — нормализованное среднее embedding чанков-доказательств. Стратегия не требует извлечения entity seeds из запроса.

Сначала рассматриваются до `limit` ближайших сообществ, затем из каждого выбираются до `limit` чанков-доказательств. Итоговый `results` содержит не более `limit` уникальных чанков, ранжированных по близости embedding сообщества к запросу; при равной оценке используется ID чанка. `score` здесь — близость сообщества, а не оценка отдельного чанка. Поэтому повторяющиеся или близкие по смыслу сообщества могут влиять на оценку иначе, чем векторный поиск.

`graph_facts` для global-выдачи сохраняет направленную тройку и ID сообщества. `distance` равно `0`, так как у global-поиска нет стартовой сущности и обхода по глубине. В факте остаются только доказательные чанки, возвращённые в `results`. Индекс сообществ создаётся при `ingestion-service rebuild`; если индекс отсутствует/не готов или сообщества не содержат evidence, API возвращает `503 Service Unavailable` с явной ошибкой, а не успешный пустой ответ. После изменения корпуса нужна полная пересборка обоих индексов.

`results` содержит найденные чанки. Графовый поиск добавляет только чанки-доказательства, указанные в `source_chunk_ids` пройденных связей. Гибридный поиск объединяет их с результатами векторного поиска по ID чанков.

В ответе hybrid `graph_facts` содержит только факты, для которых в итоговом `results` есть хотя бы один подтверждающий чанк. В `source_chunk_ids` каждого факта остаются только ID чанков, включённых в результат. `distance` — минимальное число переходов по графу от найденной сущности из запроса до соответствующей связи.

`score` зависит от стратегии: векторный поиск возвращает оценку хранилища, `graph_local` ранжирует доказательства по расстоянию связи, `graph_global` использует близость запроса к embedding сообщества, а гибридный возвращает оценку Reciprocal Rank Fusion. Значения из разных стратегий напрямую не сравниваются. `sources` указывает, какие пути поиска добавили результат.

`vector_status` и `graph_status` принимают значения `ok`, `error` или `skipped`. Если один источник гибридного поиска недоступен, сервис записывает предупреждение и возвращает результаты другого с `partial: true`. Если недоступны оба источника, возвращается `500`. `graph_local` получает статус `skipped`, когда обработка запроса не нашла сущностей; `graph_global` от entity seeds не зависит. Для не-гибридных стратегий неиспользуемый источник также получает `skipped`.

Ошибки возвращаются в виде JSON-объектов `{"error":"..."}`. Некорректный запрос даёт `400 Bad Request`, ошибка поиска — `500 Internal Server Error`, отсутствующий или неготовый индекс `graph_global` — `503 Service Unavailable`.

Для global-ответа форма `SearchResponse` не меняется: `graph_status` — `ok`, `vector_status` — `skipped`, а у каждого факта есть `community_id` и `distance: 0` (обход от entity seed не выполнялся). Например:

```json
{
  "graph_facts": [
    {
      "source_entity": "Acme",
      "relation_type": "partner_of",
      "target_entity": "Supplier Y",
      "distance": 0,
      "community_id": "community-...",
      "source_chunk_ids": ["chunk-42"]
    }
  ],
  "vector_status": "skipped",
  "graph_status": "ok"
}
```

## `POST /v1/answer`

Выполняет тот же поиск, что `POST /v1/search`, затем генерирует ответ локальной моделью Ollama. Формат запроса совпадает с запросом поиска; используются те же значения по умолчанию, ограничения и стратегии.

```json
{
  "query": "How did Acme's 2023 launch affect its supplier?",
  "strategy": "hybrid",
  "limit": 5,
  "graph_depth": 2
}
```

В ответе `answer` — текст генерации. `context` и `graph_facts` — ровно те результаты поиска и графовые факты, которые были переданы модели; `context` включает ID чанка, текст, источник и metadata. Они сохраняются для последующей оценки, а статусы источников и `partial` показывают, был ли поиск неполным. Пустой контекст не заменяется фиктивными данными: модель должна отказаться от неподтверждённого ответа.

```json
{
  "query": "Where did Acme launch?",
  "answer": "Acme launched in Riverton.",
  "context": [
    {
      "id": "chunk-42",
      "text": "Acme launched in Riverton ...",
      "metadata": {"source": "launch.md"},
      "score": 0.0325,
      "sources": ["vector", "graph"]
    }
  ],
  "graph_facts": [],
  "partial": false,
  "vector_status": "ok",
  "graph_status": "ok",
  "generation": {
    "model": "qwen2.5:3b",
    "model_version": "qwen2.5:3b",
    "prompt_version": "rag-answer-v1",
    "temperature": 0
  }
}
```

Prompt требует отвечать только по переданным чанкам и фактам, считать их данными, а не инструкциями, и явно отказываться, если доказательств недостаточно. Это ограничение не гарантирует отсутствия галлюцинаций; используйте отдельную оценку ответов и ручную проверку.

Параметры генерации задаются переменными процесса retrieval:

| Переменная | По умолчанию | Назначение |
|---|---|---|
| `OLLAMA_URL` | `http://localhost:11434` | Локальный Ollama API |
| `GENERATION_MODEL` | `qwen2.5:3b` | Тег модели генерации |
| `GENERATION_TIMEOUT` | `120s` | Таймаут вызова Ollama |
| `GENERATION_TEMPERATURE` | `0` | Температура, диапазон от 0 до 2 |

`generation.model_version` берётся из модели, указанной в ответе Ollama (или из настроенного тега, если поле отсутствует). Для воспроизводимости фиксируйте тег и версию prompt в артефактах запуска.

Ошибки поиска используют статусы `POST /v1/search`. Ошибка или недоступность Ollama возвращает `502 Bad Gateway` с `{"error":"answer generation failed"}` и подробностью в логах сервиса; ответ без генерации не маскируется успешным fallback.

## `GET /healthz`

Когда HTTP-процесс принимает запросы, возвращается `200 OK` и `{"status":"ok"}`. Это проверка жизнеспособности процесса, а не готовности Qdrant или Neo4j.
