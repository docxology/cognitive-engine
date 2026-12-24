# Memory System

The Memory System provides persistent storage and keyword-based retrieval for the
Cognitive Engine. It is implemented in `cognitive_engine/memory/` and exposes a
small, synchronous API.

## Components

- **`MemoryNode`** — one stored memory (`id`, `key`, `value`, `metadata`,
  timestamps, and access counters).
- **`MemoryStorage`** — the in-memory store with optional JSON persistence.
- **`RelevanceScoring`** — static scoring helpers for keyword match, recency,
  and access frequency.
- **`QueryEngine`** — scores and ranks memory dictionaries for a query.
- **`MemoryRetrieval`** — retrieves candidates from a `MemoryStorage` and ranks
  them with a `QueryEngine`.
- **`PervasiveMemory`** — the composition of storage and retrieval used by
  `HybridCognitiveEngine`.

## Storage

`MemoryStorage.add()` stores a value and returns a generated memory ID. When
`persistence_path` is set, it is treated as a **file path**, not a directory.
The parent directory is created if needed, and the file is written atomically
via a temporary file and `os.replace()`. Bare relative filenames such as
`"memories.json"` are valid and resolve against the current working directory.

```python
from cognitive_engine.memory import MemoryStorage

storage = MemoryStorage(persistence_path="./memory_store.json")

memory_id = storage.add(
    key="eiffel_tower",
    value="The Eiffel Tower is 330 meters tall and was completed in 1889.",
    metadata={"topic": "landmarks", "importance": 0.7}
)

record = storage.get(memory_id)
print(record["key"], record["metadata"]["topic"])

# Reload from the same persistence file in a fresh instance
reloaded = MemoryStorage(persistence_path="./memory_store.json")
print(len(reloaded.get_by_key("eiffel_tower")))
```

`MemoryStorage` also supports `delete(memory_id)`, `clear()`, `persist()`,
`load()`, and `get_by_key(key)`. `max_memories` bounds the store; the least
recently accessed nodes are trimmed when the limit is exceeded.

## Retrieval

`MemoryRetrieval.query(query_str, storage, k)` returns up to `k` memory
dictionaries ordered by relevance, each with an added `relevance_score`.

```python
from cognitive_engine.memory import MemoryStorage, MemoryRetrieval

storage = MemoryStorage()
storage.add("water_boiling_point", "Water boils at 100 degrees Celsius at sea level")
storage.add("great_barrier_reef", "The Great Barrier Reef is the largest coral reef system")

retrieval = MemoryRetrieval()
results = retrieval.query("boiling point of water", storage, k=2)

for result in results:
    print(result["key"], round(result["relevance_score"], 3))
```

`QueryEngine` and `RelevanceScoring` can be used directly to customize ranking:

```python
from cognitive_engine.memory import QueryEngine, RelevanceScoring

scoring = {
    "keyword": 0.7,
    "recency": 0.2,
    "frequency": 0.1
}
engine = QueryEngine(scoring_weights=scoring)

memories = [
    {"id": "1", "key": "climate", "value": "Sea levels are rising",
     "timestamp": 0, "access_count": 2},
    {"id": "2", "key": "sports", "value": "A football match",
     "timestamp": 0, "access_count": 0}
]
ranked = engine.search("rising sea levels", memories, k=1)
print(ranked[0]["key"])

print(RelevanceScoring.keyword_match("rising sea", memories[0]))
```

## Pervasive Memory

`PervasiveMemory` is the portal used by the engine. `store()` returns a memory
ID; `retrieve()` returns up to `k` relevant records.

```python
from cognitive_engine.memory import PervasiveMemory

memory = PervasiveMemory(storage_config={"persistence_path": "./memory_store.json"})

memory_id = memory.store(
    key="climate_change",
    value="Climate change is causing sea levels to rise",
    metadata={"topic": "climate"}
)

results = memory.retrieve("rising sea levels", k=5)
print(memory_id, results)
```

Configuration dictionaries are passed straight to `MemoryStorage` and
`MemoryRetrieval`:

```python
from cognitive_engine.memory import PervasiveMemory

memory = PervasiveMemory(
    storage_config={"max_memories": 500},
    retrieval_config={"cache_size": 50}
)
memory.store(key="note", value="Short-term note")
print(memory.retrieve("note", k=1))
```

## Persistence Guarantees

- `persistence_path` accepts an absolute or relative **file** path.
- Missing parent directories are created automatically.
- Writes go to a temporary file in the target directory and are swapped in with
  `os.replace()`; an interrupted write cannot truncate an existing store.
- `load()` runs automatically from the constructor when the file exists. A
  malformed file is reported and leaves the in-memory store empty.

## Best Practices

1. **Metadata Usage**: Include metadata that is useful to callers; the current
   retrieval scorer ranks primarily on `key` and `value` keywords.
2. **Persistence Paths**: Pass a complete filename (for example
   `"stores/memories.json"`); do not pass a bare directory name.
3. **Size Limits**: Set `max_memories` if the store grows over long sessions.
4. **Backoff on Errors**: Wrap persistence in application-level retries when
   the storage path is on a fragile filesystem.

## References

- Cognitive memory models
- JSON persistence with atomic replacement
- Keyword and recency-based retrieval
