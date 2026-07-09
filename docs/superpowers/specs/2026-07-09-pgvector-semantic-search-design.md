# pgvector Semantic Search Design

Date: 2026-07-09 Status: Approved

## Goal

Give PostgreSQL-backed agentsview the `semantic` and `hybrid` search modes that
today exist only on SQLite. `pg push` replicates the local active embedding
generation from `vectors.db` into pgvector tables, and `pg serve` answers
semantic and hybrid queries from PostgreSQL instead of returning HTTP 501.
Embeddings are never computed server-side: PostgreSQL is a passive replica of
locally built vectors.

## Decisions

| Decision                   | Choice                                                                                                                    |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Embedding source           | Push from local `vectors.db` via `pg push`; no PG-native build                                                            |
| Query embedding            | `pg serve` host configures its own embedding server (same `[vector.embeddings]` config as local builds)                   |
| Multi-machine generations  | Shared generation keyed by the existing config fingerprint                                                                |
| Vector storage             | `halfvec(N)` column with an HNSW cosine index, one chunk table per generation                                             |
| Modes                      | Both `semantic` and `hybrid` (hybrid fuses vector leg with the ILIKE leg via RRF)                                         |
| CockroachDB / no extension | Graceful skip: vector push emits a notice, semantic keeps returning 501                                                   |
| Push trigger               | Automatic phase of `pg push` when a local active generation exists; opt out with `--no-vectors` or `push_vectors = false` |
| Doc content                | Push full doc content into PG (accepted duplication) so snippets and hit anchoring reuse exact local mirror semantics     |

## Background

Local semantic search lives in `internal/vector/`: a disposable `vectors.db`
holds a mirror table of document units (`vector_messages`), generation
bookkeeping keyed by a config fingerprint (model, dimension, `max_input_chars`,
input suffix, doc-unit scheme, chunk overlap), and one sqlite-vec `vec0` table
per generation with full-precision float32 chunks queried by brute-force cosine
KNN. Search embeds the query for the active generation, rolls chunk hits up to
documents, hydrates from the mirror, and builds snippets from the mirror
content. Mode dispatch and RRF fusion live in `internal/db/search_content.go`;
the vector backend is reached through the `db.VectorSearcher` seam, which only
the SQLite `*db.DB` has today. `internal/postgres/search_content.go` validates
semantic filters for parity and then returns `db.ErrSemanticUnavailable`.

## Architecture

### 1. PostgreSQL schema

New DDL managed by `EnsureSchema` alongside the existing tables:

- `CREATE EXTENSION IF NOT EXISTS vector` — best-effort, mirroring the existing
  `pg_trgm` handling. If creation fails (CockroachDB, missing package,
  insufficient privilege), vector push is skipped with a one-line notice and
  serve keeps returning 501. No Cockroach-specific vector dialect.
- `vector_generations` — one row per embedding config: id, fingerprint (unique),
  model, dimension, created_at, and contributor bookkeeping (machine id → last
  push time) for observability.
- `vector_documents` — mirror of the local `vector_messages` table: doc_key
  (PK), session_id, source_uuid, ordinal, ordinal_end, subordinate,
  content_hash, content, offsets. Shared across generations, like locally.
- `vector_chunks_g<id>` — one table per generation: doc_key, seq, embedding
  `halfvec(N)`, with an HNSW cosine index created with the table. Per-
  generation tables are required because pgvector columns have a fixed typed
  dimension and HNSW requires it; this matches sqlite-vec's per-generation
  `vec0` tables. `halfvec` stays under HNSW's dimension limits (covers
  2560-dim qwen3-embedding-4b, which plain `vector` cannot index) and halves
  storage; float16 recall loss is negligible for these models.

`vector_documents.content` duplicates message text already in PG. This is
accepted: snippets and hit anchoring depend on bit-exact doc content (run-doc
concatenation separators, chunk offsets), and rebuilding it from PG `messages`
at query time would require duplicate extraction logic that can drift. Content
is TOAST-compressed.

Cross-generation document sharing: `vector_documents` is a single shared table
across generations, so a newer push can overwrite the content and offsets that
an older generation's chunks hydrate against. This is deliberate and mirrors the
local `vectors.db` semantics — one shared mirror table with per-generation chunk
tables, where an old generation's chunks already hydrate against the current
mirror content the same way. The skew is transient and self-heals on the next
re-push or re-embed, serve only ever targets one fingerprint-matched generation,
and generation-scoping the documents would duplicate the full document content
per generation for no read-path benefit. We accept it rather than fork the local
and PG mirror shapes.

### 2. Push path

- Vector push runs as a phase of `pg push` after sessions/messages, whenever a
  local active generation exists. Opt out with the `--no-vectors` CLI flag or
  `push_vectors = false` in `PGConfig` (settable in `[pg]` and per named
  target, like the existing `projects`/`exclude_projects` keys; default true).
  No new push command.
- Generation resolution: look up the PG generation by the local active
  generation's fingerprint; create it (plus its chunk table and HNSW index) if
  absent. Machines with matching embedding configs share one generation; a
  machine with a different config creates or joins its own. Serve picks the
  generation matching its encoder config, so partial coverage during a fleet
  config transition is visible rather than broken.
- Delta sync keeps its state in PG rather than the local sync-state store: a
  `vector_push_state(generation_id, session_id, doc_agg_hash)` table is
  written transactionally with the doc/chunk upserts, where `doc_agg_hash`
  aggregates the session's embedded doc `content_hash` values. Each push reads
  this pusher's owned rows in one query and skips sessions whose aggregate
  matches. State living with the data makes a PG reset self-healing (state and
  vectors vanish together), with no coupling to the session push's
  marker-coherence machinery. Within a changed session, docs and chunks are
  upserted by doc_key and PG rows whose doc_keys no longer exist locally are
  deleted.
- Eviction ownership follows the existing push-ownership model, not the raw
  `sessions.machine` value: row ownership in PG is established by the pusher's
  owner marker (`sessions.owner_marker` plus the scoped push-marker state that
  `push.go` already enforces), because machine names are aliasable and
  machine-counting cannot detect PG resets. Vector document and chunk
  deletions are therefore scoped to sessions this pusher owns per its owner
  marker / pushed session set, so multi-machine pushes do not fight.
- Only the active generation is pushed. A local `--full-rebuild` that changes
  the fingerprint creates a new PG generation; old generations linger until
  dropped via a small maintenance surface (`pg vectors list`,
  `pg vectors drop <id>`). No automatic cross-machine retirement.

### 3. Read path

- `pg serve` reads the same `[vector.embeddings]` server config used for local
  builds. At startup it fingerprints its configured model and looks for a
  matching PG generation. Found: wire a PG-backed vector searcher into
  `postgres.Store` and `HasSemantic()` returns true. Not found, or no encoder
  configured: semantic stays 501, with an error naming the expected vs.
  present fingerprints.
- The searcher implements the same seam shape as `db.VectorSearcher`: embed the
  query, run `ORDER BY embedding <=> $1::halfvec LIMIT k` against the
  generation's chunk table, roll chunk hits up to documents, hydrate and build
  snippets from `vector_documents`.
- `postgres.SearchContent` gets real `semantic` and `hybrid` branches. The RRF,
  rollup, and snippet helpers currently unexported in `internal/db` are
  exported or moved to a small shared package rather than duplicated, keeping
  backend parity by construction. The server layer's intent header
  requirement, 400/501/503 error mapping, and `db.ValidateSemanticFilter`
  apply unchanged.
- The hybrid keyword leg must honor the same unit-resolution contract as SQLite
  hybrid, not directly reuse the existing recency-ordered PG `ContentMatch`
  results. Like the SQLite path (`internal/db/search_content.go` keyword leg),
  PG hybrid resolves keyword message hits to document-unit keys via a
  `ResolveMessageUnits` equivalent backed by `vector_documents`, restricts the
  keyword leg to the embedded universe with the same scope semantics, fuses
  with the vector leg at unit keys via RRF, and builds snippets from hydrated
  doc content. ILIKE supplies the candidate messages (recency-ordered, since
  PG has no ranked text search); everything after candidate selection matches
  the SQLite contract.

Known ranking-quality difference: SQLite hybrid fuses against a BM25-ranked FTS5
leg; PG hybrid fuses against an unranked ILIKE leg ordered by recency. Mode
parity is preserved; leg ranking quality is documented as a limitation.

### 4. Error handling

- Extension unavailable: push prints one notice per run and skips the vector
  phase. Serve returns 501.
- Fingerprint mismatch at serve startup: semantic disabled with a clear message
  naming both fingerprints; the rest of the server is unaffected.
- Encoder unreachable at query time: map to `db.ErrSemanticTransient` (HTTP
  503), matching SQLite behavior.
- Partial coverage (some machines not yet pushed, or mid-transition): results
  are served from whatever is present; status surfaces report per-generation
  contributor and coverage information.

### 5. Testing

- pgtest-tagged integration tests: push→search round trip, fingerprint mismatch
  skip, delta re-push no-op, doc eviction on re-push, graceful no-extension
  fallback (notice emitted, semantic returns 501).
- The docker-compose test image and the CI service container switch to
  `pgvector/pgvector` (a stock postgres image lacks the extension).
- Cross-backend parity tests co-located with the feature, covering mode
  validation errors and result shape, per the established parity-test pattern.
- Unit tests for fingerprint→generation resolution and hybrid leg construction
  using fakes; the encoder is mocked at the HTTP boundary as in existing
  vector tests.

## Out of scope

- Server-side embedding builds against PG.
- CockroachDB native VECTOR support.
- tsvector/ts_rank full-text search for a ranked hybrid keyword leg.
- DuckDB mirror vector support.
- Automatic retirement/garbage collection of superseded PG generations.
