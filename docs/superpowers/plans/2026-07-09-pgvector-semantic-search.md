# pgvector Semantic Search Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use
> superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task-by-task. Steps use
> checkbox (`- [ ]`) syntax for tracking.

**Goal:** `pg push` replicates the local active embedding generation from
`vectors.db` into pgvector tables, and `pg serve` answers `semantic` and
`hybrid` search modes from PostgreSQL instead of returning HTTP 501.

**Architecture:** Push-based replication — embeddings are never computed
server-side. A new vector phase in `postgres.Sync.Push` reads embedded
docs/chunks from the local `vectors.db` (via a `VectorPushSource` seam
implemented over `vector.Index`), upserts them into PG tables
(`vector_generations`, `vector_documents`, one `halfvec(N)` chunk table per
generation with an HNSW cosine index), with delta state in a PG-side
`vector_push_state` table. On the read side, `postgres.Store` gains a
`db.VectorSearcher`-shaped seam; `pg serve` wires it at startup when its
`[vector.embeddings]` config fingerprint matches a PG generation.
Semantic/hybrid orchestration helpers currently unexported in `internal/db` are
exported so PG reuses them instead of duplicating.

**Tech Stack:** Go, pgvector (`halfvec` + HNSW), pgx/v5 stdlib driver,
sqlite-vec (read side of local vectors.db), testify, pgtest-tagged integration
tests.

**Spec:** `docs/superpowers/specs/2026-07-09-pgvector-semantic-search-design.md`
— read it before starting any task.

## Global Constraints

- All Go builds/tests need `CGO_ENABLED=1` and `-tags "fts5"`; PG integration
  tests additionally need `-tags "fts5,pgtest"` and `TEST_PG_URL` (run
  `make postgres-up` first, or `make test-postgres`).
- Tests use `github.com/stretchr/testify`: `require.X` for aborting checks,
  `assert.X` for independent checks. Never `if got != want { t.Fatalf }`.
  Table-driven where natural. `t.TempDir()` for temp dirs.
- After Go changes: `go fmt ./...` and `go vet ./...` (vet needs
  `CGO_ENABLED=1 go vet -tags fts5 ./...`) before committing.
- Backend parity: SQLite and PG semantic/hybrid must return the same validation
  errors (400 `SearchInputError` before the 501 capability gate) and the same
  result shape/ordering semantics.
- pgtest tests that need the `vector` extension must `t.Skip` when it is
  unavailable, so stock-postgres environments still pass.
- Commit after every task with a conventional message. No emojis anywhere. ≤100
  lines/function.
- Comment style: match the existing dense doc-comment style of
  `internal/postgres` and `internal/vector` (explain WHY and contracts, not
  WHAT).
- pgtest test files start with `//go:build pgtest` and use the existing
  `testSyncPG(t)` / PG test helpers in `internal/postgres/*_test.go` — read
  `internal/postgres/push_pg_test.go` first to copy the setup pattern.

______________________________________________________________________

### Task 1: `push_vectors` config key and `--no-vectors` flag

**Files:**

- Modify: `internal/config/config.go` (PGConfig struct ~line 61, `pgConfigKeys`
  ~line 84)
- Modify: `cmd/agentsview/pg.go` (PGPushConfig struct ~line 22)
- Modify: `cmd/agentsview/cli.go` (pg push flag registration — find with
  `rg -n '"full"' cmd/agentsview/cli.go`)
- Test: `internal/config/config_test.go` (add to existing file)

**Interfaces:**

- Produces: `config.PGConfig.PushVectors *bool` (toml `push_vectors`), method
  `func (p PGConfig) PushVectorsEnabled() bool` (nil → true).
  `PGPushConfig.NoVectors bool` set by the `--no-vectors` cobra flag.

- [ ] **Step 1: Write the failing test**

Add to `internal/config/config_test.go` (follow the file's existing config-load
test pattern for writing a temp config.toml and loading it — copy the setup from
a neighboring `TestLoad...` test):

```go
func TestPGConfigPushVectorsEnabled(t *testing.T) {
	tests := []struct {
		name string
		cfg  PGConfig
		want bool
	}{
		{"unset defaults to true", PGConfig{}, true},
		{"explicit false", PGConfig{PushVectors: boolPtr(false)}, false},
		{"explicit true", PGConfig{PushVectors: boolPtr(true)}, true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, tt.cfg.PushVectorsEnabled())
		})
	}
}

func boolPtr(b bool) *bool { return &b }
```

Also add a TOML round-trip case to whichever existing test parses `[pg]` blocks
(search `rg -n 'allow_insecure' internal/config/config_test.go` and mirror it):
a config with `push_vectors = false` under `[pg]` must load with
`PushVectorsEnabled() == false`, and a config without the key must load with
`true`.

- [ ] **Step 2: Run test to verify it fails**

Run:
`CGO_ENABLED=1 go test -tags fts5 ./internal/config/ -run TestPGConfigPushVectors -v`
Expected: FAIL (compile error: `PushVectors` undefined)

- [ ] **Step 3: Implement**

In `internal/config/config.go`:

```go
type PGConfig struct {
	URL             string   `toml:"url" json:"url"`
	Schema          string   `toml:"schema" json:"schema"`
	MachineName     string   `toml:"machine_name" json:"machine_name"`
	AllowInsecure   bool     `toml:"allow_insecure" json:"allow_insecure"`
	Projects        []string `toml:"projects" json:"projects,omitempty"`
	ExcludeProjects []string `toml:"exclude_projects" json:"exclude_projects,omitempty"`
	// PushVectors gates the vector phase of pg push. A pointer so an
	// absent key defaults to enabled without a load-time default pass.
	PushVectors *bool `toml:"push_vectors" json:"push_vectors,omitempty"`
}

// PushVectorsEnabled reports whether pg push should run its vector phase
// for this target; unset means enabled.
func (p PGConfig) PushVectorsEnabled() bool {
	return p.PushVectors == nil || *p.PushVectors
}
```

Add `"push_vectors": {},` to `pgConfigKeys`.

In `cmd/agentsview/pg.go`, add `NoVectors bool` to `PGPushConfig`. In
`cmd/agentsview/cli.go`, next to the existing pg push flags (e.g. `--full`),
register:

```go
cmd.Flags().BoolVar(&pushCfg.NoVectors, "no-vectors", false,
	"skip pushing semantic-search vectors")
```

- [ ] **Step 4: Run tests**

Run:
`CGO_ENABLED=1 go test -tags fts5 ./internal/config/ ./cmd/agentsview/ -count=1`
Expected: PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(config): add pg push_vectors key and --no-vectors flag"
```

______________________________________________________________________

### Task 2: vectors.db export API in `internal/vector`

**Files:**

- Create: `internal/vector/export.go`
- Test: `internal/vector/export_test.go`

**Interfaces:**

- Consumes: `Index` internals (`ix.db`, `ix.spec.DocsTable`,
  `ix.spec.stampsTable()`, `ix.spec.chunksTable()`, `ix.spec.VectorsPrefix`,
  `ix.metaGet`).
- Produces (used by Task 5's adapter):
    - `type ExportChunk struct { ChunkIndex int; Embedding []float32 }`
    - `type ExportDoc struct { DocKey, SessionID, SourceUUID string; Ordinal, OrdinalEnd int; Subordinate bool; OffsetsJSON, Content, ContentHash string; Chunks []ExportChunk }`
    - `type ActiveExport struct { Fingerprint, Model string; Ordinal int64; Dimension int }`
    - `func (ix *Index) ActiveExport(ctx context.Context) (ActiveExport, bool, error)`
      — false when no active generation.
    - `func (ix *Index) SessionEmbeddedDocHashes(ctx context.Context, genOrdinal int64) (map[string]string, error)`
      — session_id → sha256 aggregate over that session's embedded docs.
    - `func (ix *Index) ExportSessionDocs(ctx context.Context, genOrdinal int64, sessionID string) ([]ExportDoc, error)`

**Background you need:** kit's bookkeeping tables in vectors.db (created by
`go.kenn.io/kit/vector/sqlitevec`):
`message_vectors_generations(ordinal PK, gen_key UNIQUE, fingerprint, dimension, state)`,
`message_vectors_chunks(ordinal, doc_key, chunk_index, vec_rowid)`,
`message_vectors_stamps(ordinal, doc_key, revision)`, and one vec0 virtual table
per generation named `message_vectors_v<ordinal>` with a raw little-endian
float32 blob column `embedding`. A doc is "embedded" for a generation when a
stamps row exists with `revision = mirror.content_hash`. The mirror table is
`vector_messages` (see `internal/vector/index.go:29`). Rows parked at negative
ordinals by a concurrent Refresh must be excluded (`ordinal >= 0`), matching
`lookupMirrorDocs`.

- [ ] **Step 1: Write the failing test**

`internal/vector/export_test.go`. First read `internal/vector/build_test.go` to
find the existing helpers for opening a writable test Index, refreshing the
mirror from a fake `UnitSource`, and running `Build` with a fake encoder (they
exist — the build tests do exactly this). Reuse them verbatim. The test builds a
small index (2 sessions, one with a multi-message run doc), then:

```go
func TestExportRoundTrip(t *testing.T) {
	ctx := context.Background()
	ix, gen := newBuiltTestIndex(t) // helper: open temp index, refresh 2 sessions, build+activate with fake 4-dim encoder

	exp, ok, err := ix.ActiveExport(ctx)
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, gen.Fingerprint(), exp.Fingerprint)
	assert.Equal(t, 4, exp.Dimension)
	assert.NotEmpty(t, exp.Model)

	hashes, err := ix.SessionEmbeddedDocHashes(ctx, exp.Ordinal)
	require.NoError(t, err)
	require.Len(t, hashes, 2)

	docs, err := ix.ExportSessionDocs(ctx, exp.Ordinal, "session-1")
	require.NoError(t, err)
	require.NotEmpty(t, docs)
	for _, d := range docs {
		assert.Equal(t, "session-1", d.SessionID)
		assert.NotEmpty(t, d.ContentHash)
		require.NotEmpty(t, d.Chunks)
		for _, c := range d.Chunks {
			assert.Len(t, c.Embedding, 4)
		}
	}
}

func TestExportNoActiveGeneration(t *testing.T) {
	ctx := context.Background()
	ix := newEmptyTestIndex(t) // open temp index, no build
	_, ok, err := ix.ActiveExport(ctx)
	require.NoError(t, err)
	assert.False(t, ok)
}

func TestSessionEmbeddedDocHashesChangesWithContent(t *testing.T) {
	// Build, capture hashes, mutate one session's content in the fake
	// UnitSource, Refresh (without re-building), capture again: the
	// mutated session's docs are no longer stamped-at-current-revision,
	// so its aggregate must change (or the session must disappear when
	// no embedded docs remain); the untouched session's hash is stable.
}
```

Write `newBuiltTestIndex`/`newEmptyTestIndex` as thin wrappers over the existing
build_test helpers (do not reimplement encoder fakes).

- [ ] **Step 2: Run test to verify it fails**

Run: `CGO_ENABLED=1 go test -tags fts5 ./internal/vector/ -run TestExport -v`
Expected: FAIL (undefined: ActiveExport)

- [ ] **Step 3: Implement `internal/vector/export.go`**

```go
package vector

import (
	"context"
	"crypto/sha256"
	"database/sql"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
)

// ExportChunk is one embedded chunk of a document, decoded from the
// sqlite-vec blob back into float32s for replication to another backend.
type ExportChunk struct {
	ChunkIndex int
	Embedding  []float32
}

// ExportDoc is one embedded mirror document plus its chunk vectors, the
// unit pg push replicates. OffsetsJSON is the mirror's raw offsets column.
type ExportDoc struct {
	DocKey, SessionID, SourceUUID     string
	Ordinal, OrdinalEnd               int
	Subordinate                       bool
	OffsetsJSON, Content, ContentHash string
	Chunks                            []ExportChunk
}

// ActiveExport identifies the active generation for replication.
type ActiveExport struct {
	Fingerprint, Model string
	Ordinal            int64
	Dimension          int
}

// ActiveExport returns the active generation's identity, or ok=false when
// no generation is active (nothing to push).
func (ix *Index) ActiveExport(ctx context.Context) (ActiveExport, bool, error) {
	var exp ActiveExport
	err := ix.db.QueryRowContext(ctx,
		`SELECT ordinal, gen_key, dimension FROM `+ix.spec.generationsTable()+
			` WHERE state = 'active' ORDER BY ordinal LIMIT 1`,
	).Scan(&exp.Ordinal, &exp.Fingerprint, &exp.Dimension)
	if err == sql.ErrNoRows {
		return ActiveExport{}, false, nil
	}
	if err != nil {
		return ActiveExport{}, false, fmt.Errorf("lookup active generation: %w", err)
	}
	model, _, err := ix.metaGet(ctx, "gen_model:"+exp.Fingerprint)
	if err != nil {
		return ActiveExport{}, false, fmt.Errorf("lookup generation model: %w", err)
	}
	exp.Model = model
	return exp, true, nil
}

// SessionEmbeddedDocHashes returns, per session, a sha256 aggregate over
// the sorted (doc_key, content_hash) pairs of the session's docs embedded
// at their current revision in genOrdinal. pg push compares these against
// the aggregates stored in PG to skip unchanged sessions.
func (ix *Index) SessionEmbeddedDocHashes(
	ctx context.Context, genOrdinal int64,
) (map[string]string, error) {
	rows, err := ix.db.QueryContext(ctx, `
SELECT d.session_id, d.doc_key, d.content_hash
  FROM `+ix.spec.DocsTable+` d
  JOIN `+ix.spec.stampsTable()+` st ON st.doc_key = d.doc_key
 WHERE st.ordinal = ? AND st.revision = d.content_hash AND d.ordinal >= 0
 ORDER BY d.session_id, d.doc_key`, genOrdinal)
	if err != nil {
		return nil, fmt.Errorf("scan embedded doc hashes: %w", err)
	}
	defer rows.Close()

	out := make(map[string]string)
	var cur string
	h := sha256.New()
	flush := func() {
		if cur != "" {
			out[cur] = hex.EncodeToString(h.Sum(nil))
			h.Reset()
		}
	}
	for rows.Next() {
		var sessionID, docKey, contentHash string
		if err := rows.Scan(&sessionID, &docKey, &contentHash); err != nil {
			return nil, fmt.Errorf("scan embedded doc hash row: %w", err)
		}
		if sessionID != cur {
			flush()
			cur = sessionID
		}
		h.Write([]byte(docKey))
		h.Write([]byte{0})
		h.Write([]byte(contentHash))
		h.Write([]byte{'\n'})
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	flush()
	return out, nil
}

// ExportSessionDocs returns sessionID's embedded docs in genOrdinal with
// their chunk vectors decoded to float32.
func (ix *Index) ExportSessionDocs(
	ctx context.Context, genOrdinal int64, sessionID string,
) ([]ExportDoc, error) {
	rows, err := ix.db.QueryContext(ctx, `
SELECT d.doc_key, d.session_id, d.source_uuid, d.ordinal, d.ordinal_end,
       d.subordinate, d.offsets, d.content, d.content_hash
  FROM `+ix.spec.DocsTable+` d
  JOIN `+ix.spec.stampsTable()+` st ON st.doc_key = d.doc_key
 WHERE st.ordinal = ? AND st.revision = d.content_hash
   AND d.session_id = ? AND d.ordinal >= 0
 ORDER BY d.ordinal`, genOrdinal, sessionID)
	if err != nil {
		return nil, fmt.Errorf("export session docs: %w", err)
	}
	defer rows.Close()

	var docs []ExportDoc
	for rows.Next() {
		var d ExportDoc
		if err := rows.Scan(&d.DocKey, &d.SessionID, &d.SourceUUID,
			&d.Ordinal, &d.OrdinalEnd, &d.Subordinate,
			&d.OffsetsJSON, &d.Content, &d.ContentHash); err != nil {
			return nil, fmt.Errorf("scan export doc: %w", err)
		}
		docs = append(docs, d)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if err := rows.Close(); err != nil {
		return nil, err
	}

	vecTable := fmt.Sprintf("%s_v%d", ix.spec.VectorsPrefix, genOrdinal)
	for i := range docs {
		chunks, err := ix.exportDocChunks(ctx, vecTable, genOrdinal, docs[i].DocKey)
		if err != nil {
			return nil, err
		}
		docs[i].Chunks = chunks
	}
	return docs, nil
}

func (ix *Index) exportDocChunks(
	ctx context.Context, vecTable string, genOrdinal int64, docKey string,
) ([]ExportChunk, error) {
	rows, err := ix.db.QueryContext(ctx, `
SELECT c.chunk_index, v.embedding
  FROM `+ix.spec.chunksTable()+` c
  JOIN `+vecTable+` v ON v.rowid = c.vec_rowid
 WHERE c.ordinal = ? AND c.doc_key = ?
 ORDER BY c.chunk_index`, genOrdinal, docKey)
	if err != nil {
		return nil, fmt.Errorf("export chunks for %s: %w", docKey, err)
	}
	defer rows.Close()

	var chunks []ExportChunk
	for rows.Next() {
		var idx int
		var blob []byte
		if err := rows.Scan(&idx, &blob); err != nil {
			return nil, fmt.Errorf("scan chunk for %s: %w", docKey, err)
		}
		vec, err := decodeFloat32Blob(blob)
		if err != nil {
			return nil, fmt.Errorf("decode chunk %d of %s: %w", idx, docKey, err)
		}
		chunks = append(chunks, ExportChunk{ChunkIndex: idx, Embedding: vec})
	}
	return chunks, rows.Err()
}

// decodeFloat32Blob decodes sqlite-vec's raw little-endian float32 blob.
func decodeFloat32Blob(b []byte) ([]float32, error) {
	if len(b)%4 != 0 {
		return nil, fmt.Errorf("embedding blob length %d not a multiple of 4", len(b))
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
	}
	return out, nil
}
```

Note: the vec0 table name format `%s_v%d` mirrors kit's `Store.vecTable`. The
round-trip test catches drift if kit renames it.

- [ ] **Step 4: Run tests**

Run: `CGO_ENABLED=1 go test -tags fts5 ./internal/vector/ -count=1` Expected:
PASS (all existing tests too)

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(vector): add active-generation export API for pg push"
```

______________________________________________________________________

### Task 3: PG vector schema

**Files:**

- Create: `internal/postgres/vector_schema.go`
- Modify: `internal/postgres/schema.go` (call from `EnsureSchema`, next to the
  `createContentSearchIndexesPG` call — find with
  `rg -n createContentSearchIndexesPG internal/postgres/schema.go`)
- Test: `internal/postgres/vector_schema_pg_test.go`

**Interfaces:**

- Produces (used by Tasks 4, 8, 11, 12):

    - `func VectorExtensionAvailable(ctx context.Context, pg *sql.DB) (bool, error)`
      — probe only, no DDL.
    - `func ensureVectorBaseSchemaPG(ctx context.Context, pg *sql.DB) (bool, error)`
      — best-effort `CREATE EXTENSION IF NOT EXISTS vector`, then base tables
      when available; returns availability. Never fails EnsureSchema.
    - `func vectorChunkTable(genID int64) string` — `"vector_chunks_g<id>"`.
    - `func ensureVectorChunkTable(ctx context.Context, pg *sql.DB, genID int64, dimension int) error`
    - `func ensureVectorGeneration(ctx context.Context, pg *sql.DB, fingerprint, model string, dimension int) (int64, error)`
      — idempotent by fingerprint.
    - `func LookupVectorGeneration(ctx context.Context, pg *sql.DB, fingerprint string) (id int64, dimension int, ok bool, err error)`

- [ ] **Step 1: Write the failing pgtest test**

`internal/postgres/vector_schema_pg_test.go` (build tag `pgtest`; copy
connection setup from an existing `*_pg_test.go`):

```go
//go:build pgtest

func TestEnsureVectorBaseSchema(t *testing.T) {
	pg := testPG(t) // existing helper opening TEST_PG_URL with a fresh schema
	ctx := context.Background()

	available, err := ensureVectorBaseSchemaPG(ctx, pg)
	require.NoError(t, err)
	if !available {
		t.Skip("pgvector extension unavailable")
	}

	// Idempotent.
	_, err = ensureVectorBaseSchemaPG(ctx, pg)
	require.NoError(t, err)

	id, err := ensureVectorGeneration(ctx, pg, "fp-1", "test-model", 4)
	require.NoError(t, err)
	id2, err := ensureVectorGeneration(ctx, pg, "fp-1", "test-model", 4)
	require.NoError(t, err)
	assert.Equal(t, id, id2)

	require.NoError(t, ensureVectorChunkTable(ctx, pg, id, 4))
	require.NoError(t, ensureVectorChunkTable(ctx, pg, id, 4)) // idempotent

	gotID, dim, ok, err := LookupVectorGeneration(ctx, pg, "fp-1")
	require.NoError(t, err)
	require.True(t, ok)
	assert.Equal(t, id, gotID)
	assert.Equal(t, 4, dim)

	_, _, ok, err = LookupVectorGeneration(ctx, pg, "fp-missing")
	require.NoError(t, err)
	assert.False(t, ok)
}
```

Adapt `testPG(t)` to whatever the existing pgtest helper is actually named
(check `internal/postgres/push_pg_test.go`); if only a full-Sync helper exists,
use its underlying `*sql.DB`.

- [ ] **Step 2: Run to verify it fails**

Run:
`make postgres-up && TEST_PG_URL="postgres://agentsview_test:agentsview_test_password@localhost:5433/agentsview_test?sslmode=disable" CGO_ENABLED=1 go test -tags "fts5,pgtest" ./internal/postgres/ -run TestEnsureVectorBaseSchema -v`
Expected: FAIL (undefined functions). Note: until Task 13 swaps the docker
image, the extension probe will return false and the test will skip — to
exercise it locally now, run a pgvector container:
`docker run --rm -d -p 5434:5432 -e POSTGRES_USER=agentsview_test -e POSTGRES_PASSWORD=agentsview_test_password -e POSTGRES_DB=agentsview_test pgvector/pgvector:pg16`
and point TEST_PG_URL at 5434.

- [ ] **Step 3: Implement `internal/postgres/vector_schema.go`**

```go
package postgres

import (
	"context"
	"database/sql"
	"fmt"
	"log"
)

// vectorBaseDDL creates the backend-agnostic vector tables. Chunk tables
// are per-generation (fixed halfvec dimension) and created lazily by
// ensureVectorChunkTable. vector_documents mirrors the local vectors.db
// mirror table (internal/vector/index.go messageMirrorDDL); vector_push_state
// is the pusher-side delta state, written transactionally with doc/chunk
// upserts so a PG reset wipes state and data together (self-healing).
const vectorBaseDDL = `
CREATE TABLE IF NOT EXISTS vector_generations (
    id          BIGSERIAL PRIMARY KEY,
    fingerprint TEXT NOT NULL UNIQUE,
    model       TEXT NOT NULL,
    dimension   INTEGER NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS vector_generation_machines (
    generation_id BIGINT NOT NULL,
    machine       TEXT NOT NULL,
    last_push_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (generation_id, machine)
);
CREATE TABLE IF NOT EXISTS vector_documents (
    doc_key      TEXT PRIMARY KEY,
    session_id   TEXT NOT NULL,
    source_uuid  TEXT NOT NULL DEFAULT '',
    ordinal      INTEGER NOT NULL,
    ordinal_end  INTEGER NOT NULL,
    subordinate  BOOLEAN NOT NULL DEFAULT FALSE,
    offsets      TEXT NOT NULL DEFAULT '[]',
    content      TEXT NOT NULL,
    content_hash TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_vector_documents_session_ordinal
    ON vector_documents (session_id, ordinal);
CREATE TABLE IF NOT EXISTS vector_push_state (
    generation_id BIGINT NOT NULL,
    session_id    TEXT NOT NULL,
    doc_agg_hash  TEXT NOT NULL,
    PRIMARY KEY (generation_id, session_id)
);
`

// VectorExtensionAvailable reports whether the pgvector extension is
// installed in this database (probe only; no DDL).
func VectorExtensionAvailable(ctx context.Context, pg *sql.DB) (bool, error) {
	var one int
	err := pg.QueryRowContext(ctx,
		`SELECT 1 FROM pg_extension WHERE extname = 'vector'`).Scan(&one)
	if err == sql.ErrNoRows {
		return false, nil
	}
	if err != nil {
		return false, fmt.Errorf("probing pgvector extension: %w", err)
	}
	return true, nil
}

// ensureVectorBaseSchemaPG best-effort-installs pgvector and creates the
// base vector tables. Like createContentSearchIndexesPG it never fails
// schema setup: CockroachDB, a missing package, or a role without CREATE
// privilege leave semantic search unavailable (501) with a one-line notice.
func ensureVectorBaseSchemaPG(ctx context.Context, pg *sql.DB) (bool, error) {
	if _, err := pg.ExecContext(ctx,
		`CREATE EXTENSION IF NOT EXISTS vector`); err != nil {
		log.Printf("pg schema: pgvector unavailable, semantic search disabled: %v", err)
	}
	available, err := VectorExtensionAvailable(ctx, pg)
	if err != nil || !available {
		return false, err
	}
	if _, err := pg.ExecContext(ctx, vectorBaseDDL); err != nil {
		return false, fmt.Errorf("creating vector base schema: %w", err)
	}
	return true, nil
}

// vectorChunkTable names generation genID's chunk table. Per-generation
// tables are required: pgvector columns have a fixed typed dimension and
// HNSW requires it (mirrors sqlite-vec's per-generation vec0 tables).
func vectorChunkTable(genID int64) string {
	return fmt.Sprintf("vector_chunks_g%d", genID)
}

// ensureVectorChunkTable creates genID's halfvec chunk table and its HNSW
// cosine index. halfvec stays under HNSW's dimension limits (covers
// 2560-dim models plain vector cannot index) and halves storage.
func ensureVectorChunkTable(
	ctx context.Context, pg *sql.DB, genID int64, dimension int,
) error {
	table := vectorChunkTable(genID)
	if _, err := pg.ExecContext(ctx, fmt.Sprintf(`
CREATE TABLE IF NOT EXISTS %s (
    doc_key     TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    embedding   halfvec(%d) NOT NULL,
    PRIMARY KEY (doc_key, chunk_index)
)`, table, dimension)); err != nil {
		return fmt.Errorf("creating %s: %w", table, err)
	}
	if _, err := pg.ExecContext(ctx, fmt.Sprintf(
		`CREATE INDEX IF NOT EXISTS idx_%s_hnsw ON %s
		 USING hnsw (embedding halfvec_cosine_ops)`, table, table)); err != nil {
		return fmt.Errorf("creating %s hnsw index: %w", table, err)
	}
	return nil
}

// ensureVectorGeneration registers fingerprint's generation, returning its
// id. Machines with matching embedding configs share one generation.
func ensureVectorGeneration(
	ctx context.Context, pg *sql.DB, fingerprint, model string, dimension int,
) (int64, error) {
	if _, err := pg.ExecContext(ctx, `
INSERT INTO vector_generations (fingerprint, model, dimension)
VALUES ($1, $2, $3) ON CONFLICT (fingerprint) DO NOTHING`,
		fingerprint, model, dimension); err != nil {
		return 0, fmt.Errorf("registering vector generation: %w", err)
	}
	id, _, ok, err := LookupVectorGeneration(ctx, pg, fingerprint)
	if err != nil {
		return 0, err
	}
	if !ok {
		return 0, fmt.Errorf("vector generation %q vanished after insert", fingerprint)
	}
	return id, nil
}

// LookupVectorGeneration resolves a config fingerprint to its PG
// generation, the read-side gate pg serve checks at startup.
func LookupVectorGeneration(
	ctx context.Context, pg *sql.DB, fingerprint string,
) (int64, int, bool, error) {
	var id int64
	var dim int
	err := pg.QueryRowContext(ctx,
		`SELECT id, dimension FROM vector_generations WHERE fingerprint = $1`,
		fingerprint).Scan(&id, &dim)
	if err == sql.ErrNoRows {
		return 0, 0, false, nil
	}
	if err != nil {
		return 0, 0, false, fmt.Errorf("looking up vector generation: %w", err)
	}
	return id, dim, true, nil
}
```

In `internal/postgres/schema.go`, inside `EnsureSchema` right after the
`createContentSearchIndexesPG(...)` call, add:

```go
	if _, err := ensureVectorBaseSchemaPG(ctx, db); err != nil {
		log.Printf("pg schema: vector schema setup failed: %v", err)
	}
```

(Best-effort at the EnsureSchema level too — a partial vector failure must not
break session push/serve.)

- [ ] **Step 4: Run tests** (against a pgvector container, see Step 2)

Run:
`TEST_PG_URL=... CGO_ENABLED=1 go test -tags "fts5,pgtest" ./internal/postgres/ -run TestEnsureVectorBaseSchema -v`
Expected: PASS. Also run the full non-pgtest suite:
`CGO_ENABLED=1 go test -tags fts5 ./internal/postgres/ -count=1` — PASS.

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(postgres): add pgvector base schema with per-generation halfvec chunk tables"
```

______________________________________________________________________

### Task 4: vector push phase in `postgres.Sync`

**Files:**

- Create: `internal/postgres/vector_push.go`
- Modify: `internal/postgres/sync.go` (SyncOptions ~line 185, Sync struct,
  `New`)
- Modify: `internal/postgres/push.go` (call phase near the end of `Push`, where
  `PushResult` is finalized; extend `PushResult` — find with
  `rg -n 'type PushResult' internal/postgres/`)
- Test: `internal/postgres/vector_push_pg_test.go`

**Interfaces:**

- Consumes: Task 3's schema helpers; `s.pushMarkerID()` (push.go:721);
  `s.machine` (Sync's machine name field — check its actual name in sync.go's
  `New`).
- Produces:
    - `type VectorGenerationInfo struct { Fingerprint, Model string; Dimension int }`
    - `type VectorPushChunk struct { ChunkIndex int; Embedding []float32 }`
    - `type VectorPushDoc struct { DocKey, SessionID, SourceUUID string; Ordinal, OrdinalEnd int; Subordinate bool; OffsetsJSON, Content, ContentHash string; Chunks []VectorPushChunk }`
    - `type VectorPushSource interface { Generation(ctx context.Context) (VectorGenerationInfo, bool, error); SessionDocHashes(ctx context.Context) (map[string]string, error); SessionDocs(ctx context.Context, sessionID string) ([]VectorPushDoc, error) }`
    - `SyncOptions.VectorSource VectorPushSource` (nil → phase skipped)
    - `type VectorPushResult struct { Skipped bool; SkippedReason string; SessionsPushed, SessionsUnchanged, DocsPushed, ChunksPushed, DocsDeleted, SessionsEvicted int }`
    - `PushResult.Vectors VectorPushResult`
    - `func halfvecLiteral(v []float32) string` (also used by Task 8's query path)

**Behavior (from spec):**

1. Skip with reason when: source nil; source has no active generation; extension
   unavailable (`ensureVectorBaseSchemaPG` false).
1. `ensureVectorGeneration` + `ensureVectorChunkTable`; upsert
   `vector_generation_machines (generation_id, machine, last_push_at=now())`.
1. Delta: `local := source.SessionDocHashes(ctx)`. PG state for owned sessions:
    ```sql
    SELECT ps.session_id, ps.doc_agg_hash, s.owner_marker
      FROM vector_push_state ps
      LEFT JOIN sessions s ON s.id = ps.session_id
     WHERE ps.generation_id = $1
    ```
    A state row whose session row is gone (LEFT JOIN miss) is stale regardless of
    owner → evict. A state row whose `owner_marker` differs from this pusher's
    marker belongs to another machine → leave untouched, and also skip that
    session if it appears in `local` (ownership conflict, mirrors the session
    push's skip).
1. For each session in `local` whose aggregate differs from PG state (or has no
   state): verify ownership
   (`SELECT owner_marker FROM sessions WHERE id = $1`; missing session row →
   skip, the session phase didn't push it; different marker → skip and count
   conflict), then in ONE transaction: upsert docs
   (`INSERT ... ON CONFLICT (doc_key) DO UPDATE SET session_id=EXCLUDED.session_id, source_uuid=..., ordinal=..., ordinal_end=..., subordinate=..., offsets=..., content=..., content_hash=EXCLUDED.content_hash`),
   delete this session's chunk rows for this generation whose doc_key is not
   in the new doc set or whose content_hash changed (simplest correct:
   `DELETE FROM vector_chunks_g<id> WHERE doc_key IN (SELECT doc_key FROM vector_documents WHERE session_id=$1)`
   then re-insert all chunks for the session — sessions are small; per-doc
   surgical deletes are premature optimization), insert chunks (multi-row
   VALUES, `$n::halfvec` params via `halfvecLiteral`, chunked to ≤200 rows per
   statement), upsert `vector_push_state`.
1. Evict: sessions with PG state (owned or orphaned per rule 3) absent from
   `local`: in one tx delete their chunk rows (this generation), delete their
   `vector_push_state` row, and delete their `vector_documents` rows ONLY
   where no other generation's chunk table still references the doc_key (loop
   over `SELECT id FROM vector_generations`,
   `NOT EXISTS (SELECT 1 FROM vector_chunks_g<otherID> WHERE doc_key = d.doc_key)`).
1. Wire into `Push`: after the session-push phase completes successfully and
   before the final result return,
   `if s.vectorSource != nil { result.Vectors, err = s.pushVectors(ctx); if err != nil { return result, fmt.Errorf("vector push: %w", err) } }`.
   Sessions are already committed at that point; a vector failure surfaces
   as a push error without undoing them.

`halfvecLiteral`:

```go
// halfvecLiteral renders v in pgvector's text input format ("[1,2,3]"),
// bound as a parameter and cast with ::halfvec.
func halfvecLiteral(v []float32) string {
	var b strings.Builder
	b.WriteByte('[')
	for i, f := range v {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatFloat(float64(f), 'g', -1, 32))
	}
	b.WriteByte(']')
	return b.String()
}
```

- [ ] **Step 1: Write the failing pgtest test**

`internal/postgres/vector_push_pg_test.go` (build tag `pgtest`; skip when
`VectorExtensionAvailable` is false). Use a fake source:

```go
type fakeVectorSource struct {
	gen    VectorGenerationInfo
	hasGen bool
	hashes map[string]string
	docs   map[string][]VectorPushDoc
}

func (f *fakeVectorSource) Generation(ctx context.Context) (VectorGenerationInfo, bool, error) {
	return f.gen, f.hasGen, nil
}
func (f *fakeVectorSource) SessionDocHashes(ctx context.Context) (map[string]string, error) {
	return f.hashes, nil
}
func (f *fakeVectorSource) SessionDocs(ctx context.Context, id string) ([]VectorPushDoc, error) {
	return f.docs[id], nil
}
```

Test cases (each pushes real sessions first via the existing pgtest push helpers
so `sessions` rows exist with this pusher's owner marker):

1. `TestVectorPushRoundTrip`: 2 sessions, 3 docs, 4-dim vectors → after `Push`,
   assert `vector_generations` has the fingerprint; chunk table row counts
   match; `vector_documents` rows match; `vector_push_state` has both
   sessions; `result.Vectors.DocsPushed == 3`.
1. `TestVectorPushDeltaNoop`: push twice with unchanged source → second result
   has `SessionsUnchanged == 2, DocsPushed == 0`.
1. `TestVectorPushContentChange`: mutate one session's agg hash + doc content →
   only that session re-pushed.
1. `TestVectorPushEviction`: remove a session from the source maps → its chunks
   \+ state gone; its doc rows gone (no other generation references them).
1. `TestVectorPushNoActiveGeneration`: `hasGen=false` → `result.Vectors.Skipped`
   with reason, no tables touched.
1. `TestVectorPushSharedDocAcrossGenerations`: push gen A, then a source with a
   new fingerprint (gen B) missing one of gen A's sessions → gen A's chunks
   and that session's doc rows survive a gen-B eviction pass.

Write each with require/assert; count rows with plain `QueryRow(...).Scan(&n)`.

- [ ] **Step 2: Run to verify failure**

Run:
`TEST_PG_URL=... CGO_ENABLED=1 go test -tags "fts5,pgtest" ./internal/postgres/ -run TestVectorPush -v`
Expected: FAIL (undefined types)

- [ ] **Step 3: Implement `internal/postgres/vector_push.go`** per the Behavior
  spec above. Keep `pushVectors` under 100 lines by splitting:
  `resolveVectorGeneration`, `readVectorPushState`, `pushVectorSession` (one
  tx), `evictVectorSessions`, `pruneOrphanVectorDocs`. Store the source on
  Sync in `New` from `SyncOptions.VectorSource`.

- [ ] **Step 4: Run tests**

Run:
`TEST_PG_URL=... CGO_ENABLED=1 go test -tags "fts5,pgtest" ./internal/postgres/ -run TestVectorPush -v`
→ PASS Run:
`TEST_PG_URL=... CGO_ENABLED=1 go test -tags "fts5,pgtest" ./internal/postgres/ -count=1`
→ PASS (no regressions)

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(postgres): push vectors.db active generation as a pg push phase"
```

______________________________________________________________________

### Task 5: CLI/daemon wiring of the vector push source

**Files:**

- Create: `cmd/agentsview/vector_push_source.go`
- Modify: `cmd/agentsview/archive_write_backend.go` (both `postgres.New` call
  sites, lines ~327 and ~577)
- Modify: `internal/server/huma_routes_push.go` (~line 116) and
  `internal/server/server.go` (new Option)
- Modify: `cmd/agentsview/pg.go` (`writePGPushSummary` vector line; pass
  NoVectors through)
- Test: `cmd/agentsview/vector_push_source_test.go`

**Interfaces:**

- Consumes: Task 2 export API, Task 4 `postgres.VectorPushSource`, Task 1 config
  gates.
- Produces:
    - `func newVectorPushSource(appCfg config.Config) postgres.VectorPushSource` —
      returns nil when `[vector]` is disabled; otherwise a lazy adapter that
      opens vectors.db read-only on first use
      (`vector.Open(ctx, path, true, appCfg.Vector.Embeddings.MaxInputChars)`;
      vectors.db path: reuse however `embed_scheduler.go` derives it —
      `rg -n 'vectors.db' cmd/agentsview/`). A missing file or no active
      generation reports `(VectorGenerationInfo{}, false, nil)`.
    - `server.WithVectorPushSource(src postgres.VectorPushSource) server.Option` —
      stored on the server, passed into the daemon push's
      `postgres.SyncOptions`.

**Gating rule (single place):** the source is attached to
`SyncOptions.VectorSource` only when
`target.PG.PushVectorsEnabled() && !cfg.NoVectors && appCfg.Vector.Enabled`
(check the exact enabled-field name via
`rg -n 'Vector.*Enabled|requireVectorEnabled' internal/config/config.go cmd/agentsview/`).
Daemon path: the daemon has no per-invocation flag, so `--no-vectors` must
travel in the daemon push HTTP request (`cmd/agentsview/daemon_push.go` request
struct + `internal/server/huma_routes_push.go` handler) — add a `NoVectors bool`
JSON field mirroring how `Full` travels.

- [ ] **Step 1: Write the failing test**

`cmd/agentsview/vector_push_source_test.go`:

```go
func TestNewVectorPushSourceDisabled(t *testing.T) {
	cfg := config.Config{} // [vector] disabled
	assert.Nil(t, newVectorPushSource(cfg))
}

func TestVectorPushSourceMissingFile(t *testing.T) {
	cfg := enabledVectorConfig(t) // helper: minimal enabled [vector] config with DataDir=t.TempDir()
	src := newVectorPushSource(cfg)
	require.NotNil(t, src)
	_, ok, err := src.Generation(context.Background())
	require.NoError(t, err)
	assert.False(t, ok) // no vectors.db yet -> nothing to push, not an error
}
```

Plus a round-trip test that builds a tiny index via the Task 2 test helpers
(exported or duplicated minimally), points the adapter at it, and asserts
`Generation` ok, `SessionDocHashes` non-empty, and `SessionDocs` mapping fields
across (ExportDoc → VectorPushDoc is a mechanical copy; assert every field).

- [ ] **Step 2: Run to verify failure** —
  `CGO_ENABLED=1 go test -tags fts5 ./cmd/agentsview/ -run TestVectorPushSource -v`
  → FAIL

- [ ] **Step 3: Implement.** Adapter sketch:

```go
// vectorPushSource adapts a read-only vector.Index to
// postgres.VectorPushSource, opening vectors.db lazily so pg push targets
// with vectors disabled never touch the file.
type vectorPushSource struct {
	cfg    config.Config
	mu     sync.Mutex
	ix     *vector.Index
	export vector.ActiveExport
	ok     bool
	opened bool
}
```

`open()` under mu:
`vector.Open(ctx, vectorsDBPath(cfg), true, cfg.Vector.Embeddings.MaxInputChars)`;
treat a missing file (os.IsNotExist via os.Stat first) as `ok=false` without
error; then `ActiveExport`. `Generation` returns
`{Fingerprint, Model, Dimension}` from the export. `SessionDocs` maps
`[]vector.ExportDoc` → `[]postgres.VectorPushDoc` field-by-field. Wire the three
construction sites + daemon request field + summary line:

```go
if result.Vectors.Skipped {
	if result.Vectors.SkippedReason != "" {
		fmt.Fprintf(w, "Vectors: skipped (%s)\n", result.Vectors.SkippedReason)
	}
} else {
	fmt.Fprintf(w, "Vectors: %d session(s) pushed, %d unchanged, %d docs, %d chunks\n",
		result.Vectors.SessionsPushed, result.Vectors.SessionsUnchanged,
		result.Vectors.DocsPushed, result.Vectors.ChunksPushed)
}
```

- [ ] **Step 4: Run tests** —
  `CGO_ENABLED=1 go test -tags fts5 ./cmd/agentsview/ ./internal/server/ -count=1`
  → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(cli): wire vectors.db push source into pg push and daemon push"
```

______________________________________________________________________

### Task 6: export shared semantic-search helpers from `internal/db`

**Files:**

- Modify: `internal/db/search_content.go` (renames)
- Modify: every internal caller/test
  (`rg -n 'rrfMerge|unitRanked|mergedUnit|scopeExcludes|unitFusionKey|messageFusionKey|applySubordinatePenalty|semanticSnippet|semanticOverfetchMin' internal/db/`)

**Interfaces:**

- Produces (consumed by Tasks 9-10):
  `type RankedUnit struct { Key string; Subordinate bool }` (was
  `unitRanked`), `type FusedUnit struct { Unit RankedUnit; Score float64 }`
  (was `mergedUnit`; fields exported),
  `func RRFMerge(legs [][]RankedUnit, limit int) []FusedUnit`,
  `func ScopeExcludes(scope string, subordinate bool) bool`,
  `func UnitFusionKey(sessionID string, ordinalStart int) string`,
  `func MessageFusionKey(sessionID string, ordinal int) string`,
  `func ApplySubordinatePenalty(hits []VectorHit) []VectorHit`,
  `func (f ContentSearchFilter) SemanticSnippet(content, approx string) string`,
  `const SemanticOverfetchMin = 200`.

This is a pure mechanical rename (behavior unchanged, existing tests are the
safety net). Keep doc comments, updating the names inside them.

- [ ] **Step 1: Rename** with `gofmt -r` or careful sed, e.g.:

```bash
cd internal/db
sed -i '' -e 's/\brrfMerge\b/RRFMerge/g' -e 's/\bunitRanked\b/RankedUnit/g' \
  -e 's/\bmergedUnit\b/FusedUnit/g' -e 's/\bscopeExcludes\b/ScopeExcludes/g' \
  -e 's/\bunitFusionKey\b/UnitFusionKey/g' -e 's/\bmessageFusionKey\b/MessageFusionKey/g' \
  -e 's/\bapplySubordinatePenalty\b/ApplySubordinatePenalty/g' \
  -e 's/\bsemanticSnippet\b/SemanticSnippet/g' \
  -e 's/\bsemanticOverfetchMin\b/SemanticOverfetchMin/g' *.go
```

Then export FusedUnit's fields: `unit` → `Unit`, `score` → `Score` (these are
only referenced in search_content.go and its tests — fix references by hand, NOT
sed, since `score` is a common identifier).

- [ ] **Step 2: Run the package tests**

Run: `CGO_ENABLED=1 go test -tags fts5 ./internal/db/ -count=1` Expected: PASS
(pure rename)

- [ ] **Step 3: Build everything** — `CGO_ENABLED=1 go build -tags fts5 ./...` →
  OK

- [ ] **Step 4: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "refactor(db): export semantic fusion helpers for backend reuse"
```

______________________________________________________________________

### Task 7: export chunk-anchor helper from `internal/vector`

**Files:**

- Modify: `internal/vector/search.go` (refactor `resolveHit` internals into an
  exported helper)
- Test: `internal/vector/search_test.go` (add)

**Interfaces:**

- Produces (consumed by Task 8):
  `func DocAnchor(content string, offsets []db.UnitOffset, docOrdinal, chunkIndex, maxInputChars int) (anchorOrdinal int, snippet string)`
  — for a user doc (empty offsets) returns `(docOrdinal, chunk snippet)`;
  for a run doc, the member anchor + member-local snippet, exactly
  `resolveHit`'s semantics.

- [ ] **Step 1: Write the failing test** — construct a run doc's content/offsets
  inline (two members joined with "\\n\\n"), call `DocAnchor` with
  `maxInputChars` large enough for a single chunk, assert the anchor is the
  member containing the chunk center and the snippet is a substring of that
  member's text; a second case with empty offsets returns `docOrdinal` and a
  whole-content snippet; a third case with an out-of-range chunkIndex returns
  an empty snippet for user docs and the anchor member's span text for run
  docs (the documented fallback).

- [ ] **Step 2: Run to verify failure** —
  `CGO_ENABLED=1 go test -tags fts5 ./internal/vector/ -run TestDocAnchor -v`
  → FAIL

- [ ] **Step 3: Implement**

```go
// DocAnchor resolves the anchor ordinal and display snippet for a matched
// chunk of a document, for backends that store the mirror elsewhere (the
// PG vector searcher). It mirrors resolveHit exactly: user documents
// (empty offsets) anchor to their own ordinal with a chunk snippet; run
// documents anchor to the member whose rune span contains the chunk's
// center, with a member-local snippet.
func DocAnchor(
	content string, offsets []db.UnitOffset,
	docOrdinal, chunkIndex, maxInputChars int,
) (int, string) {
	split := kitvec.SplitOptions{
		MaxRunes: maxInputChars,
		Overlap:  ChunkOverlap(maxInputChars),
	}
	if len(offsets) == 0 {
		return docOrdinal, chunkSnippet(content, chunkIndex, split)
	}
	return resolveRunAnchor(content, offsets, chunkIndex, split)
}
```

Refactor: extract the body of `(ix *Index) snippet` into package-level
`chunkSnippet(content string, chunkIndex int, split kitvec.SplitOptions) string`
and `(ix *Index) resolveRunHit` into package-level
`resolveRunAnchor(content string, offsets []db.UnitOffset, chunkIndex int, split kitvec.SplitOptions) (int, string)`;
the methods become one-line delegators passing `ix.split`. `resolveHit` behavior
is unchanged — existing search tests prove it.

- [ ] **Step 4: Run tests** —
  `CGO_ENABLED=1 go test -tags fts5 ./internal/vector/ -count=1` → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "refactor(vector): export DocAnchor chunk-anchoring helper"
```

______________________________________________________________________

### Task 8: PG vector searcher

**Files:**

- Create: `internal/postgres/vector_search.go`
- Modify: `internal/postgres/store.go` (Store fields),
  `internal/postgres/messages.go` (HasSemantic)
- Test: `internal/postgres/vector_search_pg_test.go`

**Interfaces:**

- Consumes: Task 3 (`vectorChunkTable`), Task 4 (`halfvecLiteral`), Task 7
  (`vector.DocAnchor`),
  `db.VectorSearcher`/`db.VectorHit`/`db.MessageRef`/`db.UnitRef`,
  `db.ErrSemanticTransient`.
- Produces (consumed by Tasks 9-11):
    - `type QueryEncodeFunc func(ctx context.Context, text string) ([]float32, error)`
    - `func NewVectorSearcher(pg *sql.DB, genID int64, dimension, maxInputChars int, encode QueryEncodeFunc) db.VectorSearcher`
    - On Store: `func (s *Store) SetVectorSearcher(v db.VectorSearcher)`,
      `func (s *Store) getVectorSearcher() db.VectorSearcher`,
      `func (s *Store) SetSemanticUnavailableReason(reason string)` +
      `func (s *Store) semanticUnavailableError() error` (wraps
      `db.ErrSemanticUnavailable` with the reason when set), `HasSemantic()`
      returns wired-status.

**SemanticSearch contract** (mirror `vector.Index.Search` + `searcherAdapter`):

1. `encode(ctx, query)` → on error return
   `fmt.Errorf("%w: %v", db.ErrSemanticTransient, err)`.
1. Validate `len(vec) == dimension`.
1. Chunk-level KNN, exactly kit's pattern (query k chunks, rollup to docs,
   truncate):
    ```sql
    SELECT doc_key, chunk_index, 1 - (embedding <=> $1::halfvec) AS score
    FROM vector_chunks_g<id>
    ORDER BY embedding <=> $1::halfvec
    LIMIT $2
    ```
1. Rollup by doc in Go: keep the first (best) row per doc_key, preserve order,
   truncate to limit.
1. Hydrate:
   `SELECT doc_key, session_id, ordinal, ordinal_end, subordinate, offsets, content FROM vector_documents WHERE doc_key = ANY($1)`;
   drop hits whose doc vanished (parity with `hydrateHits`).
1. Per hit: unmarshal offsets JSON to `[]db.UnitOffset`;
   `anchorOrdinal, snippet := vector.DocAnchor(content, offsets, ordinal, chunkIndex, maxInputChars)`;
   build
   `db.VectorHit{SessionID, Ordinal: anchorOrdinal, OrdinalStart: ordinal, OrdinalEnd: ordinalEnd, Subordinate, Score, Snippet}`.

**ResolveMessageUnits contract** (mirror `vector.Index.ResolveMessageUnits`):
per ref via one prepared statement:

```sql
SELECT doc_key, ordinal, ordinal_end, subordinate
  FROM vector_documents
 WHERE session_id = $1 AND ordinal <= $2
 ORDER BY ordinal DESC LIMIT 1
```

`sql.ErrNoRows` or `ref.Ordinal > ordinal_end` → zero UnitRef. Result parallel
to refs.

- [ ] **Step 1: Write the failing pgtest test** — seed
  `vector_generations`/`vector_documents`/chunk table directly with 3 docs
  (one run doc with 2 members and 2 chunks, two user docs) and hand-written
  4-dim unit vectors chosen so cosine ranking is deterministic; fake encoder
  returns a fixed query vector. Assert: hit order matches expected cosine
  order; rollup keeps one hit per doc; run-doc hit anchors to the correct
  member ordinal with a member-local snippet; a doc_key deleted between KNN
  and hydrate is dropped (delete the doc row, keep chunks, assert no error and
  no hit); encoder error surfaces `db.ErrSemanticTransient` via `errors.Is`;
  `ResolveMessageUnits` table-driven cases: inside-unit, gap-between-units,
  before-first-unit, exact ordinal_end boundary.

- [ ] **Step 2: Run to verify failure** —
  `TEST_PG_URL=... CGO_ENABLED=1 go test -tags "fts5,pgtest" ./internal/postgres/ -run TestPGVectorSearcher -v`
  → FAIL

- [ ] **Step 3: Implement.** Store additions in store.go:

```go
	vectorMu                  sync.RWMutex
	vectorSearcher            db.VectorSearcher
	semanticUnavailableReason string
```

`HasSemantic` in messages.go becomes:

```go
// HasSemantic reports whether a PG vector searcher was wired at startup
// (pg serve found a generation matching its embeddings fingerprint).
func (s *Store) HasSemantic() bool { return s.getVectorSearcher() != nil }
```

- [ ] **Step 4: Run tests** — pgtest searcher tests + full package → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(postgres): pg-backed VectorSearcher over pgvector chunk tables"
```

______________________________________________________________________

### Task 9: PG semantic search mode

**Files:**

- Create: `internal/postgres/search_content_semantic.go`
- Modify: `internal/postgres/search_content.go` (mode gate, lines 38-50)
- Test: `internal/postgres/search_content_semantic_pg_test.go`

**Interfaces:**

- Consumes: Task 8 searcher/seam, Task 6 exported db helpers,
  `buildPGSessionBaseFilter` (sessions.go:310), `db.ValidateSemanticFilter`,
  `pgSessionFilter` (search_content.go:81).

- Produces (the second and later declarations are shared internals reused by
  Task 10):

    ```go
    func (s *Store) searchContentSemanticPG(ctx context.Context, f db.ContentSearchFilter) (db.ContentSearchPage, error)

    func (s *Store) semanticAllowedSessionIDsPG(ctx context.Context, f db.ContentSearchFilter, ids []string) (map[string]bool, error)

    type pgSemanticHitInfo struct {
    	project, agent, role, timestamp, content string
    	relationshipType, parentSessionID        string
    	isSidechain                              bool
    }

    func (s *Store) enrichSemanticHitsPG(ctx context.Context, hits []db.VectorHit) (map[db.MessageRef]pgSemanticHitInfo, error)
    ```

**Mirror `internal/db.searchContentSemantic` exactly**
(search_content.go:790-858), with PG idioms:

- Mode gate replacement in `SearchContent`:

    ```go
    if f.Mode == "semantic" || f.Mode == "hybrid" {
    	if err := db.ValidateSemanticFilter(f); err != nil {
    		return db.ContentSearchPage{}, err
    	}
    	if s.getVectorSearcher() == nil {
    		return db.ContentSearchPage{}, s.semanticUnavailableError()
    	}
    	if f.Mode == "semantic" {
    		return s.searchContentSemanticPG(ctx, f)
    	}
    	return s.searchContentHybridPG(ctx, f) // Task 10; return unavailable error until then
    }
    ```

- `k := max(f.Limit*4, db.SemanticOverfetchMin)`; overfetch → session-scope
  filter → `db.ScopeExcludes` → `db.ApplySubordinatePenalty` → enrich →
  assemble with `f.SemanticSnippet(info.content, h.Snippet)` and
  `Score: &score`.

- `semanticAllowedSessionIDsPG`:
  `where, args := buildPGSessionBaseFilter(semanticPGSessionFilter(f))` where
  `semanticPGSessionFilter` = `pgSessionFilter(f)` plus
  `ChildExemptOneShot: true`; query
  `SELECT id FROM sessions WHERE <where> AND id = ANY($n)` (pgx binds `[]string`
  directly).

- `enrichSemanticHitsPG`:

    ```sql
    SELECT m.session_id, s.project, s.agent, m.role, m.ordinal,
           COALESCE(m.timestamp::text, ''), m.content,
           COALESCE(s.relationship_type, ''), COALESCE(s.parent_session_id, ''),
           COALESCE(m.is_sidechain, FALSE)
      FROM (SELECT unnest($1::text[]) AS session_id, unnest($2::int[]) AS ordinal) h
      JOIN messages m ON m.session_id = h.session_id AND m.ordinal = h.ordinal
      JOIN sessions s ON s.id = m.session_id
    ```

    (Check `messages.is_sidechain` column existence/name in
    `internal/postgres/schema.go` first; adjust COALESCE if NOT NULL.) Key the
    result map by `db.MessageRef{SessionID, Ordinal}`.

- [ ] **Step 1: Write the failing pgtest test** — seed sessions/messages via the
  existing pgtest push/store helpers plus vector tables from Task 8's seeding
  helper (extract it into a shared `seedVectorFixture(t, pg)` if not already).
  Cases: (1) basic ranked results with snippets from message content,
  `Location == "message"`, `OrdinalRange` spanning the run; (2) project filter
  excludes non-matching sessions; (3) `Scope: "top"` drops subordinate units,
  `Scope: "subordinate"` keeps only them; (4) subordinate penalty reorders (a
  subordinate unit ranked 1st by score falls below a top-level ranked 2nd,
  exactly `TestApplySubordinatePenalty`-style expectations from internal/db
  tests — copy a case); (5) no searcher wired → `db.ErrSemanticUnavailable`
  with the configured reason string; (6) bad cursor/source →
  `db.SearchInputError` (parity).

- [ ] **Step 2: Run to verify failure** → FAIL

- [ ] **Step 3: Implement** per the mirror contract above.

- [ ] **Step 4: Run tests** — pgtest semantic tests + full package with and
  without pgtest tag → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(postgres): semantic search mode backed by pgvector"
```

______________________________________________________________________

### Task 10: PG hybrid search mode

**Files:**

- Modify: `internal/postgres/search_content_semantic.go` (add hybrid; or create
  `search_content_hybrid.go` if the file passes 400 lines)
- Test: `internal/postgres/search_content_hybrid_pg_test.go`

**Interfaces:**

- Consumes: Task 9's leg/enrich helpers, Task 6
  `db.RRFMerge`/`db.UnitFusionKey`/`db.MessageFusionKey`, searcher
  `ResolveMessageUnits`, `db.PostgresSystemPrefixSQL`,
  `db.UnitAnchor`/`db.DeriveUnitRanges` + `fillAnchorMetaPG` (unit_range.go —
  read `deriveLexicalUnitsPG` first), `pgContentSearchPredicate`
  (search_content.go:164).
- Produces:
  `func (s *Store) searchContentHybridPG(ctx context.Context, f db.ContentSearchFilter) (db.ContentSearchPage, error)`.

**Mirror `internal/db.searchContentHybrid`** (search_content.go:991-1263) with
the keyword leg substitution the spec requires:

- Vector leg: identical to the SQLite `hybridVectorLeg` shape, using Task 9's
  overfetch+filter code (extract the shared part).

- Keyword leg (`hybridKeywordLegPG`): batched candidate fetch
  (`maxHybridFTSBatches = 4` — reuse the db constant by exporting it in Task 6
  if convenient, otherwise define a local one with a comment pointing at the
  SQLite twin), each batch:

    ```sql
    SELECT m.session_id, m.ordinal, m.content
      FROM messages m
      JOIN sessions s ON s.id = m.session_id
     WHERE <term-AND ILIKE predicate on m.content>
       AND m.role IN ('user','assistant') AND m.is_system = FALSE
       AND <db.PostgresSystemPrefixSQL("m.content", "m.role")>
       AND m.session_id IN (SELECT id FROM sessions WHERE <buildPGSessionBaseFilter(semanticPGSessionFilter(f))>)
     ORDER BY COALESCE(s.ended_at, s.started_at, s.created_at) DESC NULLS LAST,
              m.session_id ASC, m.ordinal ASC
     LIMIT $k OFFSET $batch*k
    ```

    The term-AND predicate: `kf := f; kf.Mode = "fts"` then
    `pgContentSearchPredicate("m.content", kf, escapeLike(f.Pattern), pb)` (this
    yields one ILIKE per prepared FTS term, implicit AND). Recency ordering is
    the documented PG keyword ranking (no BM25). Display snippet approx text:
    window the content around the first case-insensitive pattern occurrence —
    `off := max(db.CaseInsensitiveIndex(content, f.Pattern), 0)` and slice ±60
    bytes rune-snapped via `pgSnippetBounds`; this approx is only used for
    centering by `SemanticSnippet`, redaction always runs on full content.

- Unit resolution per batch: `searcher.ResolveMessageUnits(refs)`; unit hits
  adopt `db.UnitFusionKey(unit.SessionID, unit.OrdinalStart)` + unit
  span/subordinate, keep their own ordinal as anchor and their keyword snippet
  (FTS-anchor-override parity); unit-less hits get `db.MessageFusionKey` and
  structural classification: build `db.UnitAnchor` values via
  `fillAnchorMetaPG`-equivalent metadata (reuse the existing
  `fillAnchorMetaPG` — read its signature in unit_range.go and call it,
  mapping results into anchors exactly like
  `internal/db.classifyUnitlessHybridHits` does with `Sidechain`,
  `Embeddable`, `Missing`), then `db.DeriveUnitRanges(ctx, s, anchors)`
  (confirm the PG Store already satisfies the interface `DeriveUnitRanges`
  takes — `deriveLexicalUnitsPG` calls it, so it does), and
  `subordinate = sidechain || db.SubordinateSession(relationship, parentSessionID)`.

- Scope filter with `db.ScopeExcludes` before appending to the leg; dedup by key
  across batches (earlier batch wins); stop when a batch returns < k rows or
  the leg holds ≥ k entries.

- Fuse:
  `merged := db.RRFMerge([][]db.RankedUnit{vecLeg.ranked, kwLeg.ranked}, f.Limit)`;
  keyword display wins for shared keys; enrich via `enrichSemanticHitsPG`;
  assemble like Task 9 with `Score: &m.Score`.

- [ ] **Step 1: Write the failing pgtest test** — cases: (1) a unit found by
  both legs fuses to one match with the keyword anchor/snippet; (2) a
  vector-only unit and a keyword-only unit both appear; (3) a keyword hit
  outside the embedded universe (no vector_documents unit) survives at message
  granularity with a structurally derived range; (4) scope filtering applies
  to both legs; (5) parity spot-check of RRF ordering: two legs with known
  ranks produce the order `db.RRFMerge` produces (compute expected in the test
  via the exported function).

- [ ] **Step 2: Run to verify failure** → FAIL

- [ ] **Step 3: Implement** per the contract above. Wire the
  `f.Mode == "hybrid"` branch left stubbed in Task 9.

- [ ] **Step 4: Run tests** — full pgtest + non-pgtest package runs → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(postgres): hybrid search mode fusing pgvector and ILIKE legs"
```

______________________________________________________________________

### Task 11: `pg serve` startup wiring and fingerprint gate

**Files:**

- Modify: `cmd/agentsview/pg.go` (`runPGServe`, after `CheckDataVersionCompat`
  and before `server.New`)
- Test: `cmd/agentsview/pg_serve_vector_test.go` (unit-test the extracted
  helper, not the whole serve path)

**Interfaces:**

- Consumes: `vectorGeneration` (embeddings.go:238), `newVectorEncoder`
  (embeddings.go:260), `postgres.LookupVectorGeneration`,
  `postgres.NewVectorSearcher`, `store.SetVectorSearcher`,
  `store.SetSemanticUnavailableReason`, `kitvec.EncodeBatched`.

- Produces:
  `func wirePGServeVectorSearch(ctx context.Context, appCfg config.Config, store *postgres.Store) error`
  — never fatal; on any miss it sets the unavailable reason and logs.

- [ ] **Step 1: Write the failing test** for the decision logic, extracted as a
  pure helper so it is testable without PG:

```go
// resolvePGServeVectorState classifies startup state into (wire, reason).
func resolvePGServeVectorState(vectorEnabled, genFound bool, wantFP, foundFPs string) (bool, string)
```

Cases: vector disabled → `(false, "")` (plain 501, no custom reason); enabled +
found → `(true, "")`; enabled + not found →
`(false, "semantic search: PG has no embedding generation matching fingerprint <wantFP> (present: <foundFPs>); run 'agentsview pg push' from a machine with a matching [vector.embeddings] config")`.

- [ ] **Step 2: Run to verify failure** → FAIL

- [ ] **Step 3: Implement** `wirePGServeVectorSearch`:

```go
func wirePGServeVectorSearch(
	ctx context.Context, appCfg config.Config, store *postgres.Store,
) error {
	if !appCfg.Vector.Enabled {
		return nil
	}
	gen := vectorGeneration(appCfg.Vector.Embeddings)
	wantFP := gen.Fingerprint()
	genID, dim, ok, err := postgres.LookupVectorGeneration(ctx, store.DB(), wantFP)
	if err != nil {
		return fmt.Errorf("looking up PG vector generation: %w", err)
	}
	if !ok {
		present, err := postgres.ListVectorGenerationFingerprints(ctx, store.DB())
		if err != nil {
			log.Printf("pg serve: listing vector generations: %v", err)
		}
		_, reason := resolvePGServeVectorState(true, false, wantFP, strings.Join(present, ", "))
		store.SetSemanticUnavailableReason(reason)
		log.Printf("pg serve: %s", reason)
		return nil
	}
	enc, err := newVectorEncoder(appCfg.Vector.Embeddings, "")
	if err != nil {
		return fmt.Errorf("building query encoder: %w", err)
	}
	encodeQuery := func(ctx context.Context, text string) ([]float32, error) {
		vecs, err := kitvec.EncodeBatched(ctx, enc,
			[]kitvec.Chunk{{Index: 0, Text: text}}, kitvec.BatchOptions{})
		if err != nil {
			return nil, err
		}
		return vecs[0], nil
	}
	store.SetVectorSearcher(postgres.NewVectorSearcher(
		store.DB(), genID, dim, appCfg.Vector.Embeddings.MaxInputChars, encodeQuery))
	log.Printf("pg serve: semantic search enabled (generation %d, model %s)", genID, gen.Model)
	return nil
}
```

Add `postgres.ListVectorGenerationFingerprints(ctx, pg) ([]string, error)` (one
SELECT, ordered by id) to vector_schema.go. Call `wirePGServeVectorSearch` in
`runPGServe` after `CheckDataVersionCompat`; treat its error as fatal only for
real query failures (`fatal("pg serve: %v", err)` matches surrounding style).
`LookupVectorGeneration` must tolerate a missing `vector_generations` table
(extension never installed): treat pgx "relation does not exist" (SQLSTATE
42P01, check via `isUndefinedTable` in sync.go:130) as not-found.

No per-query staleness gate is needed: a PG generation's fingerprint is
immutable (keyed by it), so a startup match cannot go stale; a config change
requires a serve restart, which re-runs the gate.

- [ ] **Step 4: Run tests + build** —
  `CGO_ENABLED=1 go test -tags fts5 ./cmd/agentsview/ -count=1 && CGO_ENABLED=1 go build -tags fts5 ./...`
  → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(cli): wire pgvector semantic search into pg serve startup"
```

______________________________________________________________________

### Task 12: `pg vectors` maintenance commands

**Files:**

- Create: `cmd/agentsview/pg_vectors.go`
- Modify: `cmd/agentsview/cli.go` (register under the existing `pg` command
  group)
- Modify: `internal/postgres/vector_schema.go` (list/drop queries)
- Test: `internal/postgres/vector_admin_pg_test.go`

**Interfaces:**

- Produces:

    - `type VectorGenerationRow struct { ID int64; Fingerprint, Model string; Dimension int; Docs, Chunks int64; Machines []string; CreatedAt time.Time }`
    - `func ListVectorGenerations(ctx context.Context, pg *sql.DB) ([]VectorGenerationRow, error)`
      — chunk count via `SELECT count(*) FROM vector_chunks_g<id>`; docs =
      distinct doc_keys in that table; machines from
      `vector_generation_machines`.
    - `func DropVectorGeneration(ctx context.Context, pg *sql.DB, id int64) error`
      — drop chunk table, delete state + machine + generation rows, then prune
      `vector_documents` rows referenced by no remaining generation's chunk
      table.
    - CLI: `agentsview pg vectors list` (table output: ID, MODEL, DIM, DOCS,
      CHUNKS, MACHINES, CREATED) and `agentsview pg vectors drop <id>` (requires
      `--yes` or an interactive y/N confirm — copy the confirm pattern from
      `embeddings retire` in embeddings.go).

- [ ] **Step 1: Write the failing pgtest test** — seed two generations with
  docs/chunks (one doc shared between both), `ListVectorGenerations` returns
  both with correct counts; `DropVectorGeneration(genA)` removes genA's chunk
  table (`to_regclass` returns NULL) and state rows, keeps the shared doc
  (genB still references it), removes genA-only docs; dropping a nonexistent
  id errors.

- [ ] **Step 2: Run to verify failure** → FAIL

- [ ] **Step 3: Implement** postgres helpers + cobra commands. Resolve the PG
  target the same way `pg status` does (`resolvePGTargetSelections` +
  `postgres.Open`).

- [ ] **Step 4: Run tests** → PASS

- [ ] **Step 5: fmt, vet, commit**

```bash
go fmt ./... && CGO_ENABLED=1 go vet -tags fts5 ./...
git add -A && git commit -m "feat(cli): add pg vectors list/drop maintenance commands"
```

______________________________________________________________________

### Task 13: infrastructure, docs, parity checks

**Files:**

- Modify: `docker-compose.yml` (service image, line ~8)

- Modify: `.github/workflows/ci.yml` (postgres service image, line ~247)

- Modify: `docs/semantic-search.md` (Limitations section, lines ~455-458, plus a
  new "PostgreSQL" section)

- Modify: `CLAUDE.md` / `AGENTS.md` only if they enumerate PG tables (check;
  likely no change)

- Test: existing suites are the check; plus one parity test file
  `internal/postgres/search_content_parity_pg_test.go` if not already covered
  by Tasks 9-10 tests

- [ ] **Step 1: Swap PG images to pgvector-enabled ones.** Verify current tags
  first (do not assume):
  `docker manifest inspect pgvector/pgvector:pg16 > /dev/null && echo ok` and
  the same for `pg18`. Then:

    - `docker-compose.yml`: `postgres:16-alpine` → `pgvector/pgvector:pg16`
    - `.github/workflows/ci.yml`: `postgres:18-alpine` → `pgvector/pgvector:pg18`
      (fall back to `pg17` if 18 doesn't exist)

- [ ] **Step 2: Run the full PG suite against the new image**

```bash
make postgres-down && make test-postgres
```

Expected: PASS, and the vector pgtest tests now RUN (not skip).

- [ ] **Step 3: Parity assertions.** Confirm Tasks 9-10 tests cover:
  400-before-501 validation parity, subordinate-penalty ordering parity
  (shared `db.RRFMerge` makes this structural),
  snippet-redaction-from-full-content parity. Add
  `internal/postgres/search_content_parity_pg_test.go` only for gaps (e.g. a
  table-driven run of `ValidateSemanticFilter` inputs through
  `Store.SearchContent` asserting identical error types to
  `db.DB.SearchContent`).

- [ ] **Step 4: Update docs.** In `docs/semantic-search.md`: replace the "SQLite
  only" limitation with the new reality; document: push flow (`pg push` vector
  phase, `--no-vectors`, `push_vectors = false`), serve requirements
  (`[vector]` enabled + matching fingerprint + reachable embeddings server on
  the serve host), shared-generation multi-machine semantics and partial
  coverage, halfvec/HNSW storage note, Cockroach/no-extension graceful
  degradation, `pg vectors list|drop`, and the hybrid keyword-leg ranking
  difference (recency-ordered ILIKE vs BM25). Format with `mdformat --wrap 80`
  if available.

- [ ] **Step 5: Full gate + commit**

```bash
make lint && make test
git add -A && git commit -m "feat: pgvector test infrastructure and semantic search docs"
```

(Memory note: the whole-branch `make lint && make test` finish gate is mandatory
before any squash/PR — NilAway and non-pgtest tests catch what per-task runs
miss.)

______________________________________________________________________

## Execution order and dependencies

```
Task 1 (config) ─┐
Task 2 (export) ─┼─→ Task 5 (CLI wiring) ──────────────┐
Task 3 (schema) ─┼─→ Task 4 (push) ────────────────────┤
Task 6 (db exports) ─┬─→ Task 9 (semantic) → Task 10 ──┼─→ Task 13 (infra/docs)
Task 7 (DocAnchor) ──┴─→ Task 8 (searcher) → Task 11 ──┤
                                             Task 12 ──┘
```

Tasks 1, 2, 3, 6, 7 are independent and can run in any order. Task 4 needs 3;
Task 5 needs 1+2+4; Task 8 needs 3+7; Task 9 needs 6+8; Task 10 needs 9; Task 11
needs 8; Task 12 needs 3; Task 13 last.
