//go:build pgtest

package postgres

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.kenn.io/agentsview/internal/db"
)

// fakeVectorSource is an in-memory VectorPushSource whose generation, aggregate
// hashes, and per-session docs are mutated between pushes to drive the delta,
// eviction, and cross-generation cases.
type fakeVectorSource struct {
	gen    VectorGenerationInfo
	hasGen bool
	hashes map[string]string
	docs   map[string][]VectorPushDoc
}

func (f *fakeVectorSource) Generation(
	ctx context.Context,
) (VectorGenerationInfo, bool, error) {
	return f.gen, f.hasGen, nil
}

func (f *fakeVectorSource) SessionDocHashes(
	ctx context.Context,
) (map[string]string, error) {
	return f.hashes, nil
}

func (f *fakeVectorSource) SessionDocs(
	ctx context.Context, id string,
) ([]VectorPushDoc, error) {
	return f.docs[id], nil
}

// newVectorPushTestSync creates a fresh schema with the base + vector tables
// and returns a Sync wired to a local SQLite DB. It skips the test when the
// pgvector extension is unavailable, since the whole phase no-ops there.
func newVectorPushTestSync(
	t *testing.T, pgURL, schema string,
) (*Sync, *db.DB, *sql.DB) {
	t.Helper()
	pg, err := Open(pgURL, schema, true)
	require.NoError(t, err, "Open")
	t.Cleanup(func() { _ = pg.Close() })

	ctx := context.Background()
	_, err = pg.Exec(`DROP SCHEMA IF EXISTS ` + schema + ` CASCADE`)
	require.NoError(t, err, "drop schema")
	require.NoError(t, EnsureSchema(ctx, pg, schema), "EnsureSchema")

	available, err := VectorExtensionAvailable(ctx, pg)
	require.NoError(t, err, "VectorExtensionAvailable")
	if !available {
		t.Skip("pgvector extension unavailable")
	}

	localDB, err := db.Open(filepath.Join(t.TempDir(), "local.db"))
	require.NoError(t, err, "db.Open")
	t.Cleanup(func() { _ = localDB.Close() })

	sync := &Sync{
		pg:         pg,
		local:      localDB,
		machine:    "test-machine",
		schema:     schema,
		schemaDone: true,
	}
	return sync, localDB, pg
}

// seedVectorSession inserts a minimal session with one message so that a Push
// creates a PG sessions row carrying this pusher's owner marker.
func seedVectorSession(t *testing.T, localDB *db.DB, id string) {
	t.Helper()
	require.NoError(t, localDB.UpsertSession(db.Session{
		ID:               id,
		Project:          "proj",
		Machine:          "test-machine",
		Agent:            "claude",
		MessageCount:     1,
		UserMessageCount: 1,
		CreatedAt:        "2026-01-01T00:00:00Z",
	}), "UpsertSession "+id)
	require.NoError(t, localDB.InsertMessages([]db.Message{{
		SessionID:     id,
		Ordinal:       0,
		Role:          "user",
		Content:       id,
		ContentLength: len(id),
	}}), "InsertMessages "+id)
}

// vdoc builds a VectorPushDoc with the supplied embeddings as consecutive
// chunks (chunk_index 0..n-1).
func vdoc(
	sessionID, docKey string, ordinal int,
	content, hash string, chunks ...[]float32,
) VectorPushDoc {
	d := VectorPushDoc{
		DocKey:      docKey,
		SessionID:   sessionID,
		Ordinal:     ordinal,
		OrdinalEnd:  ordinal,
		OffsetsJSON: "[]",
		Content:     content,
		ContentHash: hash,
	}
	for i, emb := range chunks {
		d.Chunks = append(d.Chunks, VectorPushChunk{ChunkIndex: i, Embedding: emb})
	}
	return d
}

func countRows(t *testing.T, pg *sql.DB, query string, args ...any) int {
	t.Helper()
	var n int
	require.NoError(t, pg.QueryRow(query, args...).Scan(&n), "count: "+query)
	return n
}

func TestVectorPushRoundTrip(t *testing.T) {
	pgURL := testPGURL(t)
	sync, localDB, pg := newVectorPushTestSync(
		t, pgURL, "agentsview_vector_push_roundtrip_test")
	ctx := context.Background()

	seedVectorSession(t, localDB, "A")
	seedVectorSession(t, localDB, "B")

	sync.vectorSource = &fakeVectorSource{
		gen:    VectorGenerationInfo{Fingerprint: "fp-rt", Model: "m", Dimension: 4},
		hasGen: true,
		hashes: map[string]string{"A": "ha", "B": "hb"},
		docs: map[string][]VectorPushDoc{
			"A": {
				vdoc("A", "A#0", 0, "c1", "h1",
					[]float32{1, 0, 0, 0}, []float32{0, 1, 0, 0}),
				vdoc("A", "A#1", 1, "c2", "h2", []float32{0, 0, 1, 0}),
			},
			"B": {vdoc("B", "B#0", 0, "c3", "h3", []float32{0, 0, 0, 1})},
		},
	}

	res, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "Push")
	assert.False(t, res.Vectors.Skipped)
	assert.Equal(t, 2, res.Vectors.SessionsPushed)
	assert.Equal(t, 3, res.Vectors.DocsPushed)
	assert.Equal(t, 4, res.Vectors.ChunksPushed)

	genID, dim, ok, err := LookupVectorGeneration(ctx, pg, "fp-rt")
	require.NoError(t, err, "LookupVectorGeneration")
	require.True(t, ok, "generation registered")
	assert.Equal(t, 4, dim)

	assert.Equal(t, 3,
		countRows(t, pg, `SELECT COUNT(*) FROM vector_documents`))
	assert.Equal(t, 4,
		countRows(t, pg, `SELECT COUNT(*) FROM `+vectorChunkTable(genID)))
	assert.Equal(t, 2, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_push_state WHERE generation_id = $1`, genID))
	assert.Equal(t, 1, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_generation_machines
		 WHERE generation_id = $1 AND machine = $2`, genID, "test-machine"))
}

func TestVectorPushDeltaNoop(t *testing.T) {
	pgURL := testPGURL(t)
	sync, localDB, _ := newVectorPushTestSync(
		t, pgURL, "agentsview_vector_push_noop_test")
	ctx := context.Background()

	seedVectorSession(t, localDB, "A")
	seedVectorSession(t, localDB, "B")

	sync.vectorSource = &fakeVectorSource{
		gen:    VectorGenerationInfo{Fingerprint: "fp-noop", Model: "m", Dimension: 4},
		hasGen: true,
		hashes: map[string]string{"A": "ha", "B": "hb"},
		docs: map[string][]VectorPushDoc{
			"A": {vdoc("A", "A#0", 0, "c1", "h1", []float32{1, 0, 0, 0})},
			"B": {vdoc("B", "B#0", 0, "c3", "h3", []float32{0, 0, 0, 1})},
		},
	}

	_, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "first Push")

	res, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "second Push")
	assert.Equal(t, 2, res.Vectors.SessionsUnchanged)
	assert.Equal(t, 0, res.Vectors.SessionsPushed)
	assert.Equal(t, 0, res.Vectors.DocsPushed)
}

func TestVectorPushContentChange(t *testing.T) {
	pgURL := testPGURL(t)
	sync, localDB, pg := newVectorPushTestSync(
		t, pgURL, "agentsview_vector_push_content_test")
	ctx := context.Background()

	seedVectorSession(t, localDB, "A")
	seedVectorSession(t, localDB, "B")

	fake := &fakeVectorSource{
		gen:    VectorGenerationInfo{Fingerprint: "fp-cc", Model: "m", Dimension: 4},
		hasGen: true,
		hashes: map[string]string{"A": "ha", "B": "hb"},
		docs: map[string][]VectorPushDoc{
			"A": {vdoc("A", "A#0", 0, "c1", "h1", []float32{1, 0, 0, 0})},
			"B": {vdoc("B", "B#0", 0, "c3", "h3", []float32{0, 0, 0, 1})},
		},
	}
	sync.vectorSource = fake

	_, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "first Push")

	fake.hashes["A"] = "ha2"
	fake.docs["A"] = []VectorPushDoc{
		vdoc("A", "A#0", 0, "c1-updated", "h1b", []float32{0, 1, 0, 0}),
	}

	res, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "second Push")
	assert.Equal(t, 1, res.Vectors.SessionsPushed)
	assert.Equal(t, 1, res.Vectors.SessionsUnchanged)

	var content, hash string
	require.NoError(t, pg.QueryRow(
		`SELECT content, content_hash FROM vector_documents WHERE doc_key = $1`,
		"A#0").Scan(&content, &hash), "read updated doc")
	assert.Equal(t, "c1-updated", content)
	assert.Equal(t, "h1b", hash)
}

func TestVectorPushEviction(t *testing.T) {
	pgURL := testPGURL(t)
	sync, localDB, pg := newVectorPushTestSync(
		t, pgURL, "agentsview_vector_push_evict_test")
	ctx := context.Background()

	seedVectorSession(t, localDB, "A")
	seedVectorSession(t, localDB, "B")

	fake := &fakeVectorSource{
		gen:    VectorGenerationInfo{Fingerprint: "fp-ev", Model: "m", Dimension: 4},
		hasGen: true,
		hashes: map[string]string{"A": "ha", "B": "hb"},
		docs: map[string][]VectorPushDoc{
			"A": {vdoc("A", "A#0", 0, "c1", "h1", []float32{1, 0, 0, 0})},
			"B": {vdoc("B", "B#0", 0, "c3", "h3", []float32{0, 0, 0, 1})},
		},
	}
	sync.vectorSource = fake

	_, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "first Push")
	genID, _, ok, err := LookupVectorGeneration(ctx, pg, "fp-ev")
	require.NoError(t, err)
	require.True(t, ok)

	delete(fake.hashes, "B")
	delete(fake.docs, "B")

	res, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "second Push")
	assert.Equal(t, 1, res.Vectors.SessionsEvicted)
	assert.Equal(t, 1, res.Vectors.DocsDeleted)

	assert.Equal(t, 0, countRows(t, pg,
		`SELECT COUNT(*) FROM `+vectorChunkTable(genID)+` WHERE doc_key = $1`,
		"B#0"))
	assert.Equal(t, 0, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_push_state
		 WHERE generation_id = $1 AND session_id = $2`, genID, "B"))
	assert.Equal(t, 0, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_documents WHERE session_id = $1`, "B"))
	assert.Equal(t, 1, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_documents WHERE session_id = $1`, "A"))
}

func TestVectorPushNoActiveGeneration(t *testing.T) {
	pgURL := testPGURL(t)
	sync, localDB, pg := newVectorPushTestSync(
		t, pgURL, "agentsview_vector_push_nogen_test")
	ctx := context.Background()

	seedVectorSession(t, localDB, "A")
	sync.vectorSource = &fakeVectorSource{hasGen: false}

	res, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "Push")
	assert.True(t, res.Vectors.Skipped)
	assert.NotEmpty(t, res.Vectors.SkippedReason)
	assert.Equal(t, 0,
		countRows(t, pg, `SELECT COUNT(*) FROM vector_generations`))
}

func TestVectorPushSharedDocAcrossGenerations(t *testing.T) {
	pgURL := testPGURL(t)
	sync, localDB, pg := newVectorPushTestSync(
		t, pgURL, "agentsview_vector_push_sharedgen_test")
	ctx := context.Background()

	seedVectorSession(t, localDB, "X")
	seedVectorSession(t, localDB, "Y")

	fake := &fakeVectorSource{
		gen:    VectorGenerationInfo{Fingerprint: "fp-a", Model: "m", Dimension: 4},
		hasGen: true,
		hashes: map[string]string{"X": "hx", "Y": "hy"},
		docs: map[string][]VectorPushDoc{
			"X": {vdoc("X", "X#0", 0, "cx", "hx1", []float32{1, 0, 0, 0})},
			"Y": {vdoc("Y", "Y#0", 0, "cy", "hy1", []float32{0, 1, 0, 0})},
		},
	}
	sync.vectorSource = fake

	_, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "push gen A")
	genA, _, ok, err := LookupVectorGeneration(ctx, pg, "fp-a")
	require.NoError(t, err)
	require.True(t, ok)

	// Switch to a second generation (new fingerprint) sharing the same docs.
	fake.gen.Fingerprint = "fp-b"
	_, err = sync.Push(ctx, false, nil)
	require.NoError(t, err, "push gen B")
	genB, _, ok, err := LookupVectorGeneration(ctx, pg, "fp-b")
	require.NoError(t, err)
	require.True(t, ok)

	// Drop Y from gen B's source, triggering a gen-B eviction of Y.
	delete(fake.hashes, "Y")
	delete(fake.docs, "Y")

	res, err := sync.Push(ctx, false, nil)
	require.NoError(t, err, "push gen B without Y")
	assert.Equal(t, 1, res.Vectors.SessionsEvicted)
	assert.Equal(t, 0, res.Vectors.DocsDeleted,
		"Y's doc is still referenced by gen A, so it must survive")

	assert.Equal(t, 1, countRows(t, pg,
		`SELECT COUNT(*) FROM `+vectorChunkTable(genA)+` WHERE doc_key = $1`,
		"Y#0"), "gen A chunks for Y survive")
	assert.Equal(t, 0, countRows(t, pg,
		`SELECT COUNT(*) FROM `+vectorChunkTable(genB)+` WHERE doc_key = $1`,
		"Y#0"), "gen B chunks for Y evicted")
	assert.Equal(t, 1, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_documents WHERE doc_key = $1`, "Y#0"),
		"shared doc row survives")
	assert.Equal(t, 0, countRows(t, pg,
		`SELECT COUNT(*) FROM vector_push_state
		 WHERE generation_id = $1 AND session_id = $2`, genB, "Y"))
}
