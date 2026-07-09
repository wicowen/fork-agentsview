package vector

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.kenn.io/agentsview/internal/db"
	kitvec "go.kenn.io/kit/vector"
)

// fakeExportEncoder returns a deterministic 4-dimensional encoder for export
// tests, mirroring fakeBuildEncoder's shape at a different dimension so the
// round-trip test can assert Dimension and per-chunk vector length.
func fakeExportEncoder() kitvec.EncodeFunc {
	return func(_ context.Context, texts []string) ([][]float32, error) {
		out := make([][]float32, len(texts))
		for i := range texts {
			out[i] = []float32{1, 0, 0, 0}
		}
		return out, nil
	}
}

// exportTestSource returns a fakeUnitSource with two sessions: session-1
// holds a user doc plus a multi-message run doc, session-2 holds a single
// user doc, the small corpus TestExportRoundTrip and
// TestSessionEmbeddedDocHashesChangesWithContent share.
func exportTestSource() *fakeUnitSource {
	return &fakeUnitSource{rows: []fakeUnit{
		{
			unit:    userDoc("session-1", "u1", 0, "hello"),
			endedAt: "2024-01-01T00:00:00Z",
		},
		{
			unit: runDoc("session-1", "a1", 1, 2, "first\n\nsecond", []db.UnitOffset{
				{Ordinal: 1}, {Ordinal: 2, RuneStart: 7, ByteStart: 7},
			}),
			endedAt: "2024-01-01T00:00:01Z",
		},
		{
			unit:    userDoc("session-2", "u2", 0, "world"),
			endedAt: "2024-01-01T00:00:02Z",
		},
	}}
}

// newBuiltTestIndex opens a temp index, refreshes exportTestSource's two
// sessions, and builds+activates a generation with a fake 4-dim encoder.
func newBuiltTestIndex(t *testing.T) (*Index, kitvec.Generation) {
	t.Helper()
	ix := openTestIndex(t)
	ctx := context.Background()
	src := exportTestSource()
	gen := fakeGeneration4Dim()

	result, err := ix.Build(ctx, src, fakeExportEncoder(), gen, BuildOptions{})
	require.NoError(t, err)
	require.True(t, result.Activated)
	return ix, gen
}

// newEmptyTestIndex opens a temp index with no build, for the no-active-
// generation case.
func newEmptyTestIndex(t *testing.T) *Index {
	t.Helper()
	return openTestIndex(t)
}

func fakeGeneration4Dim() kitvec.Generation {
	return kitvec.Generation{Model: "fake-export-model", Dimensions: 4}
}

func TestExportRoundTrip(t *testing.T) {
	ctx := context.Background()
	ix, gen := newBuiltTestIndex(t)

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
	ix := newEmptyTestIndex(t)
	_, ok, err := ix.ActiveExport(ctx)
	require.NoError(t, err)
	assert.False(t, ok)
}

// TestSessionEmbeddedDocHashesChangesWithContent builds, captures each
// session's embedded-doc aggregate hash, mutates session-1's user doc
// content in the fake source and refreshes (without rebuilding), then
// captures again: session-1's stamp no longer matches its new content_hash,
// so it drops out of the aggregate (session-1's run doc, a1, is untouched
// and stays embedded, so the session key survives with a changed hash);
// session-2, untouched, keeps a stable hash.
func TestSessionEmbeddedDocHashesChangesWithContent(t *testing.T) {
	ctx := context.Background()
	ix := openTestIndex(t)
	src := exportTestSource()
	gen := fakeGeneration4Dim()

	_, err := ix.Build(ctx, src, fakeExportEncoder(), gen, BuildOptions{})
	require.NoError(t, err)

	exp, ok, err := ix.ActiveExport(ctx)
	require.NoError(t, err)
	require.True(t, ok)

	before, err := ix.SessionEmbeddedDocHashes(ctx, exp.Ordinal)
	require.NoError(t, err)
	require.Contains(t, before, "session-1")
	require.Contains(t, before, "session-2")

	// A later timestamp than the watermark Build's Refresh already advanced
	// to, or the fake source's incremental scan would never resurface it.
	src.rows[0].unit.Content = "changed"
	src.rows[0].endedAt = "2024-01-02T00:00:00Z"
	_, err = ix.Refresh(ctx, src, false, true)
	require.NoError(t, err)

	after, err := ix.SessionEmbeddedDocHashes(ctx, exp.Ordinal)
	require.NoError(t, err)
	require.Contains(t, after, "session-1",
		"session-1's untouched run doc keeps it in the aggregate")
	assert.NotEqual(t, before["session-1"], after["session-1"],
		"the mutated session's aggregate must change")
	assert.Equal(t, before["session-2"], after["session-2"],
		"the untouched session's hash is stable")
}
