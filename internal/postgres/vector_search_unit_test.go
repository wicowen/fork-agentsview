package postgres

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.kenn.io/agentsview/internal/db"
)

func TestChunkFetchLimit(t *testing.T) {
	tests := []struct {
		name     string
		docLimit int
		want     int
	}{
		{"zero", 0, 0},
		{"negative", -5, 0},
		{"small over-fetched 4x", 10, 40},
		{"capped", chunkFetchCap, chunkFetchCap},
		{"large clamps to cap", chunkFetchCap * 2, chunkFetchCap},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, chunkFetchLimit(tt.docLimit))
		})
	}
}

func TestRollupChunkHits(t *testing.T) {
	// Best-first order in, one row per doc out (first seen wins), truncated.
	hits := []chunkHit{
		{docKey: "a", chunkIndex: 0, score: 0.9},
		{docKey: "b", chunkIndex: 1, score: 0.8},
		{docKey: "a", chunkIndex: 2, score: 0.7}, // dominated duplicate dropped
		{docKey: "c", chunkIndex: 0, score: 0.6},
	}

	rolled := rollupChunkHits(hits, 10)
	require.Len(t, rolled, 3)
	assert.Equal(t, "a", rolled[0].docKey)
	assert.Equal(t, 0, rolled[0].chunkIndex, "best chunk kept for doc a")
	assert.Equal(t, "b", rolled[1].docKey)
	assert.Equal(t, "c", rolled[2].docKey)

	truncated := rollupChunkHits(hits, 2)
	require.Len(t, truncated, 2)
	assert.Equal(t, "a", truncated[0].docKey)
	assert.Equal(t, "b", truncated[1].docKey)

	assert.Empty(t, rollupChunkHits(nil, 5))
}

func TestSemanticUnavailableError(t *testing.T) {
	s := &Store{}

	// No reason set: bare sentinel.
	err := s.semanticUnavailableError()
	assert.True(t, errors.Is(err, db.ErrSemanticUnavailable))

	s.SetSemanticUnavailableReason("pgvector extension not installed")
	err = s.semanticUnavailableError()
	assert.True(t, errors.Is(err, db.ErrSemanticUnavailable),
		"reasoned error still wraps the sentinel")
	assert.Contains(t, err.Error(), "pgvector extension not installed")
}

func TestStoreVectorSearcherWiring(t *testing.T) {
	s := &Store{}
	assert.False(t, s.HasSemantic(), "no searcher wired")

	s.SetVectorSearcher(NewVectorSearcher(nil, 1, 4, 100, nil))
	assert.True(t, s.HasSemantic(), "searcher wired")

	s.SetVectorSearcher(nil)
	assert.False(t, s.HasSemantic(), "searcher cleared")
}
