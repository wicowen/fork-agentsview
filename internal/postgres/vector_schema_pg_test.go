//go:build pgtest

package postgres

import (
	"context"
	"database/sql"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const vectorSchemaTestSchema = "agentsview_vector_schema_test"

func cleanVectorSchemaTestPG(t *testing.T, pgURL string) {
	t.Helper()
	pg, err := sql.Open("pgx", pgURL)
	require.NoError(t, err, "connecting to pg")
	defer pg.Close()
	_, _ = pg.Exec(
		"DROP SCHEMA IF EXISTS " + vectorSchemaTestSchema + " CASCADE",
	)
}

// TestEnsureVectorBaseSchema verifies that ensureVectorBaseSchemaPG installs
// pgvector and the base vector tables idempotently, and that generation
// registration and chunk table creation round-trip through
// ensureVectorGeneration, ensureVectorChunkTable, and
// LookupVectorGeneration.
func TestEnsureVectorBaseSchema(t *testing.T) {
	pgURL := testPGURL(t)
	cleanVectorSchemaTestPG(t, pgURL)
	t.Cleanup(func() { cleanVectorSchemaTestPG(t, pgURL) })

	pg, err := Open(pgURL, vectorSchemaTestSchema, true)
	require.NoError(t, err, "connecting to pg")
	defer pg.Close()

	ctx := context.Background()

	// EnsureSchema creates the schema itself (Open only sets search_path;
	// it does not create the target schema), and also exercises the
	// ensureVectorBaseSchemaPG wiring inside EnsureSchema.
	require.NoError(t, EnsureSchema(ctx, pg, vectorSchemaTestSchema))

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
