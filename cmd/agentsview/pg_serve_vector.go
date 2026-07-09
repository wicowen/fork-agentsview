package main

import (
	"context"
	"fmt"
	"log"
	"strings"

	kitvec "go.kenn.io/kit/vector"

	"go.kenn.io/agentsview/internal/config"
	"go.kenn.io/agentsview/internal/postgres"
)

// resolvePGServeVectorState classifies the startup gate into (wire, reason).
// It is the pure core of wirePGServeVectorSearch, split out so the decision
// logic is unit-testable without a PostgreSQL connection.
//
// Cases:
//   - vector disabled: (false, "") — a plain 501 with no custom reason.
//   - enabled and the local config's fingerprint matches a PG generation:
//     (true, "") — the caller wires the searcher.
//   - enabled but no PG generation matches: (false, <reason>) — the caller
//     records the reason so the search endpoint can explain the miss.
//
// foundFPs is the comma-joined list of fingerprints PG does have, surfaced so
// an operator can see whether it is a "wrong config" or "never pushed" miss.
func resolvePGServeVectorState(
	vectorEnabled, genFound bool, wantFP, foundFPs string,
) (bool, string) {
	if !vectorEnabled {
		return false, ""
	}
	if genFound {
		return true, ""
	}
	reason := fmt.Sprintf(
		"semantic search: PG has no embedding generation matching fingerprint "+
			"%s (present: %s); run 'agentsview pg push' from a machine with a "+
			"matching [vector.embeddings] config",
		wantFP, foundFPs)
	return false, reason
}

// wirePGServeVectorSearch attaches PG-backed semantic search to store when the
// local [vector.embeddings] config's fingerprint matches a generation already
// pushed to PostgreSQL. It never fails startup: a missing pgvector table, a
// fingerprint mismatch, or an unbuilt query encoder each leave semantic search
// unavailable (a recorded reason surfaced as a 501) rather than aborting the
// serve. It returns an error only for a genuinely unexpected query failure the
// caller treats as fatal.
//
// No per-query staleness gate is needed here: a PG generation is keyed by its
// immutable fingerprint, so a startup match cannot go stale while the process
// runs. Changing the local embeddings config changes the fingerprint, which
// requires a serve restart, and the restart re-runs this gate.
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
		_, reason := resolvePGServeVectorState(
			true, false, wantFP, strings.Join(present, ", "))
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
	log.Printf("pg serve: semantic search enabled (generation %d, model %s)",
		genID, gen.Model)
	return nil
}
