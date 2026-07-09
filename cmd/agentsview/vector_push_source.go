// ABOUTME: pg push adapter exposing the local vectors.db active generation
// ABOUTME: to internal/postgres as a lazily-opened read-only VectorPushSource.
package main

import (
	"context"
	"fmt"
	"os"
	"sync"

	"go.kenn.io/agentsview/internal/config"
	"go.kenn.io/agentsview/internal/postgres"
	"go.kenn.io/agentsview/internal/vector"
)

// vectorPushSource adapts a read-only vector.Index to
// postgres.VectorPushSource, opening vectors.db lazily so a pg push whose
// target has vectors disabled never touches the file. The Index handle is
// memoized (including the missing-file and open-error outcomes) so the three
// interface methods of one push share one connection, but the active
// generation is re-read on every call: a daemon that rebuilds embeddings
// between pushes then replicates the current generation rather than the first
// one this adapter ever saw. The read-only handle is never closed — the CLI
// path is short-lived and the daemon reuses one adapter for its lifetime.
type vectorPushSource struct {
	cfg config.Config

	mu      sync.Mutex
	ix      *vector.Index
	opened  bool
	openErr error
}

// newVectorPushSource returns a lazy vectors.db push adapter, or nil when
// [vector] is disabled: there is then no vectors.db to open and nothing to
// push, and a nil source leaves postgres.Sync's vector phase skipped.
func newVectorPushSource(appCfg config.Config) postgres.VectorPushSource {
	if !appCfg.Vector.Enabled {
		return nil
	}
	return &vectorPushSource{cfg: appCfg}
}

// openIndex opens vectors.db read-only once and memoizes the outcome. A nil
// index without error means the file is absent — no build has run — so
// callers report "nothing to push". The nil-vs-non-nil handle, rather than a
// separate ok flag, carries that state so the pointer's own nil checks gate
// every dereference.
func (s *vectorPushSource) openIndex(ctx context.Context) (*vector.Index, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.opened {
		return s.ix, s.openErr
	}
	s.opened = true

	path := s.cfg.Vector.ResolvedDBPath(s.cfg.DataDir)
	if _, err := os.Stat(path); err != nil {
		if os.IsNotExist(err) {
			return nil, nil
		}
		s.openErr = fmt.Errorf("stat vectors.db: %w", err)
		return nil, s.openErr
	}
	ix, err := vector.Open(ctx, path, true, s.cfg.Vector.Embeddings.MaxInputChars)
	if err != nil {
		s.openErr = fmt.Errorf("opening vectors.db: %w", err)
		return nil, s.openErr
	}
	s.ix = ix
	return ix, nil
}

// activeIndex returns the memoized index and its current active generation, or
// a nil index — without error — when vectors.db is missing or has no active
// generation, the two "nothing to push" cases.
func (s *vectorPushSource) activeIndex(
	ctx context.Context,
) (*vector.Index, vector.ActiveExport, error) {
	ix, err := s.openIndex(ctx)
	if err != nil || ix == nil {
		return nil, vector.ActiveExport{}, err
	}
	exp, ok, err := ix.ActiveExport(ctx)
	if err != nil {
		return nil, vector.ActiveExport{},
			fmt.Errorf("reading active generation: %w", err)
	}
	if !ok {
		return nil, vector.ActiveExport{}, nil
	}
	return ix, exp, nil
}

// Generation implements postgres.VectorPushSource.
func (s *vectorPushSource) Generation(
	ctx context.Context,
) (postgres.VectorGenerationInfo, bool, error) {
	ix, exp, err := s.activeIndex(ctx)
	if err != nil || ix == nil {
		return postgres.VectorGenerationInfo{}, false, err
	}
	return postgres.VectorGenerationInfo{
		Fingerprint: exp.Fingerprint,
		Model:       exp.Model,
		Dimension:   exp.Dimension,
	}, true, nil
}

// SessionDocHashes implements postgres.VectorPushSource. An absent file or
// inactive generation yields an empty (non-nil) map: no local sessions, so
// the push evicts any PG state this pusher previously owned.
func (s *vectorPushSource) SessionDocHashes(
	ctx context.Context,
) (map[string]string, error) {
	ix, exp, err := s.activeIndex(ctx)
	if err != nil {
		return nil, err
	}
	if ix == nil {
		return map[string]string{}, nil
	}
	return ix.SessionEmbeddedDocHashes(ctx, exp.Ordinal)
}

// SessionDocs implements postgres.VectorPushSource, mapping each exported
// mirror doc and its chunk vectors field-by-field onto the push types.
func (s *vectorPushSource) SessionDocs(
	ctx context.Context, sessionID string,
) ([]postgres.VectorPushDoc, error) {
	ix, exp, err := s.activeIndex(ctx)
	if err != nil {
		return nil, err
	}
	if ix == nil {
		return nil, nil
	}
	docs, err := ix.ExportSessionDocs(ctx, exp.Ordinal, sessionID)
	if err != nil {
		return nil, err
	}
	return convertVectorPushDocs(docs), nil
}

// convertVectorPushDocs copies exported mirror docs onto the backend-agnostic
// push types. It is a mechanical field-by-field copy, isolated here so the
// mapping is testable against the raw export API.
func convertVectorPushDocs(docs []vector.ExportDoc) []postgres.VectorPushDoc {
	out := make([]postgres.VectorPushDoc, len(docs))
	for i, d := range docs {
		chunks := make([]postgres.VectorPushChunk, len(d.Chunks))
		for j, c := range d.Chunks {
			chunks[j] = postgres.VectorPushChunk{
				ChunkIndex: c.ChunkIndex,
				Embedding:  c.Embedding,
			}
		}
		out[i] = postgres.VectorPushDoc{
			DocKey:      d.DocKey,
			SessionID:   d.SessionID,
			SourceUUID:  d.SourceUUID,
			Ordinal:     d.Ordinal,
			OrdinalEnd:  d.OrdinalEnd,
			Subordinate: d.Subordinate,
			OffsetsJSON: d.OffsetsJSON,
			Content:     d.Content,
			ContentHash: d.ContentHash,
			Chunks:      chunks,
		}
	}
	return out
}
