package postgres

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"strconv"
	"strings"
)

// VectorGenerationInfo identifies the local embedding generation being pushed.
// Machines whose embedding config produces the same Fingerprint share one PG
// generation (and one chunk table); Model and Dimension are recorded for
// diagnostics and to size the halfvec column.
type VectorGenerationInfo struct {
	Fingerprint string
	Model       string
	Dimension   int
}

// VectorPushChunk is one embedded slice of a document. ChunkIndex is stable
// within a doc_key so re-pushes overwrite the same (doc_key, chunk_index) row.
type VectorPushChunk struct {
	ChunkIndex int
	Embedding  []float32
}

// VectorPushDoc mirrors one local vectors.db document row plus its embeddings.
// DocKey is globally unique and shared across generations, which is why
// vector_documents is a single backend-agnostic table upserted by doc_key
// rather than a per-generation table.
type VectorPushDoc struct {
	DocKey      string
	SessionID   string
	SourceUUID  string
	Ordinal     int
	OrdinalEnd  int
	Subordinate bool
	OffsetsJSON string
	Content     string
	ContentHash string
	Chunks      []VectorPushChunk
}

// VectorPushSource supplies the locally built vectors.db active generation to
// the PG push phase. Generation reports the active generation (ok=false when
// none is built). SessionDocHashes returns per-session aggregate hashes used
// for delta detection; SessionDocs returns the full docs for one session only
// when that session needs a (re)push.
type VectorPushSource interface {
	Generation(ctx context.Context) (VectorGenerationInfo, bool, error)
	SessionDocHashes(ctx context.Context) (map[string]string, error)
	SessionDocs(ctx context.Context, sessionID string) ([]VectorPushDoc, error)
}

// VectorPushResult summarizes the vector push phase. Skipped is set (with a
// human reason) when the phase cannot run: no source, no active generation, or
// no pgvector extension. The counters describe what changed on PG.
type VectorPushResult struct {
	Skipped           bool
	SkippedReason     string
	SessionsPushed    int
	SessionsUnchanged int
	DocsPushed        int
	ChunksPushed      int
	DocsDeleted       int
	SessionsEvicted   int
}

// vectorChunkInsertBatch caps rows per multi-row INSERT so parameter counts
// stay well under PG's 65535 bound (each chunk row binds 3 parameters).
const vectorChunkInsertBatch = 200

// vectorGeneration is the resolved PG generation this push targets: its id and
// the schema-qualified halfvec type. The type must be qualified because the
// connection's search_path is the target schema only, while pgvector's types
// live in whichever schema first installed the extension.
type vectorGeneration struct {
	id          int64
	halfvecType string
}

// vectorPushStateRow is the PG-side delta state for one owned session in one
// generation, joined with the session's current owner marker.
type vectorPushStateRow struct {
	docAggHash    string
	ownerMarker   string
	sessionExists bool
}

// vectorSessionOwnedBy reports whether a session with the given PG owner marker
// belongs to this pusher. An empty marker is treated as owned: it marks a
// legacy or unclaimed session row, and the vector state carries no machine
// name to distinguish it further. This mirrors sameSessionOwner's leniency
// toward empty markers (there the machine name disambiguates; here there is
// none, so an empty marker self-heals to this pusher).
func vectorSessionOwnedBy(ownerMarker, markerID string) bool {
	return ownerMarker == "" || ownerMarker == markerID
}

// pushVectors replicates the local active generation's embeddings into PG,
// pushing only sessions whose aggregate hash changed and evicting state for
// sessions this pusher no longer has. It is a no-op (Skipped) when there is no
// source, no active generation, or no pgvector extension. Sessions are already
// committed by the caller when this runs; a failure here surfaces as a push
// error without undoing them.
func (s *Sync) pushVectors(ctx context.Context) (VectorPushResult, error) {
	var res VectorPushResult
	if s.vectorSource == nil {
		res.Skipped, res.SkippedReason = true, "no vector source configured"
		return res, nil
	}
	gen, hasGen, err := s.vectorSource.Generation(ctx)
	if err != nil {
		return res, fmt.Errorf("resolving local vector generation: %w", err)
	}
	if !hasGen {
		res.Skipped, res.SkippedReason = true, "no active local generation"
		return res, nil
	}
	available, err := ensureVectorBaseSchemaPG(ctx, s.pg)
	if err != nil {
		return res, err
	}
	if !available {
		res.Skipped, res.SkippedReason = true, "pgvector extension unavailable"
		return res, nil
	}
	resolved, err := s.resolveVectorGeneration(ctx, gen)
	if err != nil {
		return res, err
	}
	markerID, err := s.pushMarkerID()
	if err != nil {
		return res, err
	}
	local, err := s.vectorSource.SessionDocHashes(ctx)
	if err != nil {
		return res, fmt.Errorf("reading local vector doc hashes: %w", err)
	}
	pgState, err := s.readVectorPushState(ctx, resolved.id)
	if err != nil {
		return res, err
	}
	if err := s.applyVectorDeltas(
		ctx, resolved, markerID, local, pgState, &res,
	); err != nil {
		return res, err
	}
	return res, nil
}

// applyVectorDeltas pushes changed/new sessions and evicts sessions absent from
// local, accumulating counters into res. Sessions owned by another machine are
// left untouched on both paths (ownership conflicts mirror the session push).
func (s *Sync) applyVectorDeltas(
	ctx context.Context, gen vectorGeneration, markerID string,
	local map[string]string, pgState map[string]vectorPushStateRow,
	res *VectorPushResult,
) error {
	for sessionID, agg := range local {
		prev, hasState := pgState[sessionID]
		if hasState && !vectorSessionOwnedBy(prev.ownerMarker, markerID) {
			continue
		}
		if hasState && prev.docAggHash == agg {
			res.SessionsUnchanged++
			continue
		}
		outcome, err := s.pushVectorSession(ctx, gen, sessionID, agg, markerID)
		if err != nil {
			return err
		}
		if outcome.pushed {
			res.SessionsPushed++
			res.DocsPushed += outcome.docs
			res.ChunksPushed += outcome.chunks
		}
	}

	var evict []string
	for sessionID, st := range pgState {
		if _, inLocal := local[sessionID]; inLocal {
			continue
		}
		if !st.sessionExists || vectorSessionOwnedBy(st.ownerMarker, markerID) {
			evict = append(evict, sessionID)
		}
	}
	return s.evictVectorSessions(ctx, gen.id, evict, res)
}

// resolveVectorGeneration registers the generation, creates its chunk table,
// and records this machine's push against it.
func (s *Sync) resolveVectorGeneration(
	ctx context.Context, gen VectorGenerationInfo,
) (vectorGeneration, error) {
	genID, err := ensureVectorGeneration(
		ctx, s.pg, gen.Fingerprint, gen.Model, gen.Dimension,
	)
	if err != nil {
		return vectorGeneration{}, err
	}
	if err := ensureVectorChunkTable(ctx, s.pg, genID, gen.Dimension); err != nil {
		return vectorGeneration{}, err
	}
	extSchema, err := vectorExtensionSchema(ctx, s.pg)
	if err != nil {
		return vectorGeneration{}, err
	}
	if _, err := s.pg.ExecContext(ctx, `
INSERT INTO vector_generation_machines (generation_id, machine, last_push_at)
VALUES ($1, $2, now())
ON CONFLICT (generation_id, machine) DO UPDATE SET last_push_at = now()`,
		genID, s.machine); err != nil {
		return vectorGeneration{}, fmt.Errorf("recording vector push machine: %w", err)
	}
	return vectorGeneration{id: genID, halfvecType: extSchema + ".halfvec"}, nil
}

// readVectorPushState loads the delta state for genID, joined with each
// session's current owner marker. A LEFT JOIN miss (sessionExists false) marks
// a state row whose session row is gone; such rows are always stale.
func (s *Sync) readVectorPushState(
	ctx context.Context, genID int64,
) (map[string]vectorPushStateRow, error) {
	rows, err := s.pg.QueryContext(ctx, `
SELECT ps.session_id, ps.doc_agg_hash, s.owner_marker, (s.id IS NOT NULL)
  FROM vector_push_state ps
  LEFT JOIN sessions s ON s.id = ps.session_id
 WHERE ps.generation_id = $1`, genID)
	if err != nil {
		return nil, fmt.Errorf("reading vector push state: %w", err)
	}
	defer rows.Close()

	state := make(map[string]vectorPushStateRow)
	for rows.Next() {
		var sessionID, aggHash string
		var ownerMarker sql.NullString
		var exists bool
		if err := rows.Scan(&sessionID, &aggHash, &ownerMarker, &exists); err != nil {
			return nil, fmt.Errorf("scanning vector push state: %w", err)
		}
		state[sessionID] = vectorPushStateRow{
			docAggHash:    aggHash,
			ownerMarker:   ownerMarker.String,
			sessionExists: exists,
		}
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterating vector push state: %w", err)
	}
	return state, nil
}

// vectorSessionOutcome reports what one pushVectorSession call did. pushed is
// false when the session was skipped (its sessions row is gone or owned by
// another machine), in which case docs/chunks are zero.
type vectorSessionOutcome struct {
	pushed bool
	docs   int
	chunks int
}

// pushVectorSession upserts one session's docs, replaces its chunks for genID,
// and updates its push state in a single transaction. It re-verifies ownership
// inside the transaction: a missing sessions row means the session phase did
// not push it (skip), and a different owner marker means another machine owns
// it (skip, mirroring the session push's conflict).
func (s *Sync) pushVectorSession(
	ctx context.Context, gen vectorGeneration, sessionID, aggHash, markerID string,
) (vectorSessionOutcome, error) {
	docs, err := s.vectorSource.SessionDocs(ctx, sessionID)
	if err != nil {
		return vectorSessionOutcome{}, fmt.Errorf(
			"reading local docs for session %s: %w", sessionID, err)
	}
	tx, err := s.pg.BeginTx(ctx, nil)
	if err != nil {
		return vectorSessionOutcome{}, fmt.Errorf("begin vector push tx: %w", err)
	}
	defer func() { _ = tx.Rollback() }()

	var ownerMarker sql.NullString
	err = tx.QueryRowContext(ctx,
		`SELECT owner_marker FROM sessions WHERE id = $1`, sessionID,
	).Scan(&ownerMarker)
	if errors.Is(err, sql.ErrNoRows) {
		return vectorSessionOutcome{}, nil
	}
	if err != nil {
		return vectorSessionOutcome{}, fmt.Errorf(
			"checking vector session ownership %s: %w", sessionID, err)
	}
	if !vectorSessionOwnedBy(ownerMarker.String, markerID) {
		return vectorSessionOutcome{}, nil
	}

	if err := upsertVectorDocs(ctx, tx, docs); err != nil {
		return vectorSessionOutcome{}, err
	}
	chunks, err := replaceVectorChunks(ctx, tx, gen, sessionID, docs)
	if err != nil {
		return vectorSessionOutcome{}, err
	}
	if _, err := tx.ExecContext(ctx, `
INSERT INTO vector_push_state (generation_id, session_id, doc_agg_hash)
VALUES ($1, $2, $3)
ON CONFLICT (generation_id, session_id)
DO UPDATE SET doc_agg_hash = EXCLUDED.doc_agg_hash`,
		gen.id, sessionID, aggHash); err != nil {
		return vectorSessionOutcome{}, fmt.Errorf(
			"upserting vector push state %s: %w", sessionID, err)
	}
	if err := tx.Commit(); err != nil {
		return vectorSessionOutcome{}, fmt.Errorf("commit vector push tx: %w", err)
	}
	return vectorSessionOutcome{pushed: true, docs: len(docs), chunks: chunks}, nil
}

// upsertVectorDocs upserts each doc by its globally unique doc_key. Because
// doc_key is stable for a (session, ordinal), re-pushes update content in
// place and never collide on the (session_id, ordinal) unique index.
func upsertVectorDocs(ctx context.Context, tx *sql.Tx, docs []VectorPushDoc) error {
	for _, doc := range docs {
		offsets := doc.OffsetsJSON
		if offsets == "" {
			offsets = "[]"
		}
		if _, err := tx.ExecContext(ctx, `
INSERT INTO vector_documents (
    doc_key, session_id, source_uuid, ordinal, ordinal_end,
    subordinate, offsets, content, content_hash)
VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
ON CONFLICT (doc_key) DO UPDATE SET
    session_id = EXCLUDED.session_id,
    source_uuid = EXCLUDED.source_uuid,
    ordinal = EXCLUDED.ordinal,
    ordinal_end = EXCLUDED.ordinal_end,
    subordinate = EXCLUDED.subordinate,
    offsets = EXCLUDED.offsets,
    content = EXCLUDED.content,
    content_hash = EXCLUDED.content_hash`,
			doc.DocKey, doc.SessionID, sanitizePG(doc.SourceUUID),
			doc.Ordinal, doc.OrdinalEnd, doc.Subordinate,
			sanitizePG(offsets), sanitizePG(doc.Content),
			doc.ContentHash); err != nil {
			return fmt.Errorf("upserting vector doc %s: %w", doc.DocKey, err)
		}
	}
	return nil
}

// replaceVectorChunks deletes all of the session's chunk rows for genID and
// re-inserts the current chunk set. Sessions are small, so wholesale replace is
// simpler and correct versus per-doc surgical deletes. It returns the number of
// chunk rows inserted.
func replaceVectorChunks(
	ctx context.Context, tx *sql.Tx, gen vectorGeneration,
	sessionID string, docs []VectorPushDoc,
) (int, error) {
	table := vectorChunkTable(gen.id)
	if _, err := tx.ExecContext(ctx, fmt.Sprintf(`
DELETE FROM %s WHERE doc_key IN (
    SELECT doc_key FROM vector_documents WHERE session_id = $1)`, table),
		sessionID); err != nil {
		return 0, fmt.Errorf("clearing chunks for session %s: %w", sessionID, err)
	}

	type chunkRow struct {
		docKey     string
		chunkIndex int
		embedding  string
	}
	var rows []chunkRow
	for _, doc := range docs {
		for _, chunk := range doc.Chunks {
			rows = append(rows, chunkRow{
				docKey:     doc.DocKey,
				chunkIndex: chunk.ChunkIndex,
				embedding:  halfvecLiteral(chunk.Embedding),
			})
		}
	}

	for start := 0; start < len(rows); start += vectorChunkInsertBatch {
		end := min(start+vectorChunkInsertBatch, len(rows))
		batch := rows[start:end]
		var values strings.Builder
		args := make([]any, 0, len(batch)*3)
		for i, r := range batch {
			if i > 0 {
				values.WriteByte(',')
			}
			base := i * 3
			fmt.Fprintf(&values, "($%d,$%d,$%d::%s)",
				base+1, base+2, base+3, gen.halfvecType)
			args = append(args, r.docKey, r.chunkIndex, r.embedding)
		}
		stmt := fmt.Sprintf(
			`INSERT INTO %s (doc_key, chunk_index, embedding) VALUES %s`,
			table, values.String())
		if _, err := tx.ExecContext(ctx, stmt, args...); err != nil {
			return 0, fmt.Errorf("inserting chunks for session %s: %w", sessionID, err)
		}
	}
	return len(rows), nil
}

// evictVectorSessions removes each session's chunks and push state for genID
// and prunes its now-orphaned shared doc rows, one transaction per session.
func (s *Sync) evictVectorSessions(
	ctx context.Context, genID int64, sessionIDs []string, res *VectorPushResult,
) error {
	if len(sessionIDs) == 0 {
		return nil
	}
	genIDs, err := s.allVectorGenerationIDs(ctx)
	if err != nil {
		return err
	}
	table := vectorChunkTable(genID)
	for _, sessionID := range sessionIDs {
		tx, err := s.pg.BeginTx(ctx, nil)
		if err != nil {
			return fmt.Errorf("begin vector evict tx: %w", err)
		}
		if _, err := tx.ExecContext(ctx, fmt.Sprintf(`
DELETE FROM %s WHERE doc_key IN (
    SELECT doc_key FROM vector_documents WHERE session_id = $1)`, table),
			sessionID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("evicting chunks for session %s: %w", sessionID, err)
		}
		if _, err := tx.ExecContext(ctx, `
DELETE FROM vector_push_state
 WHERE generation_id = $1 AND session_id = $2`, genID, sessionID); err != nil {
			_ = tx.Rollback()
			return fmt.Errorf("evicting push state for session %s: %w", sessionID, err)
		}
		deleted, err := pruneOrphanVectorDocs(ctx, tx, sessionID, genIDs)
		if err != nil {
			_ = tx.Rollback()
			return err
		}
		if err := tx.Commit(); err != nil {
			return fmt.Errorf("commit vector evict tx: %w", err)
		}
		res.SessionsEvicted++
		res.DocsDeleted += deleted
	}
	return nil
}

// allVectorGenerationIDs lists every registered generation so eviction can
// check each generation's chunk table before removing a shared doc row.
func (s *Sync) allVectorGenerationIDs(ctx context.Context) ([]int64, error) {
	rows, err := s.pg.QueryContext(ctx, `SELECT id FROM vector_generations`)
	if err != nil {
		return nil, fmt.Errorf("listing vector generations: %w", err)
	}
	defer rows.Close()
	var ids []int64
	for rows.Next() {
		var id int64
		if err := rows.Scan(&id); err != nil {
			return nil, fmt.Errorf("scanning vector generation id: %w", err)
		}
		ids = append(ids, id)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterating vector generations: %w", err)
	}
	return ids, nil
}

// pruneOrphanVectorDocs deletes the session's doc rows that no generation's
// chunk table still references. vector_documents is shared across generations
// by doc_key, so a doc that another generation still embeds must survive an
// eviction from this one. Returns the number of doc rows deleted.
func pruneOrphanVectorDocs(
	ctx context.Context, tx *sql.Tx, sessionID string, genIDs []int64,
) (int, error) {
	var conds strings.Builder
	for _, id := range genIDs {
		fmt.Fprintf(&conds,
			" AND NOT EXISTS (SELECT 1 FROM %s c WHERE c.doc_key = d.doc_key)",
			vectorChunkTable(id))
	}
	stmt := fmt.Sprintf(
		`DELETE FROM vector_documents d WHERE d.session_id = $1%s`,
		conds.String())
	result, err := tx.ExecContext(ctx, stmt, sessionID)
	if err != nil {
		return 0, fmt.Errorf("pruning orphan docs for session %s: %w", sessionID, err)
	}
	affected, err := result.RowsAffected()
	if err != nil {
		return 0, fmt.Errorf("counting pruned docs for session %s: %w", sessionID, err)
	}
	return int(affected), nil
}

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
