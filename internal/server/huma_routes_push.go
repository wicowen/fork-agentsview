package server

import (
	"context"
	"log"
	"net/http"
	"time"

	"go.kenn.io/agentsview/internal/config"
	"go.kenn.io/agentsview/internal/db"
	duckdbsync "go.kenn.io/agentsview/internal/duckdb"
	"go.kenn.io/agentsview/internal/postgres"
)

// pushProgressLogInterval bounds how often the daemon-side push handlers log
// progress. The CLI client of a daemon-delegated push blocks on one HTTP POST
// with no streamed output, so these log lines are the only way to observe a
// long push from the daemon side. A package var so tests can shrink it.
var pushProgressLogInterval = 15 * time.Second

// newPGPushProgressLogger returns an onProgress callback that logs pg push
// progress at most once per pushProgressLogInterval, phase-aware so the
// vector phase is distinguishable from the session phase.
func newPGPushProgressLogger() func(postgres.PushProgress) {
	var last time.Time
	return func(p postgres.PushProgress) {
		if time.Since(last) < pushProgressLogInterval {
			return
		}
		last = time.Now()
		if p.Phase == "vectors" {
			log.Printf("pg push: vectors %d/%d session(s) scanned, %d chunks",
				p.VectorSessionsDone, p.VectorSessionsTotal, p.VectorChunksPushed)
			return
		}
		log.Printf("pg push: %d/%d session(s), %d messages",
			p.SessionsDone, p.SessionsTotal, p.MessagesDone)
	}
}

// newDuckDBPushProgressLogger is newPGPushProgressLogger's DuckDB analog.
func newDuckDBPushProgressLogger() func(duckdbsync.PushProgress) {
	var last time.Time
	return func(p duckdbsync.PushProgress) {
		if time.Since(last) < pushProgressLogInterval {
			return
		}
		last = time.Now()
		log.Printf("duckdb push: %d/%d session(s), %d messages",
			p.SessionsDone, p.SessionsTotal, p.MessagesDone)
	}
}

func (s *Server) registerPushRoutes() {
	group := newRouteGroup(s.api, "/api/v1/push", "Push")

	registerRoute(
		group, http.MethodPost, "/pg",
		"Push to PostgreSQL", s.humaPGPush,
	)
	registerRoute(
		group, http.MethodPost, "/duckdb",
		"Push to DuckDB", s.humaDuckDBPush,
	)
}

type daemonPushInput struct {
	Body daemonPushRequest
}

type daemonPushRequest struct {
	Full                   bool                 `json:"full"`
	Projects               []string             `json:"projects,omitempty"`
	ExcludeProjects        []string             `json:"exclude_projects,omitempty"`
	PG                     *config.PGConfig     `json:"pg,omitempty"`
	DuckDB                 *config.DuckDBConfig `json:"duckdb,omitempty"`
	SyncStateTarget        string               `json:"sync_state_target,omitempty"`
	MigrateLegacySyncState bool                 `json:"migrate_legacy_sync_state,omitempty"`
	// NoVectors carries the CLI --no-vectors flag, which has no daemon-side
	// flag of its own, into the push handler's vector-source gate.
	NoVectors bool `json:"no_vectors,omitempty"`
}

// WithVectorPushSource wires the local vectors.db push source used by the
// daemon's pg push handler. Nil (the default) leaves the vector push phase
// disabled, e.g. when [vector] is not configured.
func WithVectorPushSource(src postgres.VectorPushSource) Option {
	return func(s *Server) { s.vectorPushSource = src }
}

type pgPushOutput struct {
	Body postgres.PushResult
}

type duckDBPushOutput struct {
	Body duckdbsync.PushResult
}

func (s *Server) localPushTarget() (*db.DB, error) {
	local, ok := s.db.(*db.DB)
	if !ok {
		return nil, apiError(
			http.StatusNotImplemented,
			"not available in remote mode",
		)
	}
	return local, nil
}

// pgPushVectorSource returns the vector push source to attach for this push,
// or nil when the phase is gated off: no source is wired ([vector] disabled),
// the target opts out via push_vectors=false, or the caller passed
// --no-vectors. A nil source leaves postgres.Sync's vector phase skipped.
func (s *Server) pgPushVectorSource(
	pgCfg config.PGConfig, noVectors bool,
) postgres.VectorPushSource {
	if s.vectorPushSource == nil || !pgCfg.PushVectorsEnabled() || noVectors {
		return nil
	}
	return s.vectorPushSource
}

func (s *Server) pgPushConfig(req daemonPushRequest) (config.PGConfig, error) {
	if req.PG != nil {
		return *req.PG, nil
	}
	return s.cfg.ResolvePG()
}

func (s *Server) duckDBPushConfig(
	req daemonPushRequest,
) (config.DuckDBConfig, error) {
	if req.DuckDB != nil {
		return *req.DuckDB, nil
	}
	return s.cfg.ResolveDuckDB()
}

func duckDBPushSyncOptions(
	req daemonPushRequest,
	duckCfg config.DuckDBConfig,
) duckdbsync.SyncOptions {
	syncStateTarget := req.SyncStateTarget
	if syncStateTarget == "" {
		syncStateTarget = duckdbsync.SyncStateTargetForConfig(duckCfg)
	}
	return duckdbsync.SyncOptions{
		Projects:        req.Projects,
		ExcludeProjects: req.ExcludeProjects,
		SyncStateTarget: syncStateTarget,
	}
}

func (s *Server) humaPGPush(
	ctx context.Context,
	in *daemonPushInput,
) (*pgPushOutput, error) {
	if err := postgres.ValidateProjectFilters(
		in.Body.Projects,
		in.Body.ExcludeProjects,
	); err != nil {
		return nil, apiError(http.StatusBadRequest, err.Error())
	}
	local, err := s.localPushTarget()
	if err != nil {
		return nil, err
	}
	pgCfg, err := s.pgPushConfig(in.Body)
	if err != nil {
		return nil, apiError(http.StatusBadRequest, err.Error())
	}
	if pgCfg.URL == "" {
		return nil, apiError(http.StatusBadRequest, "pg push: url not configured")
	}

	engine := s.syncEngineForLocal(local)
	vectorSource := s.pgPushVectorSource(pgCfg, in.Body.NoVectors)
	var result postgres.PushResult
	_, err = engine.SyncThenRun(ctx, in.Body.Full, nil,
		func(forceFull bool) error {
			ps, err := postgres.New(
				pgCfg.URL, pgCfg.Schema, local,
				pgCfg.MachineName, pgCfg.AllowInsecure,
				postgres.SyncOptions{
					Projects:               in.Body.Projects,
					ExcludeProjects:        in.Body.ExcludeProjects,
					SyncStateTarget:        in.Body.SyncStateTarget,
					MigrateLegacySyncState: in.Body.MigrateLegacySyncState,
					VectorSource:           vectorSource,
				},
			)
			if err != nil {
				return err
			}
			defer ps.Close()
			if err := ps.EnsureSchema(ctx); err != nil {
				return err
			}
			result, err = ps.Push(ctx, forceFull, newPGPushProgressLogger())
			return err
		})
	if err != nil {
		return nil, apiError(http.StatusInternalServerError, err.Error())
	}
	return &pgPushOutput{Body: result}, nil
}

func (s *Server) humaDuckDBPush(
	ctx context.Context,
	in *daemonPushInput,
) (*duckDBPushOutput, error) {
	if err := postgres.ValidateProjectFilters(
		in.Body.Projects,
		in.Body.ExcludeProjects,
	); err != nil {
		return nil, apiError(http.StatusBadRequest, err.Error())
	}
	local, err := s.localPushTarget()
	if err != nil {
		return nil, err
	}
	duckCfg, err := s.duckDBPushConfig(in.Body)
	if err != nil {
		return nil, apiError(http.StatusBadRequest, err.Error())
	}
	if err := duckdbsync.ValidatePushTarget(duckCfg); err != nil {
		return nil, apiError(http.StatusBadRequest, err.Error())
	}

	engine := s.syncEngineForLocal(local)
	opts := duckDBPushSyncOptions(in.Body, duckCfg)
	var result duckdbsync.PushResult
	_, err = engine.SyncThenRun(ctx, in.Body.Full, nil,
		func(forceFull bool) error {
			var syncer *duckdbsync.Sync
			var err error
			if duckCfg.URL != "" {
				syncer, err = duckdbsync.NewFromConfig(
					duckCfg, local, opts,
				)
			} else {
				syncer, err = duckdbsync.New(
					duckCfg.Path, local, duckCfg.MachineName,
					opts,
				)
			}
			if err != nil {
				return err
			}
			defer syncer.Close()
			if err := syncer.EnsureSchema(ctx); err != nil {
				return err
			}
			result, err = syncer.Push(ctx, forceFull, newDuckDBPushProgressLogger())
			return err
		})
	if err != nil {
		return nil, apiError(http.StatusInternalServerError, err.Error())
	}
	return &duckDBPushOutput{Body: result}, nil
}
