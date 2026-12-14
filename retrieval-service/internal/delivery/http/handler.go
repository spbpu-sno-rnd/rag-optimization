package http

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"runtime"
	"runtime/debug"

	"retrieval-service/internal/domain"
	"retrieval-service/internal/timing"
	"retrieval-service/internal/usecase"
)

const maxRequestBodySize = 1 << 20

var ServiceVersion = "dev"

type ServiceMetadata struct {
	Name        string `json:"name"`
	Version     string `json:"version"`
	VCSRevision string `json:"vcs_revision,omitempty"`
	VCSModified *bool  `json:"vcs_modified,omitempty"`
	GoVersion   string `json:"go_version"`
}

type CapabilitiesConfig struct {
	IngestionURL            string  `json:"ingestion_url,omitempty"`
	QdrantCollection        string  `json:"qdrant_collection,omitempty"`
	Neo4jDatabase           string  `json:"neo4j_database,omitempty"`
	GenerationModel         string  `json:"generation_model,omitempty"`
	GenerationPromptVersion string  `json:"generation_prompt_version,omitempty"`
	GenerationTemperature   float64 `json:"generation_temperature"`
}

type CapabilitiesMetadata struct {
	Service ServiceMetadata     `json:"service"`
	Config  *CapabilitiesConfig `json:"config,omitempty"`
}

type Searcher interface {
	Search(ctx context.Context, request usecase.SearchRequest) (domain.SearchResponse, error)
}

type Answerer interface {
	Answer(ctx context.Context, request usecase.SearchRequest) (domain.AnswerResponse, error)
}

type Handler struct {
	searcher         Searcher
	answerer         Answerer
	capabilitiesMeta CapabilitiesMetadata
}

type searchRequest struct {
	Query      string           `json:"query"`
	Strategy   usecase.Strategy `json:"strategy,omitempty"`
	Limit      int              `json:"limit,omitempty"`
	GraphDepth int              `json:"graph_depth,omitempty"`
}

type errorResponse struct {
	Error string `json:"error"`
}

func NewHandler(searcher Searcher, answerer Answerer) (*Handler, error) {
	if searcher == nil || answerer == nil {
		return nil, errors.New("searcher and answerer must not be nil")
	}
	return &Handler{
		searcher: searcher,
		answerer: answerer,
		capabilitiesMeta: CapabilitiesMetadata{
			Service: currentServiceMetadata(),
		},
	}, nil
}

func (h *Handler) SetCapabilitiesConfig(cfg CapabilitiesConfig) {
	h.capabilitiesMeta.Config = &cfg
}

func currentServiceMetadata() ServiceMetadata {
	meta := ServiceMetadata{
		Name:      "retrieval-service",
		Version:   ServiceVersion,
		GoVersion: runtime.Version(),
	}
	if info, ok := debug.ReadBuildInfo(); ok {
		for _, setting := range info.Settings {
			switch setting.Key {
			case "vcs.revision":
				meta.VCSRevision = setting.Value
			case "vcs.modified":
				modified := setting.Value == "true"
				meta.VCSModified = &modified
			}
		}
	}
	return meta
}

func (h *Handler) Search(w http.ResponseWriter, r *http.Request) {
	body, ok := decodeSearchRequest(w, r)
	if !ok {
		return
	}

	results, err := h.searcher.Search(r.Context(), body.usecaseRequest())
	if err != nil {
		writeSearchError(w, r, err)
		return
	}

	writeJSON(w, http.StatusOK, results)
}

func (h *Handler) Answer(w http.ResponseWriter, r *http.Request) {
	defer timing.Stage("answer_http_total")()
	body, ok := decodeSearchRequest(w, r)
	if !ok {
		return
	}

	answer, err := h.answerer.Answer(r.Context(), body.usecaseRequest())
	if err != nil {
		if errors.Is(err, usecase.ErrGenerationFailed) {
			slog.ErrorContext(r.Context(), "answer generation failed", "error", err)
			writeError(w, http.StatusBadGateway, "answer generation failed")
			return
		}
		writeSearchError(w, r, err)
		return
	}
	writeJSON(w, http.StatusOK, answer)
}

func decodeSearchRequest(w http.ResponseWriter, r *http.Request) (searchRequest, bool) {
	r.Body = http.MaxBytesReader(w, r.Body, maxRequestBodySize)
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()

	var body searchRequest
	if err := decoder.Decode(&body); err != nil {
		writeError(w, http.StatusBadRequest, "invalid JSON request body")
		return searchRequest{}, false
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		writeError(w, http.StatusBadRequest, "request body must contain a single JSON object")
		return searchRequest{}, false
	}
	if body.Strategy == "" {
		body.Strategy = usecase.StrategyHybrid
	}
	if body.Limit == 0 {
		body.Limit = 5
	}
	if body.GraphDepth == 0 {
		body.GraphDepth = 1
	}
	return body, true
}

func (body searchRequest) usecaseRequest() usecase.SearchRequest {
	return usecase.SearchRequest{
		Query:      body.Query,
		Strategy:   body.Strategy,
		Limit:      body.Limit,
		GraphDepth: body.GraphDepth,
	}
}

func writeSearchError(w http.ResponseWriter, r *http.Request, err error) {
	if errors.Is(err, usecase.ErrInvalidRequest) {
		writeError(w, http.StatusBadRequest, err.Error())
		return
	}
	if errors.Is(err, domain.ErrGraphCommunityIndexUnavailable) {
		slog.WarnContext(r.Context(), "graph global index unavailable", "error", err)
		writeError(w, http.StatusServiceUnavailable, "graph global index is unavailable; rebuild the graph index")
		return
	}
	if errors.Is(err, domain.ErrGraphCommunityEvidenceUnavailable) {
		slog.WarnContext(r.Context(), "graph global community evidence unavailable", "error", err)
		writeError(w, http.StatusServiceUnavailable, "graph global community evidence is unavailable; rebuild the graph index")
		return
	}
	if errors.Is(err, usecase.ErrGlobalGraphUnavailable) {
		slog.WarnContext(r.Context(), "graph global returned no evidence", "error", err)
		writeError(w, http.StatusServiceUnavailable, err.Error())
		return
	}
	slog.ErrorContext(r.Context(), "search request failed", "error", err)
	writeError(w, http.StatusInternalServerError, "search failed")
}

func Health(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (h *Handler) Capabilities(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, struct {
		Strategies []usecase.Strategy  `json:"strategies"`
		Service    ServiceMetadata     `json:"service"`
		Config     *CapabilitiesConfig `json:"config,omitempty"`
	}{
		Strategies: []usecase.Strategy{
			usecase.StrategyVector,
			usecase.StrategyGraph,
			usecase.StrategyGlobal,
			usecase.StrategyHybrid,
		},
		Service: h.capabilitiesMeta.Service,
		Config:  h.capabilitiesMeta.Config,
	})
}

func Capabilities(w http.ResponseWriter, r *http.Request) {
	(&Handler{capabilitiesMeta: CapabilitiesMetadata{Service: currentServiceMetadata()}}).Capabilities(w, r)
}

func writeError(w http.ResponseWriter, status int, message string) {
	writeJSON(w, status, errorResponse{Error: message})
}

func writeJSON(w http.ResponseWriter, status int, body any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(body); err != nil {
		slog.Error("write HTTP response", "error", err)
	}
}
