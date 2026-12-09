package http

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"log/slog"
	"net/http"

	"retrieval-service/internal/domain"
	"retrieval-service/internal/usecase"
)

const maxRequestBodySize = 1 << 20

type Searcher interface {
	Search(ctx context.Context, request usecase.SearchRequest) (domain.SearchResponse, error)
}

type Answerer interface {
	Answer(ctx context.Context, request usecase.SearchRequest) (domain.AnswerResponse, error)
}

type Handler struct {
	searcher Searcher
	answerer Answerer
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
	return &Handler{searcher: searcher, answerer: answerer}, nil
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

func Capabilities(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string][]usecase.Strategy{
		"strategies": {
			usecase.StrategyVector,
			usecase.StrategyGraph,
			usecase.StrategyGlobal,
			usecase.StrategyHybrid,
		},
	})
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
