package http

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"retrieval-service/internal/domain"
	"retrieval-service/internal/usecase"
)

type searcherFunc func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error)

func (f searcherFunc) Search(ctx context.Context, request usecase.SearchRequest) (domain.SearchResponse, error) {
	return f(ctx, request)
}

func TestSearchHandlerUsesDefaultsAndReturnsResults(t *testing.T) {
	searcher := searcherFunc(func(_ context.Context, request usecase.SearchRequest) (domain.SearchResponse, error) {
		if request.Query != "Where is Acme?" {
			t.Errorf("query = %q", request.Query)
		}
		if request.Strategy != usecase.StrategyHybrid || request.Limit != 5 || request.GraphDepth != 1 {
			t.Errorf("request defaults = %+v", request)
		}
		return domain.SearchResponse{
			Results: []domain.SearchResult{{ID: "chunk-1", Text: "Found it"}},
			GraphFacts: []domain.GraphFact{{
				SourceEntity: "Acme", RelationType: "partner_of", TargetEntity: "Supplier",
				Distance: 1, EvidenceChunkIDs: []string{"chunk-1"},
			}},
			VectorStatus: "ok",
			GraphStatus:  "ok",
		}, nil
	})
	handler, err := NewHandler(searcher)
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/search", strings.NewReader(`{"query":"Where is Acme?"}`))
	response := httptest.NewRecorder()

	handler.Search(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d: %s", response.Code, http.StatusOK, response.Body)
	}
	if got := response.Header().Get("Content-Type"); got != "application/json" {
		t.Fatalf("Content-Type = %q", got)
	}
	var body domain.SearchResponse
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if len(body.Results) != 1 || body.Results[0].ID != "chunk-1" ||
		len(body.GraphFacts) != 1 || body.GraphFacts[0].EvidenceChunkIDs[0] != "chunk-1" {
		t.Fatalf("response = %#v", body)
	}
}

func TestSearchHandlerAcceptsGraphGlobalWithoutGraphDepth(t *testing.T) {
	searcher := searcherFunc(func(_ context.Context, request usecase.SearchRequest) (domain.SearchResponse, error) {
		if request.Strategy != usecase.StrategyGlobal || request.GraphDepth != 1 {
			t.Errorf("global request = %+v", request)
		}
		return domain.SearchResponse{
			Results:      []domain.SearchResult{{ID: "global-chunk", Text: "Global evidence"}},
			GraphFacts:   []domain.GraphFact{},
			VectorStatus: "skipped",
			GraphStatus:  "ok",
		}, nil
	})
	handler, err := NewHandler(searcher)
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/search", strings.NewReader(
		`{"query":"What are the global trends?","strategy":"graph_global"}`,
	))
	response := httptest.NewRecorder()

	handler.Search(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d: %s", response.Code, http.StatusOK, response.Body)
	}
}

func TestSearchHandlerRejectsInvalidBody(t *testing.T) {
	handler, err := NewHandler(searcherFunc(func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error) {
		t.Fatal("searcher called for invalid request")
		return domain.SearchResponse{}, nil
	}))
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}

	for _, body := range []string{
		`{"query":`,
		`{"query":"question","unexpected":true}`,
		`{"query":"question"} {}`,
	} {
		request := httptest.NewRequest(http.MethodPost, "/v1/search", strings.NewReader(body))
		response := httptest.NewRecorder()
		handler.Search(response, request)
		if response.Code != http.StatusBadRequest {
			t.Errorf("body %q status = %d, want %d", body, response.Code, http.StatusBadRequest)
		}
	}
}

func TestSearchHandlerMapsUseCaseErrors(t *testing.T) {
	tests := []struct {
		name        string
		err         error
		want        int
		bodyContain string
	}{
		{name: "invalid request", err: usecase.ErrInvalidRequest, want: http.StatusBadRequest},
		{
			name: "missing community index", err: domain.ErrGraphCommunityIndexUnavailable,
			want: http.StatusServiceUnavailable, bodyContain: "graph global index is unavailable",
		},
		{
			name: "missing community evidence", err: domain.ErrGraphCommunityEvidenceUnavailable,
			want: http.StatusServiceUnavailable, bodyContain: "community evidence is unavailable",
		},
		{
			name: "empty global evidence", err: usecase.ErrGlobalGraphUnavailable,
			want: http.StatusServiceUnavailable, bodyContain: "global graph search returned no evidence",
		},
		{name: "internal error", err: errors.New("database unavailable"), want: http.StatusInternalServerError},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			handler, err := NewHandler(searcherFunc(func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error) {
				return domain.SearchResponse{}, test.err
			}))
			if err != nil {
				t.Fatalf("NewHandler() error = %v", err)
			}
			request := httptest.NewRequest(http.MethodPost, "/v1/search", strings.NewReader(`{"query":"question"}`))
			response := httptest.NewRecorder()
			handler.Search(response, request)
			if response.Code != test.want {
				t.Fatalf("status = %d, want %d", response.Code, test.want)
			}
			if test.bodyContain != "" && !strings.Contains(response.Body.String(), test.bodyContain) {
				t.Fatalf("body = %q, want it to contain %q", response.Body.String(), test.bodyContain)
			}
		})
	}
}

func TestHealthHandler(t *testing.T) {
	request := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	response := httptest.NewRecorder()
	Health(response, request)

	if response.Code != http.StatusOK || !strings.Contains(response.Body.String(), `"status":"ok"`) {
		t.Fatalf("health response = %d %s", response.Code, response.Body)
	}
}

func TestCapabilitiesHandlerAdvertisesSearchStrategies(t *testing.T) {
	handler, err := NewHandler(searcherFunc(func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error) {
		return domain.SearchResponse{}, nil
	}))
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}

	request := httptest.NewRequest(http.MethodGet, "/v1/capabilities", nil)
	response := httptest.NewRecorder()
	NewRouter(handler).ServeHTTP(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d", response.Code, http.StatusOK)
	}
	var body struct {
		Strategies []usecase.Strategy `json:"strategies"`
	}
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	want := []usecase.Strategy{
		usecase.StrategyVector,
		usecase.StrategyGraph,
		usecase.StrategyGlobal,
		usecase.StrategyHybrid,
	}
	if len(body.Strategies) != len(want) {
		t.Fatalf("strategies = %v, want %v", body.Strategies, want)
	}
	for index := range want {
		if body.Strategies[index] != want[index] {
			t.Fatalf("strategies = %v, want %v", body.Strategies, want)
		}
	}
}
