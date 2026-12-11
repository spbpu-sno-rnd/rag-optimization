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

type answererFunc func(context.Context, usecase.SearchRequest) (domain.AnswerResponse, error)

func (f searcherFunc) Search(ctx context.Context, request usecase.SearchRequest) (domain.SearchResponse, error) {
	return f(ctx, request)
}

func (f answererFunc) Answer(ctx context.Context, request usecase.SearchRequest) (domain.AnswerResponse, error) {
	return f(ctx, request)
}

func testAnswerer() Answerer {
	return answererFunc(func(context.Context, usecase.SearchRequest) (domain.AnswerResponse, error) {
		return domain.AnswerResponse{}, nil
	})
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
	handler, err := NewHandler(searcher, testAnswerer())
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
	handler, err := NewHandler(searcher, testAnswerer())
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

func TestAnswerHandlerReturnsAnswerAndExactEvidenceContext(t *testing.T) {
	searcher := searcherFunc(func(_ context.Context, request usecase.SearchRequest) (domain.SearchResponse, error) {
		if request.Strategy != usecase.StrategyVector || request.Limit != 2 || request.GraphDepth != 1 {
			t.Errorf("answer request = %+v", request)
		}
		return domain.SearchResponse{
			Results:      []domain.SearchResult{{ID: "chunk-1", Text: "Acme launched in 2024.", Metadata: map[string]string{"source": "launch.md"}}},
			GraphFacts:   []domain.GraphFact{},
			VectorStatus: "ok",
			GraphStatus:  "skipped",
		}, nil
	})
	answerer := answererFunc(func(_ context.Context, request usecase.SearchRequest) (domain.AnswerResponse, error) {
		search, err := searcher.Search(context.Background(), request)
		if err != nil {
			return domain.AnswerResponse{}, err
		}
		return domain.AnswerResponse{
			Query: request.Query, Answer: "Acme launched in 2024.",
			Context: search.Results, GraphFacts: search.GraphFacts,
			VectorStatus: search.VectorStatus, GraphStatus: search.GraphStatus,
			Generation: domain.GenerationMetadata{
				Model: "qwen2.5:3b", ModelVersion: "qwen2.5:3b",
				PromptVersion: "rag-answer-v1", Temperature: 0,
			},
		}, nil
	})
	handler, err := NewHandler(searcher, answerer)
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}
	request := httptest.NewRequest(http.MethodPost, "/v1/answer", strings.NewReader(
		`{"query":"When did Acme launch?","strategy":"vector","limit":2}`,
	))
	response := httptest.NewRecorder()
	NewRouter(handler).ServeHTTP(response, request)

	if response.Code != http.StatusOK {
		t.Fatalf("status = %d, want %d: %s", response.Code, http.StatusOK, response.Body)
	}
	var body domain.AnswerResponse
	if err := json.Unmarshal(response.Body.Bytes(), &body); err != nil {
		t.Fatalf("decode response: %v", err)
	}
	if body.Answer != "Acme launched in 2024." || len(body.Context) != 1 ||
		body.Context[0].ID != "chunk-1" || body.Context[0].Metadata["source"] != "launch.md" ||
		body.Generation.PromptVersion != "rag-answer-v1" {
		t.Fatalf("answer response = %#v", body)
	}
}

func TestAnswerHandlerMapsGenerationAndSearchErrors(t *testing.T) {
	tests := []struct {
		name        string
		searchErr   error
		answerErr   error
		wantStatus  int
		wantMessage string
	}{
		{
			name: "generation error", answerErr: usecase.ErrGenerationFailed,
			wantStatus: http.StatusBadGateway, wantMessage: "answer generation failed",
		},
		{
			name: "invalid search request", answerErr: usecase.ErrInvalidRequest,
			wantStatus: http.StatusBadRequest, wantMessage: "invalid search request",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			handler, err := NewHandler(
				searcherFunc(func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error) {
					return domain.SearchResponse{}, test.searchErr
				}),
				answererFunc(func(context.Context, usecase.SearchRequest) (domain.AnswerResponse, error) {
					return domain.AnswerResponse{}, test.answerErr
				}),
			)
			if err != nil {
				t.Fatalf("NewHandler() error = %v", err)
			}
			request := httptest.NewRequest(http.MethodPost, "/v1/answer", strings.NewReader(`{"query":"question"}`))
			response := httptest.NewRecorder()
			handler.Answer(response, request)
			if response.Code != test.wantStatus || !strings.Contains(response.Body.String(), test.wantMessage) {
				t.Fatalf("response = %d %s", response.Code, response.Body)
			}
		})
	}
}

func TestSearchHandlerRejectsInvalidBody(t *testing.T) {
	handler, err := NewHandler(searcherFunc(func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error) {
		t.Fatal("searcher called for invalid request")
		return domain.SearchResponse{}, nil
	}), testAnswerer())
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
			}), testAnswerer())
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
	}), testAnswerer())
	if err != nil {
		t.Fatalf("NewHandler() error = %v", err)
	}
	handler.SetCapabilitiesConfig(CapabilitiesConfig{
		QdrantCollection:        "documents",
		Neo4jDatabase:           "neo4j",
		GenerationModel:         "qwen2.5:3b",
		GenerationPromptVersion: "rag-answer-v1",
		GenerationTemperature:   0,
	})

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
