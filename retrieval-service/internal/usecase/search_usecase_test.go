package usecase

import (
	"context"
	"errors"
	"reflect"
	"strings"
	"testing"

	"retrieval-service/internal/domain"
)

type testAnswerGenerator struct {
	answer GeneratedAnswer
	err    error
	query  string
	chunks []domain.SearchResult
	facts  []domain.GraphFact
	calls  int
}

type searcherFuncForTest func(context.Context, SearchRequest) (domain.SearchResponse, error)

func (f searcherFuncForTest) Search(ctx context.Context, request SearchRequest) (domain.SearchResponse, error) {
	return f(ctx, request)
}

func (g *testAnswerGenerator) Generate(
	_ context.Context,
	query string,
	chunks []domain.SearchResult,
	facts []domain.GraphFact,
) (GeneratedAnswer, error) {
	g.calls++
	g.query = query
	g.chunks = chunks
	g.facts = facts
	return g.answer, g.err
}

type testProcessor struct {
	data QueryData
	err  error
}

type embeddingOnlyTestProcessor struct {
	data QueryData
}

func (p testProcessor) Process(context.Context, string) (QueryData, error) {
	return p.data, p.err
}

func (p testProcessor) ProcessEmbedding(context.Context, string) (QueryData, error) {
	return p.data, p.err
}

func (p embeddingOnlyTestProcessor) Process(context.Context, string) (QueryData, error) {
	return QueryData{}, errors.New("unexpected entity extraction")
}

func (p embeddingOnlyTestProcessor) ProcessEmbedding(context.Context, string) (QueryData, error) {
	return p.data, nil
}

type testVectorSearcher struct {
	results []domain.SearchResult
	err     error
}

func (s testVectorSearcher) Search(context.Context, []float32, int) ([]domain.SearchResult, error) {
	return s.results, s.err
}

type testGraphSearcher struct {
	results       domain.GraphSearchResults
	globalResults domain.GraphSearchResults
	err           error
	globalErr     error
}

func testEmbedding() []float32 {
	return make([]float32, EmbeddingDimension)
}

func (s testGraphSearcher) Search(context.Context, []string, int, int) (domain.GraphSearchResults, error) {
	return s.results, s.err
}

func (s testGraphSearcher) SearchGlobal(context.Context, []float32, int) (domain.GraphSearchResults, error) {
	return s.globalResults, s.globalErr
}

func newTestUseCase(t *testing.T, processor QueryProcessor, vector VectorSearcher, graph GraphSearcher) *SearchUseCase {
	t.Helper()
	service, err := NewSearchUseCase(processor, vector, graph)
	if err != nil {
		t.Fatalf("NewSearchUseCase() error = %v", err)
	}
	return service
}

func TestSearchVector(t *testing.T) {
	want := []domain.SearchResult{{ID: "chunk-1", Text: "result", Score: 0.9}}
	service := newTestUseCase(t, testProcessor{data: QueryData{Embedding: testEmbedding()}}, testVectorSearcher{results: want}, testGraphSearcher{})

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyVector, Limit: 3,
	})
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if got.Results[0].Score != 0.9 || !reflect.DeepEqual(got.Results[0].Sources, []domain.Source{domain.SourceVector}) {
		t.Fatalf("Search() result = %#v", got.Results[0])
	}
}

func TestSearchVectorDoesNotRequireEntityExtraction(t *testing.T) {
	want := []domain.SearchResult{{ID: "chunk-1", Text: "result", Score: 0.9}}
	service := newTestUseCase(
		t,
		embeddingOnlyTestProcessor{data: QueryData{Embedding: testEmbedding()}},
		testVectorSearcher{results: want},
		testGraphSearcher{},
	)

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyVector, Limit: 3,
	})
	if err != nil {
		t.Fatalf("Search() error = %v, want vector search without entity extraction", err)
	}
	if len(got.Results) != 1 || got.Results[0].ID != "chunk-1" {
		t.Fatalf("Search() results = %#v", got.Results)
	}
}

func TestAnswerUseCaseReturnsGeneratedAnswerWithExactSearchContext(t *testing.T) {
	searchResponse := domain.SearchResponse{
		Results: []domain.SearchResult{{
			ID: "chunk-1", Text: "Acme partnered with Northstar.", Metadata: map[string]string{"source": "launch.md"},
		}},
		GraphFacts: []domain.GraphFact{{
			SourceEntity: "Acme", RelationType: "partnered_with", TargetEntity: "Northstar",
			EvidenceChunkIDs: []string{"chunk-1"},
		}},
		Partial: true, VectorStatus: "ok", GraphStatus: "error",
	}
	searcher := searcherFuncForTest(func(context.Context, SearchRequest) (domain.SearchResponse, error) {
		return searchResponse, nil
	})
	generator := &testAnswerGenerator{
		answer: GeneratedAnswer{
			Text: `{"facts":[{"text":"Acme partnered with Northstar.","chunk_ids":["chunk-1"]}],"missing":[]}`,
			Metadata: domain.GenerationMetadata{
				Model: "qwen2.5:3b", ModelVersion: "qwen2.5:3b",
				PromptVersion: "rag-answer-v1", Temperature: 0,
			},
		},
	}
	answerer, err := NewAnswerUseCase(searcher, generator)
	if err != nil {
		t.Fatalf("NewAnswerUseCase() error = %v", err)
	}

	got, err := answerer.Answer(context.Background(), SearchRequest{
		Query: "  Who partnered with Acme?  ", Strategy: StrategyHybrid, Limit: 5, GraphDepth: 2,
	})
	if err != nil {
		t.Fatalf("Answer() error = %v", err)
	}
	if got.Query != "Who partnered with Acme?" || got.Answer != "Acme partnered with Northstar." ||
		!reflect.DeepEqual(got.Context, searchResponse.Results) ||
		!reflect.DeepEqual(got.GraphFacts, searchResponse.GraphFacts) ||
		got.Partial != searchResponse.Partial || got.VectorStatus != "ok" || got.GraphStatus != "error" {
		t.Fatalf("Answer() response = %#v", got)
	}
	if generator.calls != 1 || generator.query != got.Query ||
		!reflect.DeepEqual(generator.chunks, searchResponse.Results) ||
		!reflect.DeepEqual(generator.facts, searchResponse.GraphFacts) {
		t.Fatalf("generator inputs = %#v", generator)
	}
}

func TestAnswerUseCaseDoesNotGenerateWhenSearchFails(t *testing.T) {
	searchError := errors.New("retrieval unavailable")
	generator := &testAnswerGenerator{}
	answerer, err := NewAnswerUseCase(
		searcherFuncForTest(func(context.Context, SearchRequest) (domain.SearchResponse, error) {
			return domain.SearchResponse{}, searchError
		}),
		generator,
	)
	if err != nil {
		t.Fatalf("NewAnswerUseCase() error = %v", err)
	}
	_, err = answerer.Answer(context.Background(), SearchRequest{Query: "question"})
	if !errors.Is(err, searchError) || generator.calls != 0 {
		t.Fatalf("Answer() error = %v, generator calls = %d", err, generator.calls)
	}
}

func TestAnswerUseCaseMarksGenerationFailure(t *testing.T) {
	generationError := errors.New("Ollama unavailable")
	answerer, err := NewAnswerUseCase(
		searcherFuncForTest(func(context.Context, SearchRequest) (domain.SearchResponse, error) {
			return domain.SearchResponse{Results: []domain.SearchResult{}}, nil
		}),
		&testAnswerGenerator{err: generationError},
	)
	if err != nil {
		t.Fatalf("NewAnswerUseCase() error = %v", err)
	}
	_, err = answerer.Answer(context.Background(), SearchRequest{Query: "question"})
	if !errors.Is(err, ErrGenerationFailed) || !errors.Is(err, generationError) {
		t.Fatalf("Answer() error = %v, want marked generation error", err)
	}
}

func TestSearchGraphWithoutEntities(t *testing.T) {
	service := newTestUseCase(t, testProcessor{}, testVectorSearcher{}, testGraphSearcher{})

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyGraph, Limit: 3, GraphDepth: 1,
	})
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(got.Results) != 0 || got.GraphStatus != "skipped" {
		t.Fatalf("Search() response = %#v, want no results and skipped graph", got)
	}
}

func TestSearchGraphGlobalWithoutEntitySeeds(t *testing.T) {
	service := newTestUseCase(
		t,
		embeddingOnlyTestProcessor{data: QueryData{Embedding: testEmbedding()}},
		testVectorSearcher{},
		testGraphSearcher{globalResults: domain.GraphSearchResults{
			Chunks: []domain.SearchResult{{ID: "global-evidence", Text: "Global evidence", Score: 0.8}},
			Facts: []domain.GraphFact{{
				SourceEntity: "Acme", RelationType: "partner_of", TargetEntity: "Supplier",
				CommunityID: "community-1", EvidenceChunkIDs: []string{"global-evidence", "unreturned-evidence"},
			}},
		}},
	)

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "What are the common trends?", Strategy: StrategyGlobal, Limit: 1,
	})
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(got.Results) != 1 || got.Results[0].ID != "global-evidence" ||
		!reflect.DeepEqual(got.Results[0].Sources, []domain.Source{domain.SourceGraph}) {
		t.Fatalf("global results = %#v", got.Results)
	}
	if len(got.GraphFacts) != 1 || got.GraphFacts[0].CommunityID != "community-1" ||
		!reflect.DeepEqual(got.GraphFacts[0].EvidenceChunkIDs, []string{"global-evidence"}) {
		t.Fatalf("global facts = %#v", got.GraphFacts)
	}
	if got.VectorStatus != "skipped" || got.GraphStatus != "ok" || got.Partial {
		t.Fatalf("global source statuses = %#v", got)
	}
}

func TestSearchGraphGlobalRequiresValidEmbedding(t *testing.T) {
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: []float32{0.1}}},
		testVectorSearcher{},
		testGraphSearcher{},
	)
	_, err := service.Search(context.Background(), SearchRequest{
		Query: "What is the overall trend?", Strategy: StrategyGlobal, Limit: 1,
	})
	if !errors.Is(err, ErrInvalidQueryData) {
		t.Fatalf("Search() error = %v, want ErrInvalidQueryData", err)
	}
}

func TestSearchGraphGlobalPropagatesMissingCommunityIndex(t *testing.T) {
	wantErr := errors.New("community vector index is missing")
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: testEmbedding()}},
		testVectorSearcher{},
		testGraphSearcher{globalErr: wantErr},
	)
	_, err := service.Search(context.Background(), SearchRequest{
		Query: "What is the overall trend?", Strategy: StrategyGlobal, Limit: 1,
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("Search() error = %v, want explicit index error", err)
	}
}

func TestSearchGraphGlobalRejectsEmptyEvidenceResults(t *testing.T) {
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: testEmbedding()}},
		testVectorSearcher{},
		testGraphSearcher{},
	)
	_, err := service.Search(context.Background(), SearchRequest{
		Query: "What is the overall trend?", Strategy: StrategyGlobal, Limit: 1,
	})
	if !errors.Is(err, ErrGlobalGraphUnavailable) {
		t.Fatalf("Search() error = %v, want explicit empty-index error", err)
	}
}

func TestSearchHybridFusesRankings(t *testing.T) {
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: testEmbedding(), Entities: []string{"Acme"}}},
		testVectorSearcher{results: []domain.SearchResult{
			{ID: "shared", Text: "shared result", Score: 0.9},
			{ID: "vector-only", Text: "vector result", Score: 0.8},
		}},
		testGraphSearcher{results: domain.GraphSearchResults{
			Chunks: []domain.SearchResult{
				{ID: "shared", Text: "shared result"},
				{ID: "graph-only", Text: "graph result"},
			},
			Facts: []domain.GraphFact{{
				SourceEntity: "Acme", RelationType: "partner_of", TargetEntity: "Supplier",
				Distance: 1, EvidenceChunkIDs: []string{"shared"},
			}},
		}},
	)

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyHybrid, Limit: 3, GraphDepth: 2,
	})
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(got.Results) != 3 {
		t.Fatalf("Search() returned %d results, want 3", len(got.Results))
	}
	if got.Results[0].ID != "shared" || !reflect.DeepEqual(got.Results[0].Sources, []domain.Source{domain.SourceVector, domain.SourceGraph}) {
		t.Fatalf("top fused result = %#v", got.Results[0])
	}
	if got.Results[1].ID != "graph-only" || got.Results[2].ID != "vector-only" {
		t.Fatalf("fused result ordering = %q, %q, %q", got.Results[0].ID, got.Results[1].ID, got.Results[2].ID)
	}
	if len(got.GraphFacts) != 1 || got.GraphFacts[0].EvidenceChunkIDs[0] != "shared" {
		t.Fatalf("graph facts = %#v", got.GraphFacts)
	}
	if got.Partial || got.VectorStatus != "ok" || got.GraphStatus != "ok" {
		t.Fatalf("source status = %#v", got)
	}
}

func TestHybridGraphFactsOnlyReferenceReturnedEvidence(t *testing.T) {
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: testEmbedding(), Entities: []string{"Acme"}}},
		testVectorSearcher{results: []domain.SearchResult{
			{ID: "shared", Text: "shared evidence"},
			{ID: "a-vector", Text: "vector result"},
		}},
		testGraphSearcher{results: domain.GraphSearchResults{
			Chunks: []domain.SearchResult{
				{ID: "shared", Text: "shared evidence"},
				{ID: "z-graph", Text: "graph result"},
			},
			Facts: []domain.GraphFact{
				{
					SourceEntity: "Acme", RelationType: "partner_of", TargetEntity: "Supplier",
					Distance: 1, EvidenceChunkIDs: []string{"shared", "z-graph"},
				},
				{
					SourceEntity: "Acme", RelationType: "supplies", TargetEntity: "Device",
					Distance: 1, EvidenceChunkIDs: []string{"z-graph"},
				},
			},
		}},
	)

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyHybrid, Limit: 2, GraphDepth: 1,
	})
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if len(got.Results) != 2 || got.Results[0].ID != "shared" {
		t.Fatalf("results = %#v, want shared evidence in the top two", got.Results)
	}
	if len(got.GraphFacts) != 1 {
		t.Fatalf("graph facts = %#v, want only the fact with returned evidence", got.GraphFacts)
	}
	if !reflect.DeepEqual(got.GraphFacts[0].EvidenceChunkIDs, []string{"shared"}) {
		t.Fatalf("fact evidence IDs = %#v, want only returned chunk IDs", got.GraphFacts[0].EvidenceChunkIDs)
	}
}

func TestSearchRejectsInvalidRequest(t *testing.T) {
	service := newTestUseCase(t, testProcessor{}, testVectorSearcher{}, testGraphSearcher{})
	tests := []SearchRequest{
		{Strategy: StrategyVector, Limit: 1},
		{Query: "question", Strategy: StrategyVector},
		{Query: "question", Strategy: StrategyVector, Limit: MaxSearchLimit + 1},
		{Query: "question", Strategy: StrategyGraph, Limit: 1, GraphDepth: 3},
		{Query: "question", Strategy: "unknown", Limit: 1},
	}

	for _, request := range tests {
		if _, err := service.Search(context.Background(), request); !errors.Is(err, ErrInvalidRequest) {
			t.Errorf("Search(%+v) error = %v, want ErrInvalidRequest", request, err)
		}
	}
}

func TestSearchPropagatesVectorError(t *testing.T) {
	wantErr := errors.New("vector database unavailable")
	service := newTestUseCase(t, testProcessor{data: QueryData{Embedding: testEmbedding()}}, testVectorSearcher{err: wantErr}, testGraphSearcher{})

	_, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyVector, Limit: 1,
	})
	if !errors.Is(err, wantErr) {
		t.Fatalf("Search() error = %v, want wrapped vector error", err)
	}
}

func TestSearchRejectsUnexpectedEmbeddingDimension(t *testing.T) {
	service := newTestUseCase(t, testProcessor{data: QueryData{Embedding: []float32{0.1}}}, testVectorSearcher{}, testGraphSearcher{})

	_, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyVector, Limit: 1,
	})
	if !errors.Is(err, ErrInvalidQueryData) {
		t.Fatalf("Search() error = %v, want ErrInvalidQueryData", err)
	}
}

func TestHybridReturnsPartialResultsWhenOneSourceFails(t *testing.T) {
	vectorErr := errors.New("Qdrant unavailable")
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: testEmbedding(), Entities: []string{"Acme"}}},
		testVectorSearcher{err: vectorErr},
		testGraphSearcher{results: domain.GraphSearchResults{
			Chunks: []domain.SearchResult{{ID: "evidence", Text: "Supported fact"}},
			Facts: []domain.GraphFact{{
				SourceEntity: "Acme", RelationType: "partner_of", TargetEntity: "Supplier",
				Distance: 1, EvidenceChunkIDs: []string{"evidence"},
			}},
		}},
	)

	got, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyHybrid, Limit: 3, GraphDepth: 1,
	})
	if err != nil {
		t.Fatalf("Search() error = %v", err)
	}
	if !got.Partial || got.VectorStatus != "error" || got.GraphStatus != "ok" {
		t.Fatalf("source status = %#v", got)
	}
	if len(got.Results) != 1 || got.Results[0].ID != "evidence" || len(got.GraphFacts) != 1 {
		t.Fatalf("partial response = %#v", got)
	}
}

func TestHybridFailsWhenBothSourcesFail(t *testing.T) {
	service := newTestUseCase(
		t,
		testProcessor{data: QueryData{Embedding: testEmbedding(), Entities: []string{"Acme"}}},
		testVectorSearcher{err: errors.New("Qdrant unavailable")},
		testGraphSearcher{err: errors.New("Neo4j unavailable")},
	)
	_, err := service.Search(context.Background(), SearchRequest{
		Query: "question", Strategy: StrategyHybrid, Limit: 3, GraphDepth: 1,
	})
	if err == nil || !strings.Contains(err.Error(), "Qdrant unavailable") || !strings.Contains(err.Error(), "Neo4j unavailable") {
		t.Fatalf("Search() error = %v, want both source errors", err)
	}
}

func TestAnswerUseCaseMalformedDraftIsGenerationError(t *testing.T) {
	for _, raw := range []string{"not JSON", "{}", `{"facts":[]}`, `{"facts":[],"missing":[]}{ }`} {
		generator := &testAnswerGenerator{answer: GeneratedAnswer{Text: raw}}
		uc, err := NewAnswerUseCase(searcherFuncForTest(func(context.Context, SearchRequest) (domain.SearchResponse, error) {
			return domain.SearchResponse{}, nil
		}), generator)
		if err != nil {
			t.Fatal(err)
		}
		_, err = uc.Answer(context.Background(), SearchRequest{Query: "Question?"})
		if !errors.Is(err, ErrGenerationFailed) {
			t.Errorf("draft %q: %v", raw, err)
		}
	}
}

func TestAnswerNoAvailableSearchBranch(t *testing.T) {
	generator := &testAnswerGenerator{answer: GeneratedAnswer{Text: `{"facts":[],"missing":[]}`}}
	search := searcherFuncForTest(func(context.Context, SearchRequest) (domain.SearchResponse, error) {
		return domain.SearchResponse{VectorStatus: "error", GraphStatus: "skipped", Partial: true}, nil
	})
	uc, err := NewAnswerUseCase(search, generator)
	if err != nil {
		t.Fatal(err)
	}
	_, err = uc.Answer(context.Background(), SearchRequest{Query: "Question?"})
	if err == nil || errors.Is(err, ErrGenerationFailed) || generator.calls != 0 {
		t.Fatalf("err=%v generation calls=%d", err, generator.calls)
	}
}
