package usecase

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"retrieval-service/internal/domain"
)

var (
	ErrInvalidAnswerDependency = errors.New("answer dependency is nil")
	ErrGenerationFailed        = errors.New("answer generation failed")
)

type Searcher interface {
	Search(ctx context.Context, request SearchRequest) (domain.SearchResponse, error)
}

type GeneratedAnswer struct {
	Text     string
	Metadata domain.GenerationMetadata
}

type AnswerGenerator interface {
	Generate(
		ctx context.Context,
		query string,
		context []domain.SearchResult,
		facts []domain.GraphFact,
	) (GeneratedAnswer, error)
}

type AnswerUseCase struct {
	searcher  Searcher
	generator AnswerGenerator
}

func NewAnswerUseCase(searcher Searcher, generator AnswerGenerator) (*AnswerUseCase, error) {
	if searcher == nil || generator == nil {
		return nil, ErrInvalidAnswerDependency
	}
	return &AnswerUseCase{searcher: searcher, generator: generator}, nil
}

func (u *AnswerUseCase) Answer(ctx context.Context, request SearchRequest) (domain.AnswerResponse, error) {
	if ctx == nil {
		return domain.AnswerResponse{}, fmt.Errorf("%w: context is nil", ErrInvalidRequest)
	}
	request.Query = strings.TrimSpace(request.Query)
	search, err := u.searcher.Search(ctx, request)
	if err != nil {
		return domain.AnswerResponse{}, fmt.Errorf("search evidence: %w", err)
	}
	if search.Partial && search.VectorStatus != "ok" && search.GraphStatus != "ok" {
		return domain.AnswerResponse{}, errors.New("search evidence: no available retrieval branch")
	}
	contextChunks := search.Results
	if contextChunks == nil {
		contextChunks = []domain.SearchResult{}
	}
	graphFacts := search.GraphFacts
	if graphFacts == nil {
		graphFacts = []domain.GraphFact{}
	}
	generated, err := u.generator.Generate(ctx, request.Query, contextChunks, graphFacts)
	if err != nil {
		return domain.AnswerResponse{}, fmt.Errorf("%w: %w", ErrGenerationFailed, err)
	}

	var draft domain.AnswerDraft
	if err := json.Unmarshal([]byte(generated.Text), &draft); err != nil || draft.Facts == nil || draft.Missing == nil {
		return domain.AnswerResponse{}, fmt.Errorf("%w: invalid structured draft", ErrGenerationFailed)
	}
	grounded := BuildGroundedAnswer(request.Query, draft, contextChunks)
	return domain.AnswerResponse{
		Status:       grounded.Status,
		Facts:        grounded.Facts,
		Missing:      grounded.Missing,
		Query:        request.Query,
		Answer:       grounded.Text,
		Context:      contextChunks,
		GraphFacts:   graphFacts,
		Partial:      search.Partial,
		VectorStatus: search.VectorStatus,
		GraphStatus:  search.GraphStatus,
		Generation:   generated.Metadata,
	}, nil
}
