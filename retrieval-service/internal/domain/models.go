package domain

import "errors"

const (
	EmbeddingDimension = 384
	MaxSearchLimit     = 100
)

var (
	ErrGraphCommunityIndexUnavailable    = errors.New("graph community vector index is missing or not online")
	ErrGraphCommunityEvidenceUnavailable = errors.New("graph community index returned no evidence")
)

type Source string

const (
	SourceVector Source = "vector"
	SourceGraph  Source = "graph"
)

type SearchResult struct {
	ID         string            `json:"id"`
	Text       string            `json:"text"`
	DocumentID string            `json:"document_id,omitempty"`
	Metadata   map[string]string `json:"metadata,omitempty"`
	Score      float64           `json:"score"`
	Sources    []Source          `json:"sources"`
}

type GraphFact struct {
	SourceEntity     string   `json:"source_entity"`
	RelationType     string   `json:"relation_type"`
	TargetEntity     string   `json:"target_entity"`
	Distance         int      `json:"distance"`
	CommunityID      string   `json:"community_id,omitempty"`
	EvidenceChunkIDs []string `json:"source_chunk_ids"`
}

type GraphSearchResults struct {
	Chunks []SearchResult
	Facts  []GraphFact
}

type SearchResponse struct {
	Results      []SearchResult `json:"results"`
	GraphFacts   []GraphFact    `json:"graph_facts"`
	Partial      bool           `json:"partial"`
	VectorStatus string         `json:"vector_status"`
	GraphStatus  string         `json:"graph_status"`
}

type GenerationMetadata struct {
	Model         string  `json:"model"`
	ModelVersion  string  `json:"model_version"`
	PromptVersion string  `json:"prompt_version"`
	Temperature   float64 `json:"temperature"`
}

type AnswerResponse struct {
	Status       AnswerStatus       `json:"status"`
	Facts        []AnswerFact       `json:"facts"`
	Missing      []string           `json:"missing"`
	Query        string             `json:"query"`
	Answer       string             `json:"answer"`
	Context      []SearchResult     `json:"context"`
	GraphFacts   []GraphFact        `json:"graph_facts"`
	Partial      bool               `json:"partial"`
	VectorStatus string             `json:"vector_status"`
	GraphStatus  string             `json:"graph_status"`
	Generation   GenerationMetadata `json:"generation"`
}
