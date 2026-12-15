package ollama

import (
	"encoding/json"
	"fmt"
	"regexp"
	"retrieval-service/internal/domain"
	"retrieval-service/internal/usecase"
	"strings"
)

type question struct {
	Number int    `json:"number"`
	Text   string `json:"text"`
}
type passage struct {
	ID      int    `json:"id"`
	Text    string `json:"text"`
	chunkID string
}
type promptInput struct {
	Questions  []question         `json:"questions"`
	Passages   []passage          `json:"passages"`
	GraphFacts []domain.GraphFact `json:"graph_facts,omitempty"`
}

// Split at sentence-ending whitespace or a line break, never inside a decimal.
// Preserve the exact text: a selected sentence must still pass server-side grounding.
var passageBreak = regexp.MustCompile(`[.!?]\s+|[\r\n]+`)

func selectionPrompt(query string, chunks []domain.SearchResult) promptInput {
	input := promptInput{Passages: []passage{}}
	for i, part := range usecase.QuestionParts(query) {
		input.Questions = append(input.Questions, question{i + 1, part})
	}
	for _, chunk := range chunks {
		add := func(text string) {
			text = strings.TrimSpace(text)
			if text != "" && !strings.HasPrefix(text, "# ") {
				input.Passages = append(input.Passages, passage{len(input.Passages) + 1, text, chunk.ID})
			}
		}
		start := 0
		for _, boundary := range passageBreak.FindAllStringIndex(chunk.Text, -1) {
			end := boundary[0]
			if strings.ContainsRune(".!?", rune(chunk.Text[end])) {
				end++
			}
			add(chunk.Text[start:end])
			start = boundary[1]
		}
		add(chunk.Text[start:])
	}
	return input
}

func (input promptInput) resolve(raw string) (domain.AnswerDraft, error) {
	var response struct {
		Selections []struct {
			Question int `json:"question"`
			Passage  int `json:"passage"`
		} `json:"selections"`
	}
	if err := json.Unmarshal([]byte(raw), &response); err != nil || response.Selections == nil {
		return domain.AnswerDraft{}, fmt.Errorf("invalid passage selection")
	}
	draft := domain.AnswerDraft{Facts: []domain.DraftFact{}, Missing: []string{}}
	seen := make(map[[2]int]bool)
	for _, choice := range response.Selections {
		key := [2]int{choice.Question, choice.Passage}
		if seen[key] {
			continue
		}
		seen[key] = true
		if choice.Question < 1 || choice.Question > len(input.Questions) || choice.Passage < 1 || choice.Passage > len(input.Passages) {
			// Leave invalid selections unsupported so grounding can preserve other valid parts.
			draft.Facts = append(draft.Facts, domain.DraftFact{})
			continue
		}
		p := input.Passages[choice.Passage-1]
		draft.Facts = append(draft.Facts, domain.DraftFact{Part: choice.Question, Text: p.Text, ChunkIDs: []string{p.chunkID}})
	}
	return draft, nil
}
