package ollama

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strconv"
	"strings"

	"retrieval-service/internal/domain"
	"retrieval-service/internal/usecase"
)

type promptInput struct {
	Passages  []map[string]map[int]string `json:"passages"`
	Questions map[string]string           `json:"questions"`
	sentences []domain.DraftFact
}

// Split at sentence-ending whitespace or a line break, never inside a decimal.
var passageBreak = regexp.MustCompile(`[.!?]\s+|[\r\n]+`)

func selectionPrompt(query string, chunks []domain.SearchResult) promptInput {
	input := promptInput{Questions: make(map[string]string), Passages: []map[string]map[int]string{}}
	for i, part := range usecase.QuestionParts(query) {
		input.Questions[strconv.Itoa(i+1)] = part
	}
	for _, chunk := range chunks {
		sentences := make(map[int]string)
		add := func(text string) {
			text = strings.TrimSpace(text)
			if text != "" && !strings.HasPrefix(text, "# ") {
				input.sentences = append(input.sentences, domain.DraftFact{Text: text, ChunkIDs: []string{chunk.ID}})
				sentences[len(input.sentences)] = text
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
		if len(sentences) > 0 {
			input.Passages = append(input.Passages, map[string]map[int]string{chunk.Metadata["title"]: sentences})
		}
	}
	return input
}

func (input promptInput) schema() map[string]any {
	properties := make(map[string]any)
	keys := make([]string, len(input.Questions))
	for i := range keys {
		keys[i] = strconv.Itoa(i + 1)
		properties[keys[i]] = map[string]any{"type": "array", "items": map[string]string{"type": "integer"}}
	}
	return map[string]any{"type": "object", "properties": properties, "required": keys}
}

func (input promptInput) resolve(raw string) (domain.AnswerDraft, error) {
	var choices map[string][]int
	if err := json.Unmarshal([]byte(raw), &choices); err != nil || len(choices) != len(input.Questions) {
		return domain.AnswerDraft{}, fmt.Errorf("invalid passage selection")
	}
	var draft domain.AnswerDraft
	for part := 1; part <= len(input.Questions); part++ {
		key := strconv.Itoa(part)
		if choices[key] == nil {
			return domain.AnswerDraft{}, fmt.Errorf("invalid passage selection for question %d", part)
		}
		seen := make(map[int]bool)
		var selected []domain.DraftFact
		for _, id := range choices[key] {
			if seen[id] {
				continue
			}
			seen[id] = true
			if id < 1 || id > len(input.sentences) {
				// Do not treat an invented ID as a legitimate abstention.
				draft.Facts = append(draft.Facts, domain.DraftFact{})
				continue
			}
			fact := input.sentences[id-1]
			fact.Part = part
			selected = append(selected, fact)
		}
		draft.Facts = append(draft.Facts, usecase.LinkEvidence(input.Questions[key], selected, input.sentences)...)
	}
	return draft, nil
}
