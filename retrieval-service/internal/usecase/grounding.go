package usecase

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"retrieval-service/internal/domain"
)

const insufficientDataText = "В доступных документах недостаточно данных для ответа."

// Split only explicit follow-up questions; a conjunction joining nouns is not a new task.
var followUpQuestion = regexp.MustCompile(`(?i)(?:\?\s+|,?\s+(?:and|и|а)\s+)(who|which|what|where|when|why|how|(?:later|then)\s+[a-z]+ed|кто|что|где|когда|какой|какая|какие|сколько|как)\s+`)

func QuestionParts(query string) []string {
	var parts []string
	start := 0
	for _, match := range followUpQuestion.FindAllStringSubmatchIndex(query, -1) {
		end := match[0]
		if query[end] == '?' {
			end++
		}
		parts = append(parts, strings.TrimSpace(query[start:end]))
		start = match[2]
	}
	return append(parts, strings.TrimSpace(query[start:]))
}

// BuildGroundedAnswer accepts only verbatim facts supported by every referenced chunk.
// The legacy answer field stays plain text. Clients resolve citations in context.
func BuildGroundedAnswer(query string, draft domain.AnswerDraft, chunks []domain.SearchResult) domain.Answer {
	answer := domain.Answer{
		Status: domain.AnswerInsufficientData, Text: insufficientDataText,
		Facts: []domain.AnswerFact{}, Missing: []string{},
	}
	byID := make(map[string]domain.SearchResult, len(chunks))
	ambiguous := make(map[string]bool)
	for _, chunk := range chunks {
		if strings.TrimSpace(chunk.ID) == "" {
			continue
		}
		if previous, exists := byID[chunk.ID]; exists && (previous.Text != chunk.Text || previous.DocumentID != chunk.DocumentID || previous.Metadata["source"] != chunk.Metadata["source"]) {
			ambiguous[chunk.ID] = true
		}
		byID[chunk.ID] = chunk
	}
	parts := QuestionParts(query)
	verified := make([][]domain.AnswerFact, len(parts))
	rejected := false
	for _, fact := range draft.Facts {
		part := fact.Part
		if len(parts) == 1 && part == 0 {
			part = 1
		}
		if part < 1 || part > len(parts) {
			rejected = true
			continue
		}
		text := strings.TrimSpace(fact.Text)
		if text == "" || len(fact.ChunkIDs) == 0 {
			rejected = true
			continue
		}
		citations := make([]domain.Citation, 0, len(fact.ChunkIDs))
		seen := make(map[string]bool)
		valid := true
		for _, id := range fact.ChunkIDs {
			chunk, exists := byID[id]
			if !exists || ambiguous[id] || !containsPassage(chunk.Text, text) {
				valid = false
				break
			}
			if !seen[id] {
				citations = append(citations, domain.Citation{
					ChunkID: id, DocumentID: chunk.DocumentID, Text: text,
				})
				seen[id] = true
			}
		}
		if !valid {
			rejected = true
			continue
		}
		verified[part-1] = append(verified[part-1], domain.AnswerFact{Text: text, Citations: citations})
	}
	// Only verified citations can connect a second sentence to the requested subject.
	for i, facts := range verified {
		valid, complete := relevantEvidence(parts[i], facts, chunks)
		if len(valid) < len(facts) {
			rejected = true
		}
		if !complete && (len(parts) > 1 || len(valid) > 0) {
			answer.Missing = append(answer.Missing, parts[i])
		}
		answer.Facts = append(answer.Facts, valid...)
	}
	seenMissing := make(map[string]bool)
	for _, part := range answer.Missing {
		seenMissing[part] = true
	}
	invalidMissing := false
	for _, missing := range draft.Missing {
		missing = strings.TrimSpace(missing)
		if missing != "" && !strings.Contains(query, missing) {
			invalidMissing = true
			continue
		}
		if missing != "" && !seenMissing[missing] {
			answer.Missing = append(answer.Missing, missing)
			seenMissing[missing] = true
		}
	}
	if rejected {
		answer.Missing = append(answer.Missing, "Не удалось подтвердить часть ответа по доступным фрагментам.")
	}
	if invalidMissing {
		answer.Missing = append(answer.Missing, "Не удалось уточнить неподтверждённую часть вопроса.")
	}
	if len(answer.Facts) == 0 {
		return answer
	}
	answer.Status = domain.AnswerComplete
	if len(answer.Missing) > 0 {
		answer.Status = domain.AnswerPartial
	}
	paragraphs := make([]string, 0, len(answer.Facts)+len(answer.Missing))
	for _, fact := range answer.Facts {
		paragraphs = append(paragraphs, fact.Text)
	}
	for _, missing := range answer.Missing {
		text := missing
		if strings.Contains(query, missing) {
			paragraphs = append(paragraphs, "Недостаточно данных по части вопроса «"+text+"».")
		} else {
			paragraphs = append(paragraphs, "Недостаточно данных: "+text)
		}
	}
	answer.Text = strings.Join(paragraphs, "\n\n")
	return answer
}

// Do not clip a qualification or a negation from inside a sentence.
func containsPassage(chunk, quote string) bool {
	for start := 0; start < len(chunk); {
		pos := strings.Index(chunk[start:], quote)
		if pos < 0 {
			return false
		}
		pos += start
		end := pos + len(quote)
		before := strings.TrimRight(chunk[:pos], " \t\r")
		after := strings.TrimLeft(chunk[end:], " \t\r")
		leftBoundary := before == "" || strings.HasSuffix(before, "\n") ||
			(len(before) < pos && strings.ContainsRune(".!?", rune(before[len(before)-1])))
		rightBoundary := after == "" || after[0] == '\n' ||
			(len(after) < len(chunk)-end && strings.ContainsRune(".!?", rune(quote[len(quote)-1])))
		if leftBoundary && rightBoundary {
			return true
		}
		start = pos + 1
	}
	return false
}

// Conservative lexical guard against citing another named subject's route.
// This is not a semantic entailment check; implicit references may be dropped.
func queryNames(query string) []string {
	words := strings.FieldsFunc(query, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	var names []string
	for i, word := range words {
		first, _ := utf8.DecodeRuneInString(word)
		if i > 0 && unicode.IsUpper(first) {
			names = append(names, word)
		}
	}
	return names
}

func mentionsQueryName(text string, names []string) bool {
	if len(names) == 0 {
		return true
	}
	words := strings.FieldsFunc(text, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsDigit(r) })
	for _, word := range words {
		for _, name := range names {
			if strings.EqualFold(name, word) {
				return true
			}
		}
	}
	return false
}
