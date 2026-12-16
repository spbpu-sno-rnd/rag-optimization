package usecase

import (
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"

	"retrieval-service/internal/domain"
)

var (
	companyName      = regexp.MustCompile(`\p{Lu}[\p{L}\d-]+(?: +\p{Lu}[\p{L}\d-]+)+`)
	indirectQuestion = regexp.MustCompile(`(?i)(?:['’]s\s+\w+ed\b|\b(?:of|via|indirect|connected|through (?:its|the|their))\b)`)
	qualifiedRole    = regexp.MustCompile(`(?i)\b(?:which|what) ([a-z-]+) (?:company|partner|organization|provider|operator|firm|business)\b`)
	requestedObject  = regexp.MustCompile(`(?i)\b(?:which|what) ([a-z-]+) (?:did|does|do|is|was|are|were)\b`)
	year             = regexp.MustCompile(`\b(?:19|20)\d\d\b`)
	datedMetric      = regexp.MustCompile(`(?i)^what (?:was|is) .+['’]s .*?\b([a-z]+) in (?:19|20)\d\d\b`)
	quantity         = regexp.MustCompile(`(?i)^(?:how many|how much|сколько)\s`)
	number           = regexp.MustCompile(`\d`)
	camelBoundary    = regexp.MustCompile(`(\p{Ll})(\p{Lu})`)
)

// A single shared surname or a generic word like "Transport" is not a bridge.
func linked(anchor, detail string) bool {
	return mentionsFullName(detail, companyName.FindAllString(anchor, -1))
}

func mentionsFullName(text string, names []string) bool {
	inText := companyName.FindAllString(text, -1)
	for _, name := range names {
		for _, other := range inText {
			if name == other {
				return true
			}
		}
	}
	return false
}

// LinkEvidence restores one unambiguous intermediate sentence for an indirect
// selection. A refusal or an invalid ID never triggers automatic retrieval.
func LinkEvidence(query string, selected, candidates []domain.DraftFact) []domain.DraftFact {
	names := queryNames(query)
	// If multiple sentences were chosen from a chunk, keep them distinct.
	counts := make(map[string]int)
	for _, fact := range selected {
		if len(fact.ChunkIDs) == 1 {
			counts[fact.ChunkIDs[0]]++
		}
	}
	var resolved []domain.DraftFact
	for _, fact := range selected {
		if len(fact.ChunkIDs) == 1 && counts[fact.ChunkIDs[0]] == 1 {
			resolved = append(resolved, preferSpecificSentence(query, names, fact, candidates)...)
		} else {
			resolved = append(resolved, fact)
		}
	}
	if len(resolved) != 1 || !indirectQuestion.MatchString(query) || len(names) == 0 {
		return resolved
	}
	detail := resolved[0]
	direct := mentionsQueryName(detail.Text, names)
	role := qualifiedRole.FindStringSubmatch(query)
	if direct && (len(names) < 2 || role == nil || mentionsTerm(detail.Text, role[1])) {
		return resolved
	}
	var bridge domain.DraftFact
	for _, candidate := range candidates {
		if direct {
			// A question may name both the starting point and the intermediary.
			if !mentionsTerm(candidate.Text, role[1]) || !sharesQueryName(names, detail.Text, candidate.Text) {
				continue
			}
		} else if !mentionsQueryName(candidate.Text, names) || !linked(candidate.Text, detail.Text) {
			continue
		}
		if bridge.Text != "" {
			return resolved
		}
		bridge = candidate
	}
	if bridge.Text == "" {
		return resolved
	}
	bridge.Part = detail.Part
	if direct {
		return []domain.DraftFact{detail, bridge}
	}
	return []domain.DraftFact{bridge, detail}
}

func sharesQueryName(names []string, left, right string) bool {
	for _, name := range names {
		if mentionsQueryName(left, []string{name}) && mentionsQueryName(right, []string{name}) {
			return true
		}
	}
	return false
}

func mentionsTerm(text, term string) bool {
	return mentionsQueryName(camelBoundary.ReplaceAllString(text, "$1 $2"), []string{term})
}

// A modifier in "which X company" distinguishes the target from an
// intermediate company. For simple nouns require literal coverage only when
// the context actually uses that term (cities, for instance, may be implicit).
func requestedTerm(query string, chunks []domain.SearchResult) string {
	if match := qualifiedRole.FindStringSubmatch(query); match != nil {
		return match[1]
	}
	if match := requestedObject.FindStringSubmatch(query); match != nil {
		for _, chunk := range chunks {
			if mentionsTerm(chunk.Text, match[1]) {
				return match[1]
			}
		}
	}
	return ""
}

func relevantEvidence(query string, facts []domain.AnswerFact, chunks []domain.SearchResult) ([]domain.AnswerFact, bool) {
	if len(facts) == 0 {
		return nil, false
	}
	names := queryNames(query)
	first, _, _ := strings.Cut(query, "?")
	_, subject, _ := strings.Cut(first, " ")
	fullNames := companyName.FindAllString(subject, -1)
	years := year.FindAllString(first, -1)
	metric := datedMetric.FindStringSubmatch(query)
	var direct, indirect []domain.AnswerFact
	for _, fact := range facts {
		if len(years) == 1 && !mentionsQueryName(fact.Text, years) {
			continue
		}
		if metric != nil && !mentionsTerm(fact.Text, metric[1]) {
			continue
		}
		if quantity.MatchString(query) && !number.MatchString(year.ReplaceAllString(fact.Text, "")) {
			continue
		}
		// In comparisons of several named entities, a shared location or
		// a single generic name token is not enough to identify either one.
		anchored := mentionsQueryName(fact.Text, names)
		if len(fullNames) > 1 {
			anchored = mentionsFullName(fact.Text, fullNames)
		}
		if anchored {
			direct = append(direct, fact)
		} else if indirectQuestion.MatchString(query) {
			indirect = append(indirect, fact)
		}
	}
	valid := direct
	for _, fact := range indirect {
		for _, anchor := range direct {
			if linked(anchor.Text, fact.Text) {
				valid = append(valid, fact)
				break
			}
		}
	}
	if _, clause, ok := strings.Cut(query, " that "); ok {
		var excerpts []string
		for _, fact := range valid {
			excerpts = append(excerpts, fact.Text)
		}
		if !coversNames(strings.Join(excerpts, " "), queryNames("that "+clause)) {
			return valid, false
		}
	}
	term := requestedTerm(query, chunks)
	if term != "" {
		for _, fact := range valid {
			if mentionsTerm(fact.Text, term) {
				return valid, true
			}
		}
		if qualifiedRole.MatchString(query) {
			return valid, false
		}
		return nil, false
	}
	return valid, len(valid) > 0
}

// Correct a neighbouring-sentence selection only within the model's chunk,
// for a shared subject and a more specific literal match. A contrast may
// require both sides; otherwise prefer a unique match for all named subjects.
func preferSpecificSentence(query string, names []string, selected domain.DraftFact, candidates []domain.DraftFact) []domain.DraftFact {
	if len(names) == 0 || !mentionsQueryName(selected.Text, names) {
		return []domain.DraftFact{selected}
	}
	var terms []string
	for _, word := range strings.FieldsFunc(query, func(r rune) bool { return !unicode.IsLetter(r) }) {
		if utf8.RuneCountInString(word) >= 5 && word == strings.ToLower(word) {
			terms = append(terms, word)
		}
	}
	score := func(text string) int {
		total := 0
		for i, term := range terms {
			if mentionsTerm(text, term) || (strings.HasSuffix(term, "y") && mentionsTerm(text, strings.TrimSuffix(term, "y")+"ied")) {
				total++
			}
			if i > 0 {
				phrase := terms[i-1] + " " + term
				if strings.Contains(query, phrase) && strings.Contains(strings.ToLower(text), phrase) {
					total++
				}
			}
		}
		return total
	}
	initial := score(selected.Text)
	bestScore := initial
	var best []domain.DraftFact
	for _, candidate := range candidates {
		if len(candidate.ChunkIDs) != 1 || candidate.ChunkIDs[0] != selected.ChunkIDs[0] || candidate.Text == selected.Text || !sharesQueryName(names, selected.Text, candidate.Text) {
			continue
		}
		n := score(candidate.Text)
		if n <= initial || n < bestScore {
			continue
		}
		if n > bestScore {
			best = nil
			bestScore = n
		}
		candidate.Part = selected.Part
		best = append(best, candidate)
	}
	if len(best) == 1 || (len(best) == 2 && strings.Contains(strings.ToLower(query), " or ")) {
		return best
	}
	var specific []domain.DraftFact
	for _, candidate := range best {
		if coversNames(candidate.Text, names) {
			specific = append(specific, candidate)
		}
	}
	if len(specific) == 1 {
		return specific
	}
	return []domain.DraftFact{selected}
}

func coversNames(text string, names []string) bool {
	for _, name := range names {
		if !mentionsQueryName(text, []string{name}) {
			return false
		}
	}
	return true
}
