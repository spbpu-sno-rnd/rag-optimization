package usecase

import (
	"strings"
	"testing"

	"retrieval-service/internal/domain"
)

func TestGroundedEvidenceChain(t *testing.T) {
	const question = "Which rail company moves goods for Meridian's contracted carrier?"
	chunks := []domain.SearchResult{
		{ID: "a", Text: "Meridian contracted Delta Transport to move goods."},
		{ID: "b", Text: "Delta Transport partnered with GreenRail for cargo deliveries."},
		{ID: "c", Text: "Sigma Transport moves goods by rail for Zenith."},
	}
	bridge := domain.DraftFact{Text: chunks[0].Text, ChunkIDs: []string{"a"}}
	leg := domain.DraftFact{Text: chunks[1].Text, ChunkIDs: []string{"b"}}
	other := domain.DraftFact{Text: chunks[2].Text, ChunkIDs: []string{"c"}}
	for _, tt := range []struct {
		name   string
		facts  []domain.DraftFact
		status domain.AnswerStatus
		count  int
	}{
		{"both steps", []domain.DraftFact{bridge, leg}, domain.AnswerComplete, 2},
		{"reverse order", []domain.DraftFact{leg, bridge}, domain.AnswerComplete, 2},
		{"only intermediate contract", []domain.DraftFact{bridge}, domain.AnswerPartial, 1},
		{"merely sharing Transport", []domain.DraftFact{bridge, other}, domain.AnswerPartial, 1},
		{"forged bridge", []domain.DraftFact{{Text: bridge.Text, ChunkIDs: []string{"missing"}}, leg}, domain.AnswerInsufficientData, 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			got := BuildGroundedAnswer(question, domain.AnswerDraft{Facts: tt.facts}, chunks)
			if got.Status != tt.status || len(got.Facts) != tt.count || strings.Contains(got.Text, "Sigma") {
				t.Fatalf("unexpected chain: %+v", got)
			}
		})
	}
}

func TestLinkEvidenceFindsExplicitlyNamedIntermediate(t *testing.T) {
	first := domain.DraftFact{Text: "Luna partnered with Meridian Ltd.", ChunkIDs: []string{"a"}, Part: 1}
	second := domain.DraftFact{Text: "Meridian contracted Delta Transport.", ChunkIDs: []string{"b"}}
	unrelated := domain.DraftFact{Text: "Pine hired Coast Transport.", ChunkIDs: []string{"c"}}
	got := LinkEvidence("Which transport company is connected to Luna through its Meridian partnership?", []domain.DraftFact{first}, []domain.DraftFact{first, second, unrelated})
	if len(got) != 2 || got[1].Text != second.Text || got[1].Part != 1 {
		t.Fatalf("missing link: %+v", got)
	}
}

func TestMissingFollowUpAction(t *testing.T) {
	query := "Which company partnered with Luna and later hired Delta Transport?"
	parts := QuestionParts(query)
	if len(parts) != 2 || parts[0] != "Which company partnered with Luna" || parts[1] != "later hired Delta Transport?" {
		t.Fatalf("parts: %v", parts)
	}
	chunk := domain.SearchResult{ID: "a", Text: "Zenith partnered with Luna."}
	got := BuildGroundedAnswer(query, domain.AnswerDraft{Facts: []domain.DraftFact{{Text: chunk.Text, ChunkIDs: []string{"a"}, Part: 1}}}, []domain.SearchResult{chunk})
	if got.Status != domain.AnswerPartial || len(got.Missing) != 1 || got.Missing[0] != parts[1] {
		t.Fatalf("uncovered action: %+v", got)
	}
}

func TestRelativeClauseRequiresItsNamedSubject(t *testing.T) {
	query := "Which company makes the sensors that Delta Transport delivered to Luna?"
	chunk := domain.SearchResult{ID: "a", Text: "Delta Transport makes sensors."}
	got := BuildGroundedAnswer(query, domain.AnswerDraft{Facts: []domain.DraftFact{{Text: chunk.Text, ChunkIDs: []string{"a"}}}}, []domain.SearchResult{chunk})
	if got.Status != domain.AnswerPartial {
		t.Fatalf("missing destination: %+v", got)
	}
}

func TestContrastingEvidenceKeepsBothSidesInSelectedChunk(t *testing.T) {
	candidates := []domain.DraftFact{
		{Text: "Alba uses the Nova device.", ChunkIDs: []string{"a"}},
		{Text: "Terra supplied sensors to Nova.", ChunkIDs: []string{"a"}},
		{Text: "Alba supplied cases, not sensors for Nova.", ChunkIDs: []string{"a"}},
	}
	got := LinkEvidence("Did Alba provide sensors for Nova, or did another supplier provide them?", []domain.DraftFact{candidates[0]}, candidates)
	if len(got) != 2 || got[0].Text != candidates[1].Text || got[1].Text != candidates[2].Text {
		t.Fatalf("contrast: %+v", got)
	}
}

func TestDirectQuestionCannotBorrowAnotherCustomersRoute(t *testing.T) {
	chunks := []domain.SearchResult{
		{ID: "a", Text: "Orion contracted Delta Transport."},
		{ID: "b", Text: "Delta Transport ships goods through Dover Port for Zenith."},
	}
	draft := domain.AnswerDraft{Facts: []domain.DraftFact{
		{Text: chunks[0].Text, ChunkIDs: []string{"a"}},
		{Text: chunks[1].Text, ChunkIDs: []string{"b"}},
	}}
	got := BuildGroundedAnswer("Which port did Orion ship through?", draft, chunks)
	if len(got.Facts) != 0 || got.Status != domain.AnswerInsufficientData {
		t.Fatalf("borrowed another customer's route: %+v", got)
	}
}

func TestComparisonDoesNotUseIncidentalLocation(t *testing.T) {
	query := "Are Meridian Industries, based in Dover, and Delta Transport the same company?"
	chunks := []domain.SearchResult{
		{ID: "a", Text: "Meridian Industries is based in Dover."},
		{ID: "b", Text: "Delta Transport operates in Bristol."},
		{ID: "c", Text: "Another Firm ships goods via Dover."},
	}
	var draft domain.AnswerDraft
	for _, chunk := range chunks {
		draft.Facts = append(draft.Facts, domain.DraftFact{Text: chunk.Text, ChunkIDs: []string{chunk.ID}})
	}
	got := BuildGroundedAnswer(query, draft, chunks)
	if len(got.Facts) != 2 || strings.Contains(got.Text, "Another Firm") {
		t.Fatalf("unrelated comparison: %+v", got)
	}
}

func TestLinkEvidenceCorrectsBackgroundWithinSelectedSources(t *testing.T) {
	candidates := []domain.DraftFact{
		{Text: "Alba uses the Nova device.", ChunkIDs: []string{"a"}},
		{Text: "Terra supplied sensors to Nova.", ChunkIDs: []string{"a"}},
		{Text: "Alba launched Nova.", ChunkIDs: []string{"b"}},
		{Text: "Alba supplied optical sensors for Nova.", ChunkIDs: []string{"b"}},
	}
	got := LinkEvidence("Which sensors did Alba and Terra supply for Nova?", []domain.DraftFact{candidates[0], candidates[2]}, candidates)
	if len(got) != 2 || got[0].Text != candidates[1].Text || got[1].Text != candidates[3].Text {
		t.Fatalf("lost specific statements: %+v", got)
	}
	candidates = append(candidates, domain.DraftFact{Text: "Apex supplied cases, not sensors for Nova.", ChunkIDs: []string{"a"}})
	got = LinkEvidence("What did Terra supply for Nova?", []domain.DraftFact{candidates[0]}, candidates)
	if len(got) != 1 || got[0].Text != candidates[1].Text {
		t.Fatalf("missed inflected verb: %+v", got)
	}
}

func TestLinkEvidenceRejectsAmbiguousBridge(t *testing.T) {
	detail := domain.DraftFact{Text: "Delta Transport partnered with GreenRail.", ChunkIDs: []string{"d"}}
	got := LinkEvidence("Which rail company moves goods for Meridian's contracted carrier?", []domain.DraftFact{detail}, []domain.DraftFact{
		{Text: "Meridian contracted Delta Transport.", ChunkIDs: []string{"a"}},
		{Text: "Meridian changed its agreement with Delta Transport.", ChunkIDs: []string{"b"}},
		detail,
	})
	if len(got) != 1 || got[0].Text != detail.Text {
		t.Fatalf("guessed a bridge: %+v", got)
	}
}

func TestGroundingDoesNotAnswerWithAnotherMetricOrYear(t *testing.T) {
	for _, tc := range []struct{ query, text string }{
		{"What was Orion's revenue in 2024?", "Orion hired a director in 2024."},
		{"Did Orion acquire Luna in 2022?", "Orion acquired Luna in 2023."},
		{"How many units did Orion sell in 2023?", "Orion sold units in 2023."},
	} {
		draft := domain.AnswerDraft{Facts: []domain.DraftFact{{Text: tc.text, ChunkIDs: []string{"x"}}}}
		got := BuildGroundedAnswer(tc.query, draft, []domain.SearchResult{{ID: "x", Text: tc.text}})
		if got.Status != domain.AnswerInsufficientData || len(got.Facts) != 0 {
			t.Errorf("%s: %+v", tc.query, got)
		}
	}
}

func TestBuildGroundedAnswerCitesRetrievedEvidence(t *testing.T) {
	chunks := []domain.SearchResult{
		{ID: "a", DocumentID: "atlas", Text: "Atlas supplied processors for Orbit."},
		{ID: "b", DocumentID: "cedar", Text: "Cedar supplied protective casings for Aurora."},
	}
	answer := BuildGroundedAnswer("", domain.AnswerDraft{Facts: []domain.DraftFact{
		{Text: chunks[0].Text, ChunkIDs: []string{"a", "a"}},
		{Text: chunks[1].Text, ChunkIDs: []string{"b"}},
	}}, chunks)
	if answer.Status != domain.AnswerComplete || len(answer.Facts) != 2 || len(answer.Missing) != 0 {
		t.Fatalf("answer = %+v", answer)
	}
	if len(answer.Facts[0].Citations) != 1 || answer.Facts[0].Citations[0].DocumentID != "atlas" || answer.Facts[0].Citations[0].Text != chunks[0].Text {
		t.Fatalf("citation = %+v", answer.Facts[0])
	}
	if answer.Text != `Atlas supplied processors for Orbit.`+"\n\n"+`Cedar supplied protective casings for Aurora.` {
		t.Fatalf("rendered answer = %q", answer.Text)
	}
}

func TestBuildGroundedAnswerRejectsUnverifiedFacts(t *testing.T) {
	for _, test := range []struct {
		name string
		fact domain.DraftFact
	}{
		{"unknown ID", domain.DraftFact{Text: "Atlas supplied processors.", ChunkIDs: []string{"foreign"}}},
		{"one unknown citation", domain.DraftFact{Text: "Atlas supplied processors.", ChunkIDs: []string{"a", "foreign"}}},
		{"invented text", domain.DraftFact{Text: "Cedar supplied processors.", ChunkIDs: []string{"a"}}},
		{"missing citation", domain.DraftFact{Text: "Atlas supplied processors."}},
		{"empty text", domain.DraftFact{Text: " \n", ChunkIDs: []string{"a"}}},
		{"empty ID", domain.DraftFact{Text: "Atlas supplied processors.", ChunkIDs: []string{""}}},
	} {
		t.Run(test.name, func(t *testing.T) {
			answer := BuildGroundedAnswer("", domain.AnswerDraft{Facts: []domain.DraftFact{test.fact}}, []domain.SearchResult{{ID: "a", Text: "Atlas supplied processors."}})
			if answer.Status != domain.AnswerInsufficientData || len(answer.Facts) != 0 || answer.Facts == nil || answer.Missing == nil || !strings.Contains(answer.Text, "недостаточно данных") {
				t.Fatalf("unsafe answer = %+v", answer)
			}
		})
	}
}

func TestBuildGroundedAnswerPreservesConfirmedPart(t *testing.T) {
	for _, test := range []struct {
		name    string
		draft   domain.AnswerDraft
		missing string
	}{
		{"missing data", domain.AnswerDraft{Facts: []domain.DraftFact{{Text: "Aurora launched in 2023.", ChunkIDs: []string{"a"}}}, Missing: []string{"Production volume in 2024", "Production volume in 2024", " "}}, "Production volume in 2024"},
		{"rejected fact", domain.AnswerDraft{Facts: []domain.DraftFact{{Text: "Aurora launched in 2023.", ChunkIDs: []string{"a"}}, {Text: "Invented", ChunkIDs: []string{"a"}}}}, "Не удалось подтвердить часть ответа"},
	} {
		t.Run(test.name, func(t *testing.T) {
			answer := BuildGroundedAnswer("When was Aurora launched? Production volume in 2024?", test.draft, []domain.SearchResult{{ID: "a", Text: "Aurora launched in 2023."}})
			if answer.Status != domain.AnswerPartial || len(answer.Facts) != 1 || len(answer.Missing) != 1 || !strings.Contains(answer.Text, test.missing) {
				t.Fatalf("partial answer = %+v", answer)
			}
		})
	}
}

func TestBuildGroundedAnswerRequiresTextInEveryCitedChunk(t *testing.T) {
	answer := BuildGroundedAnswer("", domain.AnswerDraft{Facts: []domain.DraftFact{{Text: "Atlas supplied processors.", ChunkIDs: []string{"a", "b"}}}}, []domain.SearchResult{
		{ID: "a", Text: "Atlas supplied processors."}, {ID: "b", Text: "Cedar supplied casings."},
	})
	if len(answer.Facts) != 0 {
		t.Fatalf("accepted unrelated citation: %+v", answer)
	}
}

func TestBuildGroundedAnswerRejectsAmbiguousChunkID(t *testing.T) {
	answer := BuildGroundedAnswer("", domain.AnswerDraft{Facts: []domain.DraftFact{{Text: "Atlas supplied processors.", ChunkIDs: []string{"a"}}}}, []domain.SearchResult{
		{ID: "a", Text: "Atlas supplied processors."}, {ID: "a", Text: "Other content"}, {ID: "a", Text: "Atlas supplied processors."},
	})
	if len(answer.Facts) != 0 {
		t.Fatalf("accepted ambiguous ID: %+v", answer)
	}
}

func TestBuildGroundedAnswerWithEmptyContext(t *testing.T) {
	answer := BuildGroundedAnswer("", domain.AnswerDraft{}, nil)
	if answer.Status != domain.AnswerInsufficientData || answer.Facts == nil || answer.Missing == nil {
		t.Fatalf("empty answer = %+v", answer)
	}
}

func TestBuildGroundedAnswerDoesNotPublishClaimsFromMissing(t *testing.T) {
	answer := BuildGroundedAnswer("", domain.AnswerDraft{
		Facts:   []domain.DraftFact{{Text: "Atlas supplied processors.", ChunkIDs: []string{"a"}}},
		Missing: []string{"Delivery date is unknown. Cedar owns Atlas."},
	}, []domain.SearchResult{{ID: "a", Text: "Atlas supplied processors."}})
	if strings.Contains(answer.Text, "Cedar") || strings.Contains(strings.Join(answer.Missing, " "), "Cedar") || answer.Status != domain.AnswerPartial || len(answer.Missing) == 0 {
		t.Fatalf("unverified missing assertion escaped validation: %+v", answer)
	}
}

func TestBuildGroundedAnswerLabelsMissingAsQuestionExcerpt(t *testing.T) {
	answer := BuildGroundedAnswer("When did Atlas deliver? Who owns Cedar?", domain.AnswerDraft{
		Facts:   []domain.DraftFact{{Part: 1, Text: "Atlas supplied processors.", ChunkIDs: []string{"a"}}},
		Missing: []string{"Who owns Cedar?"},
	}, []domain.SearchResult{{ID: "a", Text: "Atlas supplied processors."}})
	if answer.Status != domain.AnswerPartial || len(answer.Missing) != 1 || answer.Missing[0] != "Who owns Cedar?" || !strings.Contains(answer.Text, `по части вопроса «Who owns Cedar?»`) {
		t.Fatalf("missing lost query provenance: %+v", answer)
	}
}

func TestGroundingDoesNotClipNumbersOrQualifications(t *testing.T) {
	chunk := domain.SearchResult{ID: "a", Text: "Orbit revision 1.25 is not approved."}
	for _, unsafe := range []string{"Orbit revision 1.", "25 is not approved.", "approved."} {
		draft := domain.AnswerDraft{Facts: []domain.DraftFact{{Text: unsafe, ChunkIDs: []string{"a"}}}}
		if got := BuildGroundedAnswer("", draft, []domain.SearchResult{chunk}); len(got.Facts) > 0 {
			t.Errorf("accepted clipped quote %q", unsafe)
		}
	}
}
