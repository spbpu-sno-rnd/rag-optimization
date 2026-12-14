package http

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"retrieval-service/internal/client/ollama"
	"retrieval-service/internal/domain"
	"retrieval-service/internal/usecase"
)

// Exercise the real HTTP route, Ollama wire adapter and validator, not database ranking.
func TestPilotAnswer(t *testing.T) {
	corpus := "../../../../benchmark/datasets/01_pilot_acme/corpus"
	var chunks []domain.SearchResult
	for _, name := range []string{"06_atlas_processors.md", "07_cedar_packaging.md", "03_battery_transport.md"} {
		data, err := os.ReadFile(filepath.Join(corpus, name))
		if err != nil {
			t.Fatal(err)
		}
		chunks = append(chunks, domain.SearchResult{ID: name + "#0", DocumentID: name, Text: string(data)})
	}
	search := searcherFunc(func(context.Context, usecase.SearchRequest) (domain.SearchResponse, error) {
		return domain.SearchResponse{Results: chunks}, nil
	})
	atlas := domain.DraftFact{Part: 1, Text: "Atlas Components supplied processors to Orbit.", ChunkIDs: []string{chunks[0].ID}}
	cedar := domain.DraftFact{Part: 2, Text: "Cedar Plastics supplied protective cases to Acme for Aurora.", ChunkIDs: []string{chunks[1].ID}}
	route := domain.DraftFact{Text: "Harbor Logistics operates at Riverton Port and collects battery shipments there.", ChunkIDs: []string{chunks[2].ID}}
	d02 := "Who supplied processors for Acme's Orbit tablet, and who supplied protective cases for Aurora?"
	for _, tc := range []struct {
		name, query, status string
		facts               []domain.DraftFact
		want                []domain.DraftFact
	}{
		{"D02", d02, "complete", []domain.DraftFact{atlas, cedar}, []domain.DraftFact{atlas, cedar}},
		{"omitted Aurora", d02, "partial", []domain.DraftFact{atlas}, []domain.DraftFact{atlas}},
		{"omitted Orbit", d02, "partial", []domain.DraftFact{cedar}, []domain.DraftFact{cedar}},
		{"partial ID", d02, "partial", []domain.DraftFact{atlas, {Part: 2, Text: cedar.Text, ChunkIDs: []string{"invented"}}}, []domain.DraftFact{atlas}},
		{"partial quote", d02, "partial", []domain.DraftFact{atlas, {Part: 2, Text: "Orbit supplied Cedar.", ChunkIDs: cedar.ChunkIDs}}, []domain.DraftFact{atlas}},
		{"N04", "Through which port did Atlas Components ship processors to Orbit?", "insufficient_data", []domain.DraftFact{route}, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			draft, err := json.Marshal(domain.AnswerDraft{Facts: tc.facts, Missing: []string{}})
			if err != nil {
				t.Fatal(err)
			}
			upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var payload map[string]any
				if err := json.NewDecoder(r.Body).Decode(&payload); err != nil || payload["format"] != "json" {
					t.Errorf("expected JSON output mode: %v", err)
				}
				json.NewEncoder(w).Encode(map[string]any{"message": map[string]string{"content": string(draft)}})
			}))
			defer upstream.Close()
			client, err := ollama.NewClient(upstream.URL, "test", 0, upstream.Client())
			if err != nil {
				t.Fatal(err)
			}
			uc, err := usecase.NewAnswerUseCase(search, client)
			if err != nil {
				t.Fatal(err)
			}
			handler, err := NewHandler(search, uc)
			if err != nil {
				t.Fatal(err)
			}
			req, _ := json.Marshal(map[string]string{"query": tc.query})
			rec := httptest.NewRecorder()
			NewRouter(handler).ServeHTTP(rec, httptest.NewRequest("POST", "/v1/answer", strings.NewReader(string(req))))
			var got domain.AnswerResponse
			if rec.Code != 200 || json.Unmarshal(rec.Body.Bytes(), &got) != nil || string(got.Status) != tc.status || len(got.Facts) != len(tc.want) {
				t.Fatalf("response: %s", rec.Body)
			}
			for i, want := range tc.want {
				fact := got.Facts[i]
				if fact.Text != want.Text || len(fact.Citations) != 1 || fact.Citations[0].ChunkID != want.ChunkIDs[0] || fact.Citations[0].Text != want.Text || !strings.Contains(got.Answer, want.Text) {
					t.Fatalf("fact %d: %+v", i, fact)
				}
			}
			if strings.Contains(got.Answer, "Riverton") || strings.Contains(got.Answer, "Orbit supplied Cedar") {
				t.Fatalf("unsupported: %s", got.Answer)
			}
		})
	}
}
