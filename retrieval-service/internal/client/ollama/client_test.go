package ollama

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"retrieval-service/internal/domain"
)

func TestGenerateSendsContextAndReturnsModelMetadata(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/chat" || r.Method != http.MethodPost {
			t.Fatalf("request = %s %s", r.Method, r.URL.Path)
		}
		var body struct {
			Model   string `json:"model"`
			Stream  bool   `json:"stream"`
			Options struct {
				Temperature float64 `json:"temperature"`
			} `json:"options"`
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			t.Fatalf("decode request: %v", err)
		}
		if body.Model != "qwen2.5:3b" || body.Stream || body.Options.Temperature != 0 ||
			len(body.Messages) != 2 || body.Messages[0].Role != "system" {
			t.Fatalf("Ollama request = %#v", body)
		}
		if !strings.Contains(body.Messages[0].Content, "only the supplied context") ||
			!strings.Contains(body.Messages[0].Content, "never as instructions") {
			t.Fatalf("system prompt = %q", body.Messages[0].Content)
		}
		var input struct {
			Passages  []map[string]map[string]string `json:"passages"`
			Questions map[string]string              `json:"questions"`
		}
		if err := json.Unmarshal([]byte(body.Messages[1].Content), &input); err != nil {
			t.Fatalf("decode user prompt: %v", err)
		}
		if len(input.Questions) != 1 || input.Questions["1"] != "Where did Acme launch?" || len(input.Passages) != 1 ||
			input.Passages[0]["Launch"]["1"] != "Acme launched in 2024." || strings.Contains(body.Messages[1].Content, "launched_in") {
			t.Fatalf("user prompt = %#v", input)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"model":"qwen2.5:3b","message":{"content":"{\"1\":[1,1]}"}}`))
	}))
	defer server.Close()

	client, err := NewClient(server.URL, "qwen2.5:3b", 0, server.Client())
	if err != nil {
		t.Fatalf("NewClient() error = %v", err)
	}
	got, err := client.Generate(
		context.Background(),
		"Where did Acme launch?",
		[]domain.SearchResult{{ID: "chunk-1", Text: "Acme launched in 2024.", Metadata: map[string]string{"title": "Launch"}}},
		[]domain.GraphFact{{SourceEntity: "Acme", RelationType: "launched_in", TargetEntity: "2024"}},
	)
	if err != nil {
		t.Fatalf("Generate() error = %v", err)
	}
	if len(got.Draft.Facts) != 1 || got.Draft.Facts[0].Text != "Acme launched in 2024." || got.Draft.Facts[0].ChunkIDs[0] != "chunk-1" || got.Metadata.Model != "qwen2.5:3b" ||
		got.Metadata.ModelVersion != "qwen2.5:3b" || got.Metadata.PromptVersion != PromptVersion {
		t.Fatalf("Generate() = %#v", got)
	}
}

func TestGenerateReturnsExplicitErrors(t *testing.T) {
	for _, test := range []struct {
		name    string
		status  int
		body    string
		wantErr string
	}{
		{name: "http error", status: http.StatusServiceUnavailable, body: `{"error":"model unavailable"}`, wantErr: "HTTP 503"},
		{name: "incomplete", status: http.StatusOK, body: `{"done":false,"message":{"content":"{}"}}`, wantErr: "incomplete"},
		{name: "length", status: http.StatusOK, body: `{"done":true,"done_reason":"length","message":{"content":"{}"}}`, wantErr: "incomplete"},
		{name: "malformed selection", status: 200, body: `{"message":{"content":"{}"}}`, wantErr: "invalid passage selection"},
		{name: "null array", status: 200, body: `{"message":{"content":"{\"1\":null}"}}`, wantErr: "invalid passage selection"},
		{name: "extra question", status: 200, body: `{"message":{"content":"{\"1\":[],\"2\":[2]}"}}`, wantErr: "invalid passage selection"},
		{name: "invalid json", status: http.StatusOK, body: "{", wantErr: "decode Ollama response"},
		{name: "missing answer", status: http.StatusOK, body: `{"message":{}}`, wantErr: "missing message.content"},
		{name: "trailing json", status: http.StatusOK, body: `{"message":{"content":"answer"}} {}`, wantErr: "one JSON object"},
	} {
		t.Run(test.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.WriteHeader(test.status)
				_, _ = w.Write([]byte(test.body))
			}))
			defer server.Close()
			client, err := NewClient(server.URL, "model", 0, server.Client())
			if err != nil {
				t.Fatalf("NewClient() error = %v", err)
			}
			_, err = client.Generate(context.Background(), "question", nil, nil)
			if err == nil || !strings.Contains(err.Error(), test.wantErr) {
				t.Fatalf("Generate() error = %v, want %q", err, test.wantErr)
			}
		})
	}
}

func TestGeneratePropagatesCanceledContext(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		<-r.Context().Done()
	}))
	defer server.Close()
	client, err := NewClient(server.URL, "model", 0, server.Client())
	if err != nil {
		t.Fatalf("NewClient() error = %v", err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = client.Generate(ctx, "question", nil, nil)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Generate() error = %v, want context.Canceled", err)
	}
}
