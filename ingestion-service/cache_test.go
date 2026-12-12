package main

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type countingModelServer struct {
	server          *httptest.Server
	countCalls      atomic.Int32
	embedCalls      atomic.Int32
	extractionCalls atomic.Int32
}

func newCountingModelServer(t *testing.T) *countingModelServer {
	t.Helper()
	counter := &countingModelServer{}
	counter.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/count":
			counter.countCalls.Add(1)
			_, _ = fmt.Fprint(w, `{"tokens":12}`)
		case "/embed":
			counter.embedCalls.Add(1)
			_ = json.NewEncoder(w).Encode(map[string]any{"embedding": make([]float32, 384)})
		case "/api/chat":
			counter.extractionCalls.Add(1)
			_, _ = fmt.Fprint(w, `{"message":{"content":"{\"entities\":[\"Acme\"],\"relations\":[]}"}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(counter.server.Close)
	return counter
}

func (c *countingModelServer) modelClient() *modelClient {
	return newModelClient(config{
		ModelURL:      c.server.URL,
		OllamaURL:     c.server.URL,
		OllamaModel:   "fake",
		MaxConcurrent: 2,
	})
}

func postQueryContext(t *testing.T, handler http.Handler, body string) {
	t.Helper()
	recorder := httptest.NewRecorder()
	request := httptest.NewRequest(http.MethodPost, "/v1/query-context", strings.NewReader(body))
	handler.ServeHTTP(recorder, request)
	if recorder.Code != http.StatusOK {
		t.Fatalf("HTTP %d: %s", recorder.Code, recorder.Body.String())
	}
}

func TestQueryCacheDisabledByDefault(t *testing.T) {
	counter := newCountingModelServer(t)
	handler := queryHandler(counter.modelClient(), nil, newQueryContextCache(0, time.Minute))
	for range 3 {
		postQueryContext(t, handler, `{"query":"What did Acme launch?"}`)
	}
	if counter.countCalls.Load() != 3 || counter.embedCalls.Load() != 3 || counter.extractionCalls.Load() != 3 {
		t.Fatalf(
			"cache must be off when entries is 0: count=%d embed=%d extract=%d",
			counter.countCalls.Load(), counter.embedCalls.Load(), counter.extractionCalls.Load(),
		)
	}
}

func TestQueryCacheReusesEmbeddingAndEntities(t *testing.T) {
	counter := newCountingModelServer(t)
	handler := queryHandler(counter.modelClient(), nil, newQueryContextCache(8, time.Minute))

	for range 3 {
		postQueryContext(t, handler, `{"query":"What did Acme launch?"}`)
	}
	if counter.countCalls.Load() != 1 || counter.embedCalls.Load() != 1 || counter.extractionCalls.Load() != 1 {
		t.Fatalf(
			"repeated queries must reuse cached context: count=%d embed=%d extract=%d",
			counter.countCalls.Load(), counter.embedCalls.Load(), counter.extractionCalls.Load(),
		)
	}
}

func TestQueryCacheSharesEmbeddingWithEmbeddingOnlyCall(t *testing.T) {
	counter := newCountingModelServer(t)
	handler := queryHandler(counter.modelClient(), nil, newQueryContextCache(8, time.Minute))

	postQueryContext(t, handler, `{"query":"What did Acme launch?","include_entities":false}`)
	postQueryContext(t, handler, `{"query":"What did Acme launch?"}`)
	if counter.embedCalls.Load() != 1 {
		t.Fatalf("embedding calls = %d, want 1 shared between both callers", counter.embedCalls.Load())
	}
	if counter.extractionCalls.Load() != 1 {
		t.Fatalf("extraction calls = %d, want 1", counter.extractionCalls.Load())
	}

	// An embedding-only caller after an extracting caller must not receive entities.
	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodPost, "/v1/query-context", strings.NewReader(`{"query":"What did Acme launch?","include_entities":false}`)))
	var result struct {
		Entities []string `json:"entities"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &result); err != nil {
		t.Fatal(err)
	}
	if len(result.Entities) != 0 {
		t.Fatalf("embedding-only response leaked entities: %v", result.Entities)
	}
}

func TestQueryCacheDistinguishesQueriesAndEvictsOldest(t *testing.T) {
	cache := newQueryContextCache(2, time.Minute)
	cache.storeEmbedding("a", []float32{1})
	cache.storeEmbedding("b", []float32{2})
	if _, ok := cache.getEmbedding("a"); !ok {
		t.Fatal("entry a must be cached")
	}
	cache.storeEmbedding("c", []float32{3})
	if cache.size() != 2 {
		t.Fatalf("cache size = %d, want 2", cache.size())
	}
	if _, ok := cache.getEmbedding("b"); ok {
		t.Fatal("least recently used entry b must be evicted")
	}
	if _, ok := cache.getEmbedding("a"); !ok {
		t.Fatal("recently used entry a must stay cached")
	}
}

func TestQueryCacheExpiresEntries(t *testing.T) {
	cache := newQueryContextCache(4, 30*time.Second)
	now := time.Unix(0, 0)
	cache.now = func() time.Time { return now }
	cache.storeEntities("a", []string{"Acme"})
	if _, ok := cache.getEntities("a"); !ok {
		t.Fatal("entry must be cached before it expires")
	}
	now = now.Add(31 * time.Second)
	if _, ok := cache.getEntities("a"); ok {
		t.Fatal("entry must expire after its TTL")
	}
	if cache.size() != 0 {
		t.Fatalf("expired entry must be dropped, size = %d", cache.size())
	}
}

func TestHealthReportsQueryCacheStatus(t *testing.T) {
	counter := newCountingModelServer(t)
	handler := queryHandler(counter.modelClient(), nil, newQueryContextCache(16, 45*time.Second))
	postQueryContext(t, handler, `{"query":"What did Acme launch?"}`)

	recorder := httptest.NewRecorder()
	handler.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, "/healthz", nil))
	if recorder.Code != http.StatusOK {
		t.Fatalf("HTTP %d", recorder.Code)
	}
	var status struct {
		Status     string           `json:"status"`
		QueryCache queryCacheStatus `json:"query_cache"`
	}
	if err := json.Unmarshal(recorder.Body.Bytes(), &status); err != nil {
		t.Fatal(err)
	}
	if status.Status != "ok" {
		t.Fatalf("status = %q", status.Status)
	}
	if !status.QueryCache.Enabled || status.QueryCache.Entries != 16 ||
		status.QueryCache.TTLSeconds != 45 || status.QueryCache.Size != 1 {
		t.Fatalf("query cache status = %#v", status.QueryCache)
	}
}
