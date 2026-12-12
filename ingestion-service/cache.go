package main

import (
	"container/list"
	"sync"
	"time"
)

// queryContextCache memoizes query preprocessing (embedding and, when asked,
// extracted entities) for repeated identical queries.
//
// Preprocessing is the expensive part of a search: a CPU-only Ollama round trip
// for entity extraction costs seconds, while the retrieval itself costs
// milliseconds. Benchmarks that repeat the same query across strategies would
// otherwise redo that work on every call.
//
// The cache is off by default so that benchmark latency keeps describing a cold
// query. Enable it with QUERY_CACHE_ENTRIES to measure steady state.
type queryContextCache struct {
	mu      sync.Mutex
	entries map[string]*queryCacheEntry
	order   *list.List
	max     int
	ttl     time.Duration
	now     func() time.Time
}

type queryCacheEntry struct {
	embedding     []float32
	entities      []string
	entitiesReady bool
	expiresAt     time.Time
	element       *list.Element
}

func newQueryContextCache(max int, ttl time.Duration) *queryContextCache {
	if max < 1 {
		return nil
	}
	return &queryContextCache{
		entries: make(map[string]*queryCacheEntry, max),
		order:   list.New(),
		max:     max,
		ttl:     ttl,
		now:     time.Now,
	}
}

func (c *queryContextCache) enabled() bool {
	return c != nil && c.max > 0 && c.ttl > 0
}

func (c *queryContextCache) getEmbedding(key string) ([]float32, bool) {
	entry := c.lookup(key)
	if entry == nil || entry.embedding == nil {
		return nil, false
	}
	return entry.embedding, true
}

func (c *queryContextCache) getEntities(key string) ([]string, bool) {
	entry := c.lookup(key)
	if entry == nil || !entry.entitiesReady {
		return nil, false
	}
	return entry.entities, true
}

// storeEmbedding keeps the embedding even when an entry already exists so that
// an embedding-only call followed by an entity-extracting call shares work.
func (c *queryContextCache) storeEmbedding(key string, embedding []float32) {
	entry := c.touch(key)
	if entry == nil {
		return
	}
	entry.embedding = embedding
}

func (c *queryContextCache) storeEntities(key string, entities []string) {
	entry := c.touch(key)
	if entry == nil {
		return
	}
	entry.entities = entities
	entry.entitiesReady = true
}

func (c *queryContextCache) size() int {
	if !c.enabled() {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.entries)
}

func (c *queryContextCache) capacity() int {
	if c == nil {
		return 0
	}
	return c.max
}

func (c *queryContextCache) ttlSeconds() int {
	if c == nil {
		return 0
	}
	return int(c.ttl / time.Second)
}

func (c *queryContextCache) lookup(key string) *queryCacheEntry {
	if !c.enabled() {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	entry, ok := c.entries[key]
	if !ok {
		return nil
	}
	if !c.now().Before(entry.expiresAt) {
		c.remove(key, entry)
		return nil
	}
	c.order.MoveToFront(entry.element)
	return entry
}

func (c *queryContextCache) touch(key string) *queryCacheEntry {
	if !c.enabled() {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.now()
	if entry, ok := c.entries[key]; ok {
		if now.Before(entry.expiresAt) {
			c.order.MoveToFront(entry.element)
			return entry
		}
		c.remove(key, entry)
	}
	entry := &queryCacheEntry{expiresAt: now.Add(c.ttl)}
	entry.element = c.order.PushFront(key)
	c.entries[key] = entry
	for len(c.entries) > c.max {
		oldest := c.order.Back()
		if oldest == nil {
			break
		}
		oldestKey, ok := oldest.Value.(string)
		if !ok {
			c.order.Remove(oldest)
			continue
		}
		if victim, found := c.entries[oldestKey]; found {
			c.remove(oldestKey, victim)
		} else {
			c.order.Remove(oldest)
		}
	}
	return entry
}

func (c *queryContextCache) remove(key string, entry *queryCacheEntry) {
	delete(c.entries, key)
	if entry.element != nil {
		c.order.Remove(entry.element)
		entry.element = nil
	}
}
