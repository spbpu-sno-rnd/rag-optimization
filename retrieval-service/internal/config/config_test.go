package config

import "testing"

func TestLoadRequiresNeo4jPassword(t *testing.T) {
	t.Setenv("NEO4J_PASSWORD", "")
	if _, err := Load(); err == nil {
		t.Fatal("Load() succeeded without NEO4J_PASSWORD")
	}
}

func TestLoadAppliesDefaults(t *testing.T) {
	t.Setenv("NEO4J_PASSWORD", "test-password")
	for _, key := range []string{"HTTP_ADDR", "INGESTION_URL", "INGESTION_TIMEOUT", "OLLAMA_URL", "GENERATION_MODEL", "GENERATION_TIMEOUT", "GENERATION_TEMPERATURE", "QDRANT_URL", "QDRANT_COLLECTION", "NEO4J_URI", "NEO4J_USERNAME"} {
		t.Setenv(key, "")
	}

	cfg, err := Load()
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if cfg.HTTPAddr != ":8080" || cfg.QdrantCollection != "documents" || cfg.IngestionTimeout.String() != "10s" ||
		cfg.OllamaURL != "http://localhost:11434" || cfg.GenerationModel != "qwen2.5:3b" ||
		cfg.GenerationTimeout.String() != "2m0s" || cfg.GenerationTemperature != 0 {
		t.Fatalf("unexpected defaults: %+v", cfg)
	}
}

func TestLoadRejectsInvalidURLs(t *testing.T) {
	t.Setenv("NEO4J_PASSWORD", "test-password")
	t.Setenv("QDRANT_URL", "not-a-url")
	if _, err := Load(); err == nil {
		t.Fatal("Load() succeeded with invalid QDRANT_URL")
	}
}

func TestLoadRejectsInvalidGenerationSettings(t *testing.T) {
	t.Setenv("NEO4J_PASSWORD", "test-password")
	t.Setenv("GENERATION_TEMPERATURE", "2.1")
	if _, err := Load(); err == nil {
		t.Fatal("Load() succeeded with an out-of-range generation temperature")
	}

	t.Setenv("GENERATION_TEMPERATURE", "0")
	t.Setenv("GENERATION_TIMEOUT", "0s")
	if _, err := Load(); err == nil {
		t.Fatal("Load() succeeded with a zero generation timeout")
	}
}
