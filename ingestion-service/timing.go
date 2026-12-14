package main

import (
	"log/slog"
	"os"
	"time"
)

// stageTimer records wall time, including failed attempts. Disabled by default.
func stageTimer(stage string) func() {
	if os.Getenv("RAG_STAGE_TIMINGS") != "1" {
		return func() {}
	}
	started := time.Now()
	return func() { slog.Info("stage_timing", "stage", stage, "duration_us", time.Since(started).Microseconds()) }
}
