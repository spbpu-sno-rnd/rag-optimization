package graph

import (
	"reflect"
	"testing"

	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
)

func TestGlobalFactsAttachEvidenceAndCommunity(t *testing.T) {
	record := &neo4j.Record{
		Keys: []string{"facts"},
		Values: []any{[]any{
			map[string]any{
				"source_entity": "Acme",
				"relation_type": "partner_of",
				"target_entity": "Supplier",
			},
			nil,
		}},
	}

	got, err := globalFacts(record, "community-1", "chunk-1")
	if err != nil {
		t.Fatalf("globalFacts() error = %v", err)
	}
	want := []struct {
		source, relation, target, community string
		evidence                            []string
	}{
		{
			source: "Acme", relation: "partner_of", target: "Supplier",
			community: "community-1", evidence: []string{"chunk-1"},
		},
	}
	if len(got) != 1 {
		t.Fatalf("globalFacts() returned %d facts, want 1", len(got))
	}
	fact := got[0]
	if fact.SourceEntity != want[0].source || fact.RelationType != want[0].relation ||
		fact.TargetEntity != want[0].target || fact.CommunityID != want[0].community ||
		!reflect.DeepEqual(fact.EvidenceChunkIDs, want[0].evidence) {
		t.Fatalf("global fact = %#v", fact)
	}
}

func TestGlobalFactsRejectMalformedRecords(t *testing.T) {
	tests := []struct {
		name string
		raw  any
	}{
		{name: "unexpected collection type", raw: "facts"},
		{name: "unexpected fact type", raw: []any{"fact"}},
		{name: "missing relation field", raw: []any{map[string]any{
			"source_entity": "Acme",
			"target_entity": "Supplier",
		}}},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			record := &neo4j.Record{Keys: []string{"facts"}, Values: []any{test.raw}}
			if _, err := globalFacts(record, "community-1", "chunk-1"); err == nil {
				t.Fatal("globalFacts() succeeded with malformed data")
			}
		})
	}
}
