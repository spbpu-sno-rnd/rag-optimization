package main

import (
	"reflect"
	"testing"
)

func TestBuildCommunitiesPartitionsDenseGroupsDeterministically(t *testing.T) {
	var chunks []chunk
	for _, name := range []string{"A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "C1", "C2", "C3"} {
		vector := make([]float32, embeddingDimension)
		vector[0] = 1
		chunks = append(chunks, chunk{
			ID:       "chunk-" + name,
			Text:     "Evidence for " + name,
			Vector:   vector,
			Entities: []string{name},
		})
	}

	var relations []relation
	addClique := func(names []string) {
		for i, source := range names {
			for _, target := range names[i+1:] {
				relations = append(relations, relation{
					Source: source, RelationType: "related_to", Target: target,
					SourceChunkIDs: []string{"chunk-" + source},
				})
			}
		}
	}
	addClique([]string{"A1", "A2", "A3", "A4"})
	addClique([]string{"B1", "B2", "B3", "B4"})
	addClique([]string{"C1", "C2", "C3"})
	relations = append(relations, relation{
		Source: "A1", RelationType: "bridges", Target: "B1",
		SourceChunkIDs: []string{"chunk-A1"},
	})

	first, err := buildCommunities(chunks, relations)
	if err != nil {
		t.Fatalf("buildCommunities() error = %v", err)
	}
	reversedChunks := append([]chunk(nil), chunks...)
	reversedRelations := append([]relation(nil), relations...)
	for left, right := 0, len(reversedChunks)-1; left < right; left, right = left+1, right-1 {
		reversedChunks[left], reversedChunks[right] = reversedChunks[right], reversedChunks[left]
	}
	for left, right := 0, len(reversedRelations)-1; left < right; left, right = left+1, right-1 {
		reversedRelations[left], reversedRelations[right] = reversedRelations[right], reversedRelations[left]
	}
	second, err := buildCommunities(reversedChunks, reversedRelations)
	if err != nil {
		t.Fatalf("buildCommunities() reversed error = %v", err)
	}
	if !reflect.DeepEqual(first, second) {
		t.Fatalf("community partition is not deterministic:\nfirst: %#v\nsecond: %#v", first, second)
	}
	if len(first) != 3 {
		t.Fatalf("communities = %d, want 3: %#v", len(first), first)
	}
	want := [][]string{{"A1", "A2", "A3", "A4"}, {"B1", "B2", "B3", "B4"}, {"C1", "C2", "C3"}}
	got := [][]string{first[0].Entities, first[1].Entities, first[2].Entities}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("community members = %#v, want %#v", got, want)
	}
	for _, item := range first {
		if len(item.Embedding) != embeddingDimension || len(item.EvidenceChunkIDs) == 0 || item.Summary == "" {
			t.Fatalf("incomplete community summary: %#v", item)
		}
	}
}

func TestBuildCommunitiesRejectsMissingEvidence(t *testing.T) {
	vector := make([]float32, embeddingDimension)
	vector[0] = 1
	_, err := buildCommunities(
		[]chunk{{ID: "present", Vector: vector, Entities: []string{"Acme"}}},
		[]relation{{Source: "Acme", RelationType: "partners_with", Target: "Supplier", SourceChunkIDs: []string{"missing"}}},
	)
	if err == nil {
		t.Fatal("buildCommunities() succeeded with missing fact evidence")
	}
}

func TestBuildCommunitiesAllowsCorpusWithoutEntities(t *testing.T) {
	communities, err := buildCommunities([]chunk{{ID: "plain-text"}}, nil)
	if err != nil {
		t.Fatalf("buildCommunities() error = %v", err)
	}
	if len(communities) != 0 {
		t.Fatalf("communities = %#v, want none", communities)
	}
}
