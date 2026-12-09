package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"sort"
	"strings"
)

const embeddingDimension = 384

type community struct {
	ID               string
	Summary          string
	Embedding        []float32
	Entities         []string
	EvidenceChunkIDs []string
}

func buildCommunities(chunks []chunk, relations []relation) ([]community, error) {
	entitySet := make(map[string]struct{})
	chunksByID := make(map[string]chunk, len(chunks))
	for _, item := range chunks {
		if _, exists := chunksByID[item.ID]; exists {
			return nil, fmt.Errorf("duplicate chunk ID %s", item.ID)
		}
		chunksByID[item.ID] = item
		for _, entity := range item.Entities {
			entity = strings.TrimSpace(entity)
			if entity != "" {
				entitySet[entity] = struct{}{}
			}
		}
	}
	for _, item := range relations {
		source, target := strings.TrimSpace(item.Source), strings.TrimSpace(item.Target)
		if source != "" {
			entitySet[source] = struct{}{}
		}
		if target != "" {
			entitySet[target] = struct{}{}
		}
	}

	entities := make([]string, 0, len(entitySet))
	for entity := range entitySet {
		entities = append(entities, entity)
	}
	sort.Strings(entities)
	if len(entities) == 0 {
		return []community{}, nil
	}

	entityIndexes := make(map[string]int, len(entities))
	for index, entity := range entities {
		entityIndexes[entity] = index
	}
	adjacency := make([]map[int]float64, len(entities))
	for index := range adjacency {
		adjacency[index] = make(map[int]float64)
	}
	for _, item := range relations {
		source, sourceExists := entityIndexes[strings.TrimSpace(item.Source)]
		target, targetExists := entityIndexes[strings.TrimSpace(item.Target)]
		if !sourceExists || !targetExists || source == target {
			continue
		}
		adjacency[source][target]++
		adjacency[target][source]++
	}

	groups := louvainGroups(adjacency)
	entityCommunity := make(map[string]int, len(entities))
	communityEntities := make(map[int][]string)
	for entityIndex, groupIndex := range groups {
		entityCommunity[entities[entityIndex]] = groupIndex
		communityEntities[groupIndex] = append(communityEntities[groupIndex], entities[entityIndex])
	}

	evidenceByCommunity := make(map[int]map[string]struct{}, len(communityEntities))
	for communityIndex := range communityEntities {
		evidenceByCommunity[communityIndex] = make(map[string]struct{})
	}
	for _, item := range chunks {
		for _, entity := range item.Entities {
			if communityIndex, exists := entityCommunity[entity]; exists {
				evidenceByCommunity[communityIndex][item.ID] = struct{}{}
			}
		}
	}
	factsByCommunity := make(map[int][]relation, len(communityEntities))
	for _, item := range relations {
		communityIndex, exists := entityCommunity[item.Source]
		if !exists {
			return nil, fmt.Errorf("relation source %q has no community", item.Source)
		}
		if len(item.SourceChunkIDs) == 0 {
			return nil, fmt.Errorf("relation %s has no evidence chunks", item.RelationType)
		}
		factsByCommunity[communityIndex] = append(factsByCommunity[communityIndex], item)
		for _, evidenceID := range item.SourceChunkIDs {
			if _, exists := chunksByID[evidenceID]; !exists {
				return nil, fmt.Errorf("relation %s has missing evidence %s", item.RelationType, evidenceID)
			}
			evidenceByCommunity[communityIndex][evidenceID] = struct{}{}
		}
	}

	communityIndexes := make([]int, 0, len(communityEntities))
	for index := range communityEntities {
		communityIndexes = append(communityIndexes, index)
	}
	sort.Slice(communityIndexes, func(i, j int) bool {
		return communityEntities[communityIndexes[i]][0] < communityEntities[communityIndexes[j]][0]
	})

	result := make([]community, 0, len(communityIndexes))
	for _, communityIndex := range communityIndexes {
		members := communityEntities[communityIndex]
		facts := factsByCommunity[communityIndex]
		sort.Slice(facts, func(i, j int) bool {
			if facts[i].Source != facts[j].Source {
				return facts[i].Source < facts[j].Source
			}
			if facts[i].RelationType != facts[j].RelationType {
				return facts[i].RelationType < facts[j].RelationType
			}
			return facts[i].Target < facts[j].Target
		})

		evidenceIDs := make([]string, 0, len(evidenceByCommunity[communityIndex]))
		for evidenceID := range evidenceByCommunity[communityIndex] {
			evidenceIDs = append(evidenceIDs, evidenceID)
		}
		sort.Strings(evidenceIDs)
		embedding, err := communityEmbedding(evidenceIDs, chunksByID)
		if err != nil {
			return nil, fmt.Errorf("build embedding for community %q: %w", members[0], err)
		}

		summary := "Entities: " + strings.Join(members, ", ")
		if len(facts) > 0 {
			lines := make([]string, 0, len(facts))
			for _, fact := range facts {
				lines = append(lines, fmt.Sprintf("%s --%s--> %s", fact.Source, fact.RelationType, fact.Target))
			}
			summary += "\nSupported facts:\n" + strings.Join(lines, "\n")
		}

		result = append(result, community{
			ID:               communityID(members),
			Summary:          summary,
			Embedding:        embedding,
			Entities:         append([]string(nil), members...),
			EvidenceChunkIDs: evidenceIDs,
		})
	}
	return result, nil
}

func louvainGroups(adjacency []map[int]float64) []int {
	type levelGraph struct {
		adjacency []map[int]float64
		members   [][]int
	}

	graph := levelGraph{
		adjacency: adjacency,
		members:   make([][]int, len(adjacency)),
	}
	for index := range graph.members {
		graph.members[index] = []int{index}
	}

	for level := 0; ; level++ {
		assignment, changed := moveLouvainNodes(graph.adjacency)
		communityNodes := make(map[int][]int)
		for node, group := range assignment {
			communityNodes[group] = append(communityNodes[group], node)
		}
		if !changed || len(communityNodes) == len(graph.adjacency) || level == 19 {
			return expandCommunities(assignment, graph.members, len(adjacency))
		}

		orderedGroups := make([]int, 0, len(communityNodes))
		for group := range communityNodes {
			orderedGroups = append(orderedGroups, group)
		}
		sort.Slice(orderedGroups, func(i, j int) bool {
			return communityNodes[orderedGroups[i]][0] < communityNodes[orderedGroups[j]][0]
		})
		newIndex := make(map[int]int, len(orderedGroups))
		for index, group := range orderedGroups {
			newIndex[group] = index
		}
		next := levelGraph{
			adjacency: make([]map[int]float64, len(orderedGroups)),
			members:   make([][]int, len(orderedGroups)),
		}
		for index := range next.adjacency {
			next.adjacency[index] = make(map[int]float64)
		}
		for oldNode, group := range assignment {
			next.members[newIndex[group]] = append(next.members[newIndex[group]], graph.members[oldNode]...)
			for neighbor, weight := range graph.adjacency[oldNode] {
				if oldNode > neighbor {
					continue
				}
				targetGroup := newIndex[assignment[neighbor]]
				if newIndex[group] == targetGroup {
					if oldNode == neighbor {
						next.adjacency[newIndex[group]][newIndex[group]] += weight
					} else {
						next.adjacency[newIndex[group]][newIndex[group]] += 2 * weight
					}
					continue
				}
				if oldNode == neighbor {
					continue
				}
				next.adjacency[newIndex[group]][targetGroup] += weight
				next.adjacency[targetGroup][newIndex[group]] += weight
			}
		}
		graph = next
	}
}

func expandCommunities(assignment []int, members [][]int, originalCount int) []int {
	result := make([]int, originalCount)
	for node, group := range assignment {
		for _, original := range members[node] {
			result[original] = group
		}
	}
	return result
}

func moveLouvainNodes(adjacency []map[int]float64) ([]int, bool) {
	assignment := make([]int, len(adjacency))
	totals := make([]float64, len(adjacency))
	degrees := make([]float64, len(adjacency))
	totalDegree := 0.0
	for node, edges := range adjacency {
		assignment[node] = node
		for _, weight := range edges {
			degrees[node] += weight
		}
		totals[node] = degrees[node]
		totalDegree += degrees[node]
	}
	if totalDegree == 0 {
		return assignment, false
	}

	changedAny := false
	for pass := 0; pass < len(adjacency)*2; pass++ {
		changed := false
		for node, edges := range adjacency {
			current := assignment[node]
			totals[current] -= degrees[node]
			weightsByCommunity := make(map[int]float64)
			selfWeight := edges[node]
			for neighbor, weight := range edges {
				if neighbor != node {
					weightsByCommunity[assignment[neighbor]] += weight
				}
			}
			if _, exists := weightsByCommunity[current]; !exists {
				weightsByCommunity[current] = 0
			}

			bestCommunity := current
			bestGain := weightsByCommunity[current] + selfWeight - degrees[node]*totals[current]/totalDegree
			for candidate, weight := range weightsByCommunity {
				gain := weight + selfWeight - degrees[node]*totals[candidate]/totalDegree
				if gain > bestGain+1e-12 || (math.Abs(gain-bestGain) <= 1e-12 && candidate < bestCommunity) {
					bestCommunity = candidate
					bestGain = gain
				}
			}
			assignment[node] = bestCommunity
			totals[bestCommunity] += degrees[node]
			if bestCommunity != current {
				changed = true
				changedAny = true
			}
		}
		if !changed {
			break
		}
	}
	return assignment, changedAny
}

func communityEmbedding(evidenceIDs []string, chunksByID map[string]chunk) ([]float32, error) {
	if len(evidenceIDs) == 0 {
		return nil, fmt.Errorf("community has no evidence chunks")
	}
	embedding := make([]float64, embeddingDimension)
	for _, evidenceID := range evidenceIDs {
		item, exists := chunksByID[evidenceID]
		if !exists {
			return nil, fmt.Errorf("evidence chunk %q does not exist", evidenceID)
		}
		if len(item.Vector) != embeddingDimension {
			return nil, fmt.Errorf("evidence chunk %q has embedding dimension %d, want %d", evidenceID, len(item.Vector), embeddingDimension)
		}
		for index, value := range item.Vector {
			embedding[index] += float64(value)
		}
	}
	norm := 0.0
	for _, value := range embedding {
		norm += value * value
	}
	if norm == 0 {
		return nil, fmt.Errorf("community embedding has zero norm")
	}
	norm = math.Sqrt(norm)
	result := make([]float32, embeddingDimension)
	for index, value := range embedding {
		result[index] = float32(value / norm)
	}
	return result, nil
}

func communityID(entities []string) string {
	hash := sha256.Sum256([]byte(strings.Join(entities, "\x00")))
	return "community-" + hex.EncodeToString(hash[:])
}
