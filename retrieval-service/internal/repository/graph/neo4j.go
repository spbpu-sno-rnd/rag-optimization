package graph

import (
	"context"
	"fmt"
	"sort"
	"strings"

	"github.com/neo4j/neo4j-go-driver/v5/neo4j"

	"retrieval-service/internal/domain"
	"retrieval-service/internal/timing"
)

const localSearchQuery = `
MATCH (seed:Entity)
WHERE any(name IN $entities WHERE toLower(seed.name) = toLower(name))
MATCH path = (seed)-[:RELATED_TO*1..2]-()
WHERE length(path) <= $depth
WITH seed, relationships(path) AS pathRelations
UNWIND range(0, size(pathRelations) - 1) AS hopIndex
WITH pathRelations[hopIndex] AS relation, hopIndex + 1 AS distance
WITH relation, startNode(relation) AS source, endNode(relation) AS target, min(distance) AS distance
WITH source, target, relation, distance, coalesce(relation.source_chunk_ids, []) AS source_chunk_ids
WHERE relation.relation_type IS NOT NULL AND size(source_chunk_ids) > 0
UNWIND source_chunk_ids AS evidence_id
MATCH (chunk:Chunk {id: evidence_id})
OPTIONAL MATCH (document:Document)-[:HAS_CHUNK]->(chunk)
RETURN source.name AS source_entity, relation.relation_type AS relation_type,
       target.name AS target_entity, distance, chunk.id AS evidence_id,
       chunk.text AS evidence_text, document.id AS document_id
ORDER BY distance ASC, source_entity ASC, relation_type ASC, target_entity ASC, evidence_id ASC
LIMIT $limit
`

const globalSearchQuery = `
CALL db.index.vector.queryNodes('community_embedding', $community_limit, $embedding)
YIELD node AS community, score
CALL {
  WITH community
  MATCH (community)-[:HAS_EVIDENCE]->(chunk:Chunk)
  OPTIONAL MATCH (community)-[:HAS_ENTITY]->(source:Entity)-[relation:RELATED_TO]->(target:Entity)
  WHERE chunk.id IN coalesce(relation.source_chunk_ids, [])
  WITH chunk,
       collect(DISTINCT CASE WHEN relation IS NULL THEN null ELSE {
         source_entity: source.name,
         relation_type: relation.relation_type,
         target_entity: target.name
       } END) AS facts,
       count(DISTINCT relation) AS fact_count
  OPTIONAL MATCH (document:Document)-[:HAS_CHUNK]->(chunk)
  RETURN chunk.id AS evidence_id, chunk.text AS evidence_text, document.id AS document_id,
         facts, fact_count
  ORDER BY fact_count DESC, evidence_id ASC
  LIMIT $result_limit
}
RETURN community.id AS community_id, score AS community_score, evidence_id, evidence_text,
       document_id, facts, fact_count
ORDER BY community_score DESC, fact_count DESC, evidence_id ASC
`

const communityIndexStateQuery = `
SHOW VECTOR INDEXES YIELD name, state
WHERE name = $name
RETURN state
`

type Neo4j struct {
	driver   neo4j.DriverWithContext
	database string
}

func NewNeo4j(uri, username, password, database string) (*Neo4j, error) {
	if strings.TrimSpace(uri) == "" || strings.TrimSpace(database) == "" {
		return nil, fmt.Errorf("Neo4j URI and database must not be empty")
	}
	driver, err := neo4j.NewDriverWithContext(uri, neo4j.BasicAuth(username, password, ""))
	if err != nil {
		return nil, fmt.Errorf("create Neo4j driver: %w", err)
	}
	return &Neo4j{driver: driver, database: database}, nil
}

func (n *Neo4j) CheckConnectivity(ctx context.Context) error {
	if err := n.driver.VerifyConnectivity(ctx); err != nil {
		return fmt.Errorf("verify Neo4j connectivity: %w", err)
	}
	return nil
}

func (n *Neo4j) Search(ctx context.Context, entities []string, depth, limit int) (domain.GraphSearchResults, error) {
	defer timing.Stage("neo4j_search")()
	session := n.driver.NewSession(ctx, neo4j.SessionConfig{
		AccessMode:   neo4j.AccessModeRead,
		DatabaseName: n.database,
	})
	value, queryErr := session.ExecuteRead(ctx, func(tx neo4j.ManagedTransaction) (any, error) {
		result, err := tx.Run(ctx, localSearchQuery, map[string]any{
			"entities": entities,
			"depth":    depth,
			"limit":    limit,
		})
		if err != nil {
			return nil, err
		}

		results := domain.GraphSearchResults{
			Chunks: make([]domain.SearchResult, 0),
			Facts:  make([]domain.GraphFact, 0),
		}
		chunkIndexes := make(map[string]int)
		type factKey struct {
			sourceEntity string
			relationType string
			targetEntity string
		}
		factIndexes := make(map[factKey]int)
		for result.Next(ctx) {
			record := result.Record()
			sourceEntity, err := requiredString(record, "source_entity")
			if err != nil {
				return nil, err
			}
			relationType, err := requiredString(record, "relation_type")
			if err != nil {
				return nil, err
			}
			targetEntity, err := requiredString(record, "target_entity")
			if err != nil {
				return nil, err
			}
			distance, err := requiredInt(record, "distance")
			if err != nil {
				return nil, err
			}
			if distance < 1 {
				return nil, fmt.Errorf("Neo4j returned a fact with invalid distance %d", distance)
			}

			evidenceID, err := requiredString(record, "evidence_id")
			if err != nil {
				return nil, err
			}
			evidenceText, err := requiredString(record, "evidence_text")
			if err != nil {
				return nil, err
			}

			key := factKey{sourceEntity: sourceEntity, relationType: relationType, targetEntity: targetEntity}
			factIndex, exists := factIndexes[key]
			if !exists {
				factIndex = len(results.Facts)
				factIndexes[key] = factIndex
				results.Facts = append(results.Facts, domain.GraphFact{
					SourceEntity: sourceEntity,
					RelationType: relationType,
					TargetEntity: targetEntity,
					Distance:     distance,
				})
			} else if distance < results.Facts[factIndex].Distance {
				results.Facts[factIndex].Distance = distance
			}
			if !containsChunkID(results.Facts[factIndex].EvidenceChunkIDs, evidenceID) {
				results.Facts[factIndex].EvidenceChunkIDs = append(results.Facts[factIndex].EvidenceChunkIDs, evidenceID)
			}

			if index, exists := chunkIndexes[evidenceID]; exists {
				if results.Chunks[index].Text != evidenceText {
					return nil, fmt.Errorf("Neo4j returned conflicting text for evidence chunk %q", evidenceID)
				}
				if results.Chunks[index].Score < 1/float64(distance) {
					results.Chunks[index].Score = 1 / float64(distance)
				}
				continue
			}
			item := domain.SearchResult{ID: evidenceID, Text: evidenceText, Score: 1 / float64(distance)}
			if rawDocumentID, found := record.Get("document_id"); found {
				if documentID, ok := rawDocumentID.(string); ok {
					item.DocumentID = documentID
				}
			}
			chunkIndexes[evidenceID] = len(results.Chunks)
			results.Chunks = append(results.Chunks, item)
		}
		if err := result.Err(); err != nil {
			return nil, err
		}
		return results, nil
	})
	closeErr := session.Close(ctx)
	if queryErr != nil {
		return domain.GraphSearchResults{}, fmt.Errorf("execute Neo4j local search: %w", queryErr)
	}
	if closeErr != nil {
		return domain.GraphSearchResults{}, fmt.Errorf("close Neo4j session: %w", closeErr)
	}
	results, ok := value.(domain.GraphSearchResults)
	if !ok {
		return domain.GraphSearchResults{}, fmt.Errorf("Neo4j local search returned unexpected result type %T", value)
	}
	return results, nil
}

func (n *Neo4j) SearchGlobal(ctx context.Context, embedding []float32, limit int) (domain.GraphSearchResults, error) {
	defer timing.Stage("neo4j_global_search")()
	if len(embedding) != domain.EmbeddingDimension {
		return domain.GraphSearchResults{}, fmt.Errorf("global graph search embedding has dimension %d, want %d", len(embedding), domain.EmbeddingDimension)
	}
	if limit < 1 || limit > domain.MaxSearchLimit {
		return domain.GraphSearchResults{}, fmt.Errorf("global graph search limit must be between 1 and %d", domain.MaxSearchLimit)
	}
	queryEmbedding := make([]float64, len(embedding))
	for index, value := range embedding {
		queryEmbedding[index] = float64(value)
	}
	session := n.driver.NewSession(ctx, neo4j.SessionConfig{
		AccessMode:   neo4j.AccessModeRead,
		DatabaseName: n.database,
	})
	value, queryErr := session.ExecuteRead(ctx, func(tx neo4j.ManagedTransaction) (any, error) {
		indexResult, err := tx.Run(ctx, communityIndexStateQuery, map[string]any{"name": "community_embedding"})
		if err != nil {
			return nil, err
		}
		if !indexResult.Next(ctx) {
			if err := indexResult.Err(); err != nil {
				return nil, err
			}
			return nil, domain.ErrGraphCommunityIndexUnavailable
		}
		state, found := indexResult.Record().Get("state")
		if !found || state != "ONLINE" {
			return nil, domain.ErrGraphCommunityIndexUnavailable
		}
		if _, err := indexResult.Consume(ctx); err != nil {
			return nil, err
		}
		result, err := tx.Run(ctx, globalSearchQuery, map[string]any{
			"community_limit": limit,
			"result_limit":    limit,
			"embedding":       queryEmbedding,
		})
		if err != nil {
			return nil, err
		}

		results := domain.GraphSearchResults{
			Chunks: make([]domain.SearchResult, 0),
			Facts:  make([]domain.GraphFact, 0),
		}
		chunkIndexes := make(map[string]int)
		type factKey struct {
			communityID string
			source      string
			relation    string
			target      string
		}
		factIndexes := make(map[factKey]int)
		for result.Next(ctx) {
			record := result.Record()
			communityID, err := requiredString(record, "community_id")
			if err != nil {
				return nil, err
			}
			score, err := requiredFloat(record, "community_score")
			if err != nil {
				return nil, err
			}
			evidenceID, err := requiredString(record, "evidence_id")
			if err != nil {
				return nil, err
			}
			evidenceText, err := requiredString(record, "evidence_text")
			if err != nil {
				return nil, err
			}

			if index, exists := chunkIndexes[evidenceID]; exists {
				if results.Chunks[index].Text != evidenceText {
					return nil, fmt.Errorf("Neo4j returned conflicting text for evidence chunk %q", evidenceID)
				}
				if score > results.Chunks[index].Score {
					results.Chunks[index].Score = score
				}
			} else {
				item := domain.SearchResult{
					ID:    evidenceID,
					Text:  evidenceText,
					Score: score,
				}
				if rawDocumentID, found := record.Get("document_id"); found {
					if documentID, ok := rawDocumentID.(string); ok {
						item.DocumentID = documentID
					}
				}
				chunkIndexes[evidenceID] = len(results.Chunks)
				results.Chunks = append(results.Chunks, item)
			}

			facts, err := globalFacts(record, communityID, evidenceID)
			if err != nil {
				return nil, err
			}
			for _, fact := range facts {
				key := factKey{
					communityID: communityID,
					source:      fact.SourceEntity,
					relation:    fact.RelationType,
					target:      fact.TargetEntity,
				}
				factIndex, exists := factIndexes[key]
				if !exists {
					factIndex = len(results.Facts)
					factIndexes[key] = factIndex
					results.Facts = append(results.Facts, fact)
				}
				if !containsChunkID(results.Facts[factIndex].EvidenceChunkIDs, evidenceID) {
					results.Facts[factIndex].EvidenceChunkIDs = append(results.Facts[factIndex].EvidenceChunkIDs, evidenceID)
				}
			}
		}
		if err := result.Err(); err != nil {
			return nil, err
		}
		if len(results.Chunks) == 0 {
			return nil, domain.ErrGraphCommunityEvidenceUnavailable
		}
		sort.Slice(results.Chunks, func(i, j int) bool {
			if results.Chunks[i].Score == results.Chunks[j].Score {
				return results.Chunks[i].ID < results.Chunks[j].ID
			}
			return results.Chunks[i].Score > results.Chunks[j].Score
		})
		if len(results.Chunks) > limit {
			results.Chunks = results.Chunks[:limit]
		}
		sort.Slice(results.Facts, func(i, j int) bool {
			left, right := results.Facts[i], results.Facts[j]
			if left.CommunityID != right.CommunityID {
				return left.CommunityID < right.CommunityID
			}
			if left.SourceEntity != right.SourceEntity {
				return left.SourceEntity < right.SourceEntity
			}
			if left.RelationType != right.RelationType {
				return left.RelationType < right.RelationType
			}
			return left.TargetEntity < right.TargetEntity
		})
		return results, nil
	})
	closeErr := session.Close(ctx)
	if queryErr != nil {
		return domain.GraphSearchResults{}, fmt.Errorf("execute Neo4j global search: %w", queryErr)
	}
	if closeErr != nil {
		return domain.GraphSearchResults{}, fmt.Errorf("close Neo4j session: %w", closeErr)
	}
	results, ok := value.(domain.GraphSearchResults)
	if !ok {
		return domain.GraphSearchResults{}, fmt.Errorf("Neo4j global search returned unexpected result type %T", value)
	}
	return results, nil
}

func globalFacts(record *neo4j.Record, communityID, evidenceID string) ([]domain.GraphFact, error) {
	raw, found := record.Get("facts")
	if !found || raw == nil {
		return []domain.GraphFact{}, nil
	}
	values, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("Neo4j returned facts with unexpected type %T", raw)
	}
	facts := make([]domain.GraphFact, 0, len(values))
	for _, value := range values {
		if value == nil {
			continue
		}
		fields, ok := value.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("Neo4j returned a global fact with unexpected type %T", value)
		}
		source, sourceOK := fields["source_entity"].(string)
		relation, relationOK := fields["relation_type"].(string)
		target, targetOK := fields["target_entity"].(string)
		if !sourceOK || !relationOK || !targetOK ||
			strings.TrimSpace(source) == "" || strings.TrimSpace(relation) == "" || strings.TrimSpace(target) == "" {
			return nil, fmt.Errorf("Neo4j returned a global fact without valid source, relation, or target")
		}
		facts = append(facts, domain.GraphFact{
			SourceEntity:     source,
			RelationType:     relation,
			TargetEntity:     target,
			CommunityID:      communityID,
			EvidenceChunkIDs: []string{evidenceID},
		})
	}
	return facts, nil
}

func containsChunkID(ids []string, id string) bool {
	for _, existing := range ids {
		if existing == id {
			return true
		}
	}
	return false
}

func requiredString(record *neo4j.Record, key string) (string, error) {
	value, found := record.Get(key)
	text, ok := value.(string)
	if !found || !ok || strings.TrimSpace(text) == "" {
		return "", fmt.Errorf("Neo4j returned a fact without a valid %s", key)
	}
	return text, nil
}

func requiredInt(record *neo4j.Record, key string) (int, error) {
	value, found := record.Get(key)
	if !found {
		return 0, fmt.Errorf("Neo4j returned a fact without %s", key)
	}
	switch number := value.(type) {
	case int64:
		return int(number), nil
	case int:
		return number, nil
	default:
		return 0, fmt.Errorf("Neo4j returned %s with unexpected type %T", key, value)
	}
}

func requiredFloat(record *neo4j.Record, key string) (float64, error) {
	value, found := record.Get(key)
	if !found {
		return 0, fmt.Errorf("Neo4j returned a record without %s", key)
	}
	switch number := value.(type) {
	case float64:
		return number, nil
	case float32:
		return float64(number), nil
	case int64:
		return float64(number), nil
	case int:
		return float64(number), nil
	default:
		return 0, fmt.Errorf("Neo4j returned %s with unexpected type %T", key, value)
	}
}

func (n *Neo4j) Close(ctx context.Context) error {
	if err := n.driver.Close(ctx); err != nil {
		return fmt.Errorf("close Neo4j driver: %w", err)
	}
	return nil
}
