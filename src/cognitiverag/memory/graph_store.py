"""Hybrid Neo4j / Embedded NetworkX Knowledge Graph for temporal tracing & logical reasoning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx

from cognitiverag.config import CognitiveRAGConfig, GraphMode
from cognitiverag.models import ConceptNode, ConceptRelation, EpisodicMemoryRecord


class KnowledgeGraphStore:
    """Stores temporal Episode chains and Semantic Concept graphs in Neo4j or embedded NetworkX."""

    def __init__(self, config: CognitiveRAGConfig) -> None:
        self.config = config
        self._driver = None
        self._graph = nx.MultiDiGraph()
        self._graph_path = Path(config.graph_path) if config.graph_path else None

        if config.graph_mode == GraphMode.NEO4J:
            from neo4j import GraphDatabase

            self._driver = GraphDatabase.driver(
                config.neo4j_uri,
                auth=(config.neo4j_user, config.neo4j_password),
            )
        elif self._graph_path and self._graph_path.exists():
            self._load_embedded()

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()

    # ------------------------------------------------------------------
    # Concept & Relation Mutations
    # ------------------------------------------------------------------
    def upsert_concept(self, node: ConceptNode) -> None:
        if self._driver is not None:
            cypher = """
            MERGE (c:Concept {name: $name})
            ON CREATE SET c.definition = $definition, c.mention_count = $mention_count,
                          c.mastery_level = $mastery_level, c.source_docs = $source_docs,
                          c.last_seen = $last_seen
            ON MATCH SET  c.mention_count = c.mention_count + $mention_count,
                          c.mastery_level = CASE WHEN $mastery_level > c.mastery_level THEN $mastery_level ELSE c.mastery_level END,
                          c.last_seen = $last_seen
            """
            with self._driver.session() as session:
                session.run(cypher, **node.model_dump())
            return

        nid = f"concept:{node.name}"
        if self._graph.has_node(nid):
            existing = self._graph.nodes[nid]
            existing["mention_count"] = existing.get("mention_count", 0) + node.mention_count
            if node.definition and not existing.get("definition"):
                existing["definition"] = node.definition
            existing["mastery_level"] = min(1.0, max(existing.get("mastery_level", 0.5), node.mastery_level) + 0.05)
            docs = set(existing.get("source_docs", [])) | set(node.source_docs)
            existing["source_docs"] = sorted(docs)
            existing["last_seen"] = node.last_seen
        else:
            self._graph.add_node(
                nid,
                kind="Concept",
                name=node.name,
                definition=node.definition,
                source_docs=list(node.source_docs),
                mention_count=node.mention_count,
                mastery_level=node.mastery_level,
                last_seen=node.last_seen,
            )
        self._persist_embedded()

    def upsert_relation(self, rel: ConceptRelation) -> None:
        if self._driver is not None:
            rel_label = "".join(ch for ch in rel.relation.upper() if ch.isalnum() or ch == "_") or "RELATES_TO"
            cypher = f"""
            MERGE (a:Concept {{name: $source}})
            MERGE (b:Concept {{name: $target}})
            MERGE (a)-[r:{rel_label}]->(b)
            SET r.evidence = $evidence, r.weight = coalesce(r.weight, 0) + $weight
            """
            with self._driver.session() as session:
                session.run(
                    cypher,
                    source=rel.source,
                    target=rel.target,
                    evidence=rel.evidence,
                    weight=rel.weight,
                )
            return

        src_id = f"concept:{rel.source}"
        dst_id = f"concept:{rel.target}"
        if not self._graph.has_node(src_id):
            self.upsert_concept(ConceptNode(name=rel.source))
        if not self._graph.has_node(dst_id):
            self.upsert_concept(ConceptNode(name=rel.target))

        # Avoid duplicate identical relation edges
        for _, _, data in self._graph.out_edges(src_id, data=True):
            pass
        existing_edge_key = None
        if self._graph.has_edge(src_id, dst_id):
            for key, edata in self._graph.get_edge_data(src_id, dst_id).items():
                if edata.get("relation") == rel.relation:
                    existing_edge_key = key
                    break
        if existing_edge_key is not None:
            edata = self._graph[src_id][dst_id][existing_edge_key]
            edata["weight"] = float(edata.get("weight", 1.0)) + rel.weight
        else:
            self._graph.add_edge(
                src_id,
                dst_id,
                relation=rel.relation,
                evidence=rel.evidence,
                weight=rel.weight,
            )
        self._persist_embedded()

    # ------------------------------------------------------------------
    # Temporal Episodic Chain
    # ------------------------------------------------------------------
    def record_episode_node(
        self,
        episode: EpisodicMemoryRecord,
        previous_episode_id: Optional[str] = None,
    ) -> None:
        if self._driver is not None:
            with self._driver.session() as session:
                session.run(
                    """
                    MERGE (e:Episode {episode_id: $episode_id})
                    SET e.session_id = $session_id, e.sequence_num = $sequence_num,
                        e.question = $question, e.answer_summary = $answer_summary,
                        e.timestamp = $timestamp
                    """,
                    **episode.model_dump(),
                )
                if previous_episode_id:
                    session.run(
                        """
                        MATCH (p:Episode {episode_id: $prev_id}), (c:Episode {episode_id: $cur_id})
                        MERGE (p)-[:NEXT_EPISODE]->(c)
                        """,
                        prev_id=previous_episode_id,
                        cur_id=episode.episode_id,
                    )
                for cname in episode.concepts:
                    session.run(
                        """
                        MERGE (c:Concept {name: $cname})
                        WITH c
                        MATCH (e:Episode {episode_id: $eid})
                        MERGE (e)-[:STUDIED_CONCEPT]->(c)
                        """,
                        cname=cname,
                        eid=episode.episode_id,
                    )
            return

        eid = f"episode:{episode.episode_id}"
        self._graph.add_node(
            eid,
            kind="Episode",
            episode_id=episode.episode_id,
            session_id=episode.session_id,
            sequence_num=episode.sequence_num,
            question=episode.question,
            answer_summary=episode.answer_summary,
            timestamp=episode.timestamp,
        )
        if previous_episode_id:
            prev_nid = f"episode:{previous_episode_id}"
            if self._graph.has_node(prev_nid):
                self._graph.add_edge(prev_nid, eid, relation="NEXT_EPISODE", weight=1.0)
        for cname in episode.concepts:
            cid = f"concept:{cname}"
            if not self._graph.has_node(cid):
                self.upsert_concept(ConceptNode(name=cname))
            self._graph.add_edge(eid, cid, relation="STUDIED_CONCEPT", weight=1.0)
        self._persist_embedded()

    # ------------------------------------------------------------------
    # Multi-Hop Logical Reasoning & Temporal Queries
    # ------------------------------------------------------------------
    def get_reasoning_paths(self, seed_concepts: List[str], max_hops: int = 2, limit: int = 6) -> List[str]:
        """Traverse 1..max_hops concept relations to synthesize logical reasoning chains."""
        if not seed_concepts:
            return []

        if self._driver is not None:
            paths: List[str] = []
            with self._driver.session() as session:
                res = session.run(
                    """
                    MATCH (a:Concept)-[r]->(b:Concept)
                    WHERE a.name IN $seeds OR b.name IN $seeds
                    RETURN a.name AS src, type(r) AS rel, b.name AS dst
                    LIMIT $limit
                    """,
                    seeds=seed_concepts,
                    limit=limit,
                )
                for rec in res:
                    paths.append(f"{rec['src']} -[{rec['rel']}]-> {rec['dst']}")
            return paths

        found: List[str] = []
        seen = set()
        for cname in seed_concepts:
            start = f"concept:{cname}"
            if not self._graph.has_node(start):
                continue
            # 1-hop outgoing & incoming concept edges
            for _, nbr, edata in self._graph.out_edges(start, data=True):
                if self._graph.nodes[nbr].get("kind") != "Concept":
                    continue
                rel = edata.get("relation", "RELATES_TO")
                dst_name = self._graph.nodes[nbr]["name"]
                path_str = f"{cname} -[{rel}]-> {dst_name}"
                if path_str not in seen:
                    seen.add(path_str)
                    found.append(path_str)
                if max_hops >= 2:
                    for _, nbr2, edata2 in self._graph.out_edges(nbr, data=True):
                        if self._graph.nodes[nbr2].get("kind") != "Concept" or nbr2 == start:
                            continue
                        rel2 = edata2.get("relation", "RELATES_TO")
                        dst2 = self._graph.nodes[nbr2]["name"]
                        hop2 = f"{cname} -[{rel}]-> {dst_name} -[{rel2}]-> {dst2}"
                        if hop2 not in seen:
                            seen.add(hop2)
                            found.append(hop2)
                if len(found) >= limit:
                    return found[:limit]
        return found[:limit]

    def get_temporal_timeline(self, session_id: str) -> List[Dict[str, Any]]:
        """Return chronologically ordered learning episodes via [:NEXT_EPISODE] sequence."""
        if self._driver is not None:
            with self._driver.session() as session:
                res = session.run(
                    """
                    MATCH (e:Episode {session_id: $sid})
                    RETURN e.episode_id AS episode_id, e.sequence_num AS sequence_num,
                           e.question AS question, e.answer_summary AS answer_summary,
                           e.timestamp AS timestamp
                    ORDER BY e.sequence_num ASC
                    """,
                    sid=session_id,
                )
                return [dict(r) for r in res]

        episodes = [
            dict(data)
            for _, data in self._graph.nodes(data=True)
            if data.get("kind") == "Episode" and data.get("session_id") == session_id
        ]
        episodes.sort(key=lambda d: d.get("sequence_num", 0))
        return episodes

    def list_concepts(self, limit: int = 30) -> List[ConceptNode]:
        if self._driver is not None:
            with self._driver.session() as session:
                res = session.run(
                    """
                    MATCH (c:Concept)
                    RETURN c.name AS name, coalesce(c.definition, '') AS definition,
                           coalesce(c.source_docs, []) AS source_docs,
                           coalesce(c.mention_count, 1) AS mention_count,
                           coalesce(c.mastery_level, 0.5) AS mastery_level
                    ORDER BY c.mention_count DESC
                    LIMIT $limit
                    """,
                    limit=limit,
                )
                return [ConceptNode(**dict(r)) for r in res]

        nodes: List[ConceptNode] = []
        for _, data in self._graph.nodes(data=True):
            if data.get("kind") == "Concept":
                nodes.append(
                    ConceptNode(
                        name=data["name"],
                        definition=data.get("definition", ""),
                        source_docs=list(data.get("source_docs", [])),
                        mention_count=int(data.get("mention_count", 1)),
                        mastery_level=float(data.get("mastery_level", 0.5)),
                        last_seen=str(data.get("last_seen", "")),
                    )
                )
        nodes.sort(key=lambda c: (-c.mention_count, c.name))
        return nodes[:limit]

    def list_relations(self, limit: int = 40) -> List[ConceptRelation]:
        if self._driver is not None:
            with self._driver.session() as session:
                res = session.run(
                    """
                    MATCH (a:Concept)-[r]->(b:Concept)
                    RETURN a.name AS source, type(r) AS relation, b.name AS target,
                           coalesce(r.evidence, '') AS evidence, coalesce(r.weight, 1.0) AS weight
                    ORDER BY weight DESC
                    LIMIT $limit
                    """,
                    limit=limit,
                )
                return [ConceptRelation(**dict(r)) for r in res]

        rels: List[ConceptRelation] = []
        for u, v, data in self._graph.edges(data=True):
            if self._graph.nodes[u].get("kind") == "Concept" and self._graph.nodes[v].get("kind") == "Concept":
                rels.append(
                    ConceptRelation(
                        source=self._graph.nodes[u]["name"],
                        relation=data.get("relation", "RELATES_TO"),
                        target=self._graph.nodes[v]["name"],
                        evidence=data.get("evidence", ""),
                        weight=float(data.get("weight", 1.0)),
                    )
                )
        rels.sort(key=lambda r: -r.weight)
        return rels[:limit]

    def stats(self) -> Dict[str, Any]:
        return {
            "mode": "neo4j" if self._driver is not None else "embedded_networkx",
            "concepts": len(self.list_concepts(limit=500)),
            "relations": len(self.list_relations(limit=500)),
        }

    def _persist_embedded(self) -> None:
        if self._graph_path is None:
            return
        self._graph_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "nodes": [{"id": n, **d} for n, d in self._graph.nodes(data=True)],
            "edges": [{"u": u, "v": v, **d} for u, v, d in self._graph.edges(data=True)],
        }
        self._graph_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _load_embedded(self) -> None:
        if self._graph_path is None or not self._graph_path.exists():
            return
        data = json.loads(self._graph_path.read_text(encoding="utf-8"))
        for node in data.get("nodes", []):
            nid = node.pop("id")
            self._graph.add_node(nid, **node)
        for edge in data.get("edges", []):
            u = edge.pop("u")
            v = edge.pop("v")
            self._graph.add_edge(u, v, **edge)
