"""Publish a prepared graph with parameterized, idempotent Neo4j writes."""

from neo4j import GraphDatabase, ManagedTransaction
from neo4j.exceptions import DriverError, Neo4jError

from src.config import Settings, settings
from src.extract.relationships import RELATIONS
from src.graph.snapshot import OWNER, digest

NODE_LABELS = ("Paper", "Method", "Dataset", "Task")


def _publish(tx: ManagedTransaction, snapshot: dict, generation: str) -> None:
    papers = snapshot["nodes"]["Paper"]
    if not papers:
        raise ValueError("A graph snapshot needs at least one paper.")
    # Hold a write lock on the first corpus paper while replacing the project snapshot.
    tx.run(
        "MERGE (n:GraphRAGEntity:Paper {key: $key}) SET n.graph_snapshot = $generation",
        key=papers[0]["key"], generation=generation,
    ).consume()
    for label in NODE_LABELS:
        tx.run(
            f"""UNWIND $rows AS row
                MERGE (n:GraphRAGEntity:{label} {{key: row.key}})
                SET n += row, n.graph_owner = $owner, n.graph_snapshot = $generation""",
            rows=snapshot["nodes"][label], owner=OWNER, generation=generation,
        ).consume()
    for kind in RELATIONS:
        rows = [edge for edge in snapshot["relationships"] if edge["kind"] == kind]
        tx.run(
            f"""UNWIND $rows AS row
                MATCH (source:GraphRAGEntity {{key: row.source_key}})
                MATCH (target:GraphRAGEntity {{key: row.target_key}})
                MERGE (source)-[edge:{kind} {{relationship_id: row.relationship_id}}]->(target)
                SET edge.paper_id = row.paper_id, edge.chunk_id = row.chunk_id, edge.page = row.page,
                    edge.quote = row.quote, edge.pdf_url = row.pdf_url,
                    edge.graph_owner = $owner, edge.graph_snapshot = $generation""",
            rows=rows, owner=OWNER, generation=generation,
        ).consume()
    tx.run(
        """MATCH ()-[edge]->()
           WHERE edge.graph_owner = $owner AND edge.graph_snapshot <> $generation
           DELETE edge""",
        owner=OWNER, generation=generation,
    ).consume()
    tx.run(
        """MATCH (n:GraphRAGEntity)
           WHERE n.graph_owner = $owner AND n.graph_snapshot <> $generation
             AND NOT EXISTS { MATCH (n)--() }
           DELETE n""",
        owner=OWNER, generation=generation,
    ).consume()


def load_snapshot(snapshot: dict, config: Settings = settings) -> dict:
    password = config.NEO4J_PASSWORD.get_secret_value()
    if not password:
        raise ValueError("Set NEO4J_PASSWORD in .env before loading the graph.")
    try:
        with GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, password)) as driver:
            driver.verify_connectivity()
            with driver.session(database=config.NEO4J_DATABASE) as session:
                session.run(
                    """CREATE CONSTRAINT graphrag_entity_key IF NOT EXISTS
                       FOR (n:GraphRAGEntity) REQUIRE n.key IS UNIQUE"""
                ).consume()
                for kind in RELATIONS:
                    session.run(
                        f"""CREATE CONSTRAINT graphrag_{kind.lower()}_key IF NOT EXISTS
                            FOR ()-[edge:{kind}]-() REQUIRE edge.relationship_id IS UNIQUE"""
                    ).consume()
                session.execute_write(_publish, snapshot, digest(snapshot))
    except (DriverError, Neo4jError) as error:
        raise RuntimeError(f"Neo4j load failed ({type(error).__name__}). Check the server and local Neo4j configuration.") from error
    return {
        "nodes": {label: len(snapshot["nodes"][label]) for label in NODE_LABELS},
        "relationships": len(snapshot["relationships"]),
    }
