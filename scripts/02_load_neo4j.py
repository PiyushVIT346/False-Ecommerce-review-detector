from neo4j import GraphDatabase

driver = GraphDatabase.driver("bolt://localhost:7687", auth=("neo4j", "password123"))

queries = [
    "CREATE CONSTRAINT IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Product) REQUIRE p.asin IS UNIQUE",
    """
    LOAD CSV WITH HEADERS FROM 'file:///users.csv' AS row
    MERGE (u:User {user_id: row.user_id})
    SET u.u_idx = toInteger(row.u_idx),
        u.review_count = toInteger(row.review_count),
        u.avg_rating = toFloat(row.avg_rating),
        u.verified_ratio = toFloat(row.verified_ratio),
        u.is_suspicious = toInteger(row.is_suspicious)
    """,
    """
    LOAD CSV WITH HEADERS FROM 'file:///products.csv' AS row
    MERGE (p:Product {asin: row.product_id})
    SET p.p_idx = toInteger(row.p_idx),
        p.review_count = toInteger(row.prod_review_count),
        p.avg_rating = toFloat(row.prod_avg_rating)
    """,
    """
    LOAD CSV WITH HEADERS FROM 'file:///reviews.csv' AS row
    MATCH (u:User {user_id: row.user_id})
    MATCH (p:Product {asin: row.product_id})
    CREATE (u)-[:REVIEWED {
        rating: toFloat(row.rating),
        timestamp: toInteger(row.timestamp),
        verified: toInteger(row.verified),
        text_len: toInteger(row.text_len)
    }]->(p)
    """,
    "CALL gds.graph.drop('reviewGraph', false)",
    "CALL gds.graph.project('reviewGraph', ['User', 'Product'], {REVIEWED: {orientation: 'UNDIRECTED'}})",
    "CALL gds.louvain.write('reviewGraph', {writeProperty: 'community_id'})",
]

with driver.session() as session:
    for q in queries:
        session.run(q)

print("Neo4j ingestion & Louvain community detection complete!")