import os
import re
import time
import requests
import pandas as pd
from datetime import datetime
from neo4j import GraphDatabase

SERPAPI_KEY = os.getenv("SERPAPI_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://neo4j:7687")
NEO4J_AUTH = ("neo4j", "password123")

driver = GraphDatabase.driver(NEO4J_URI, auth=NEO4J_AUTH)

def parse_rating(val):
    if isinstance(val, (int, float)):
        return float(val)
    match = re.search(r"(\d+(\.\d+)?)", str(val))
    return float(match.group(1)) if match else 0.0

def parse_date_to_ts(date_str: str) -> int:
    """Extracts Unix timestamp from strings like 'Reviewed in India on 12 November 2026'."""
    try:
        m = re.search(r"(\d{1,2}\s+[A-Za-z]+\s+\d{4})", str(date_str))
        if m:
            return int(datetime.strptime(m.group(1), "%d %B %Y").timestamp())
    except Exception:
        pass
    return int(time.time())

def fetch_live_reviews_serpapi(asin: str, amazon_domain: str = "amazon.in") -> tuple[dict, pd.DataFrame]:
    if not SERPAPI_KEY:
        raise ValueError("SERPAPI_KEY environment variable is missing.")

    params = {
        "engine": "amazon_product",
        "asin": asin,
        "amazon_domain": amazon_domain,
        "api_key": SERPAPI_KEY,
    }
    resp = requests.get("https://serpapi.com/search", params=params, timeout=25)
    resp.raise_for_status()
    payload = resp.json()

    prod_info = payload.get("product_results", {})
    product_meta = {
        "asin": asin,
        "title": prod_info.get("title", f"Amazon Product {asin}"),
        "rating": parse_rating(prod_info.get("rating", 0)),
        "total_reviews": prod_info.get("reviews", 0),
        "link": prod_info.get("link", f"https://www.{amazon_domain}/dp/{asin}"),
    }

    # Extract reviews from SerpApi response
    raw_reviews = (
        payload.get("reviews_information", {}).get("authors_reviews", [])
        or payload.get("top_reviews", [])
    )

    records = []
    for i, r in enumerate(raw_reviews):
        author = r.get("author") or r.get("title") or f"anon_{i}"
        body = str(r.get("text") or r.get("body") or "")
        verified = 1 if ("verified" in str(r.get("badge", "")).lower() or r.get("verified_purchase") is True) else 0
        records.append({
            "user_id": re.sub(r"\W+", "_", author).strip("_")[:40] or f"user_{i}",
            "product_id": asin,
            "rating": parse_rating(r.get("rating", 5)),
            "verified": verified,
            "text_len": len(body),
            "timestamp": parse_date_to_ts(r.get("date", "")),
            "snippet": body[:160],
        })

    return product_meta, pd.DataFrame(records)

def ingest_live_to_neo4j(product_meta: dict, df: pd.DataFrame):
    if df.empty:
        return
    with driver.session() as session:
        session.run(
            """
            MERGE (p:Product {asin: $asin})
            SET p.title = $title, p.avg_rating = $rating, p.last_fetched = datetime()
            """,
            asin=product_meta["asin"],
            title=product_meta["title"],
            rating=product_meta["rating"],
        )
        for _, row in df.iterrows():
            session.run(
                """
                MERGE (u:User {user_id: $user_id})
                MERGE (p:Product {asin: $asin})
                MERGE (u)-[r:REVIEWED]->(p)
                SET r.rating = $rating,
                    r.verified = $verified,
                    r.text_len = $text_len,
                    r.timestamp = $timestamp
                """,
                user_id=row["user_id"],
                asin=row["product_id"],
                rating=float(row["rating"]),
                verified=int(row["verified"]),
                text_len=int(row["text_len"]),
                timestamp=int(row["timestamp"]),
            )