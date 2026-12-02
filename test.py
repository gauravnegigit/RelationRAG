from neo4j import GraphDatabase
from config import NEO4J_URI, NEO4J_USERNAME, NEO4J_PASSWORD, NEO4J_DATABASE

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)

try:
    driver.verify_connectivity()
    with driver.session(database=NEO4J_DATABASE) as session:
        print(session.run("RETURN 'Neo4j Connected' AS message").single()["message"])
except Exception as e:
    print("Connection failed:", e)
finally:
    driver.close()