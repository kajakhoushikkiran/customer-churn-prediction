
import sqlite3

conn = sqlite3.connect("data/churn.db")
cursor = conn.cursor()

queries = {
    "1. Total subscribers and churned subscribers": """
        SELECT
            COUNT(*) AS total_subscribers,
            SUM(churned) AS churned_subscribers
        FROM subscribers;
    """,

    "2. Churn count by city": """
        SELECT
            city,
            COUNT(*) AS total_subscribers,
            SUM(churned) AS churned_subscribers
        FROM subscribers
        GROUP BY city
        ORDER BY churned_subscribers DESC;
    """,

    "3. Churn count by plan": """
        SELECT
            plan_id,
            COUNT(*) AS total_subscribers,
            SUM(churned) AS churned_subscribers
        FROM subscribers
        GROUP BY plan_id
        ORDER BY churned_subscribers DESC;
    """,

    "4. Recharge status summary": """
        SELECT
            status,
            COUNT(*) AS recharge_count,
            SUM(amount_inr) AS total_amount
        FROM recharges
        GROUP BY LOWER(status);
    """
}

for title, query in queries.items():
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    cursor.execute(query)

    for row in cursor.fetchall():
        print(row)

conn.close()
