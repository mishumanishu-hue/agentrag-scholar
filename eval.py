"""Phase 3: run test questions and save results to results.csv."""
import csv
import time
from pipeline import full_app

QUESTIONS = [
    "What is a feature vector?",
    "What is the difference between classification and clustering?",
    "What is the formula for Bayes' theorem?",
    "What does the silhouette coefficient measure?",
    "What do epsilon and MinPts mean in DBSCAN?",
    "Compare K-means and K-medoids.",
    "Explain the steps of K-means and its limitations.",
    "What are the types of linkage in hierarchical clustering and how do they differ?",
    "What is the difference between LDA and QDA?",
    "How does the elbow method work and why can't WCSS alone choose k?",
    "What are outliers, how are they detected, and why shouldn't they always be deleted?",
    "Compare covariance and correlation.",
    "If P(D) = 0.10, P(+|D) = 0.90 and P(+|not D) = 0.20, what is P(D|+)?",
    "Classify X = (3, 4) using the nearest-neighbor rule with A = (2, 3) and B = (6, 7).",
    "If a(i) = 2 and b(i) = 5, what is the silhouette value?",
    "What is the architecture of a transformer model?",
    "Who invented the K-means algorithm?",
]

DELAY = 10  # seconds between questions (free API limits)


def run(q):
    for _ in range(2):
        try:
            return full_app.invoke({"question": q, "tries": 0, "feedback": ""})
        except Exception as e:
            print("  error:", e, "- waiting 30s")
            time.sleep(30)
    return None


rows = []
for i, q in enumerate(QUESTIONS, 1):
    print(f"[{i}/{len(QUESTIONS)}] {q}")
    out = run(q)
    if out:
        rows.append({
            "id": i,
            "question": q,
            "first_score": out.get("first_score", 0),
            "final_score": out.get("score", 0),
            "tries": out.get("tries", 0),
            "answer": out.get("answer", "").replace("\n", " "),
        })
        print(f"  first={rows[-1]['first_score']} final={rows[-1]['final_score']} tries={rows[-1]['tries']}")
    else:
        rows.append({"id": i, "question": q, "first_score": 0,
                     "final_score": 0, "tries": 0, "answer": "FAILED"})
    time.sleep(DELAY)

with open("results.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

n = len(rows)
print("\nAverage first-try score:", round(sum(r["first_score"] for r in rows) / n, 2))
print("Average final score:   ", round(sum(r["final_score"] for r in rows) / n, 2))
print("Saved to results.csv")