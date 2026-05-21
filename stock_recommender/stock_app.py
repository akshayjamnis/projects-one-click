import numpy as np
import json
from pathlib import Path


# ── Stock Dataset ──────────────────────────────────────────────────────────────

STOCKS = {
    "RELIANCE":  {"sector": "Energy",      "pe_ratio": 28.5, "volatility": 0.32, "dividend": 0.4,  "market_cap": "large",  "growth": "moderate"},
    "TCS":       {"sector": "IT",          "pe_ratio": 30.2, "volatility": 0.22, "dividend": 1.8,  "market_cap": "large",  "growth": "stable"},
    "INFY":      {"sector": "IT",          "pe_ratio": 27.4, "volatility": 0.24, "dividend": 2.1,  "market_cap": "large",  "growth": "stable"},
    "HDFC":      {"sector": "Finance",     "pe_ratio": 19.8, "volatility": 0.28, "dividend": 1.2,  "market_cap": "large",  "growth": "moderate"},
    "ICICIBANK": {"sector": "Finance",     "pe_ratio": 17.5, "volatility": 0.30, "dividend": 0.8,  "market_cap": "large",  "growth": "high"},
    "WIPRO":     {"sector": "IT",          "pe_ratio": 22.1, "volatility": 0.26, "dividend": 1.5,  "market_cap": "large",  "growth": "stable"},
    "ZOMATO":    {"sector": "Consumer",    "pe_ratio": 85.0, "volatility": 0.65, "dividend": 0.0,  "market_cap": "mid",    "growth": "high"},
    "PAYTM":     {"sector": "Fintech",     "pe_ratio": -1.0, "volatility": 0.80, "dividend": 0.0,  "market_cap": "mid",    "growth": "high"},
    "ADANIGREEN": {"sector": "Energy",     "pe_ratio": 120.0,"volatility": 0.70, "dividend": 0.0,  "market_cap": "large",  "growth": "high"},
    "SUNPHARMA": {"sector": "Pharma",      "pe_ratio": 35.0, "volatility": 0.29, "dividend": 0.9,  "market_cap": "large",  "growth": "moderate"},
    "DRREDDY":   {"sector": "Pharma",      "pe_ratio": 22.5, "volatility": 0.27, "dividend": 0.5,  "market_cap": "large",  "growth": "moderate"},
    "BAJFINANCE": {"sector": "Finance",    "pe_ratio": 32.0, "volatility": 0.38, "dividend": 0.3,  "market_cap": "large",  "growth": "high"},
    "TATAPOWER":  {"sector": "Energy",     "pe_ratio": 40.0, "volatility": 0.45, "dividend": 0.5,  "market_cap": "mid",    "growth": "high"},
    "NESTLEIND":  {"sector": "Consumer",   "pe_ratio": 72.0, "volatility": 0.18, "dividend": 1.4,  "market_cap": "large",  "growth": "stable"},
    "ITC":        {"sector": "Consumer",   "pe_ratio": 28.0, "volatility": 0.20, "dividend": 3.5,  "market_cap": "large",  "growth": "stable"},
}

# Simulated user interaction history (1 = liked/bought, 0 = not interacted)
USER_HISTORY = {
    "user_conservative": ["TCS", "INFY", "NESTLEIND", "ITC", "HDFC"],
    "user_aggressive":   ["ZOMATO", "PAYTM", "ADANIGREEN", "BAJFINANCE", "TATAPOWER"],
    "user_balanced":     ["TCS", "HDFC", "SUNPHARMA", "RELIANCE", "ITC"],
}


# ── Feature Engineering ────────────────────────────────────────────────────────

def encode_features(stock_data: dict) -> np.ndarray:
    """Convert stock attributes into a feature vector."""
    sector_map = {"IT": 0, "Finance": 1, "Fintech": 2, "Energy": 3,
                  "Pharma": 4, "Consumer": 5}
    growth_map = {"stable": 0, "moderate": 1, "high": 2}
    cap_map    = {"small": 0, "mid": 1, "large": 2}

    pe = min(stock_data["pe_ratio"], 150) / 150       # normalize, cap outliers
    vol = stock_data["volatility"]
    div = stock_data["dividend"] / 4.0                # normalize by max dividend
    sec = sector_map.get(stock_data["sector"], 0) / 5
    grw = growth_map.get(stock_data["growth"], 0) / 2
    cap = cap_map.get(stock_data["market_cap"], 0) / 2

    return np.array([pe, vol, div, sec, grw, cap], dtype=np.float32)


def build_feature_matrix() -> tuple[np.ndarray, list]:
    names = list(STOCKS.keys())
    matrix = np.array([encode_features(STOCKS[n]) for n in names])
    print(f"[Features] {len(names)} stocks × {matrix.shape[1]} features")
    return matrix, names


# ── Content-Based Filtering ────────────────────────────────────────────────────

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denom) if denom > 0 else 0.0


def content_based_recommend(liked_stocks: list[str], feature_matrix: np.ndarray,
                              stock_names: list[str], top_k: int = 5) -> list[tuple]:
    """Recommend stocks similar to what user has liked — content-based."""
    liked_indices = [stock_names.index(s) for s in liked_stocks if s in stock_names]
    if not liked_indices:
        return []

    # User profile = mean of liked stock vectors
    user_profile = feature_matrix[liked_indices].mean(axis=0)

    scores = []
    for i, name in enumerate(stock_names):
        if name not in liked_stocks:
            sim = cosine_similarity(user_profile, feature_matrix[i])
            scores.append((name, sim))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


# ── Collaborative Filtering ────────────────────────────────────────────────────

def collaborative_recommend(target_user: str, all_users: dict[str, list],
                              stock_names: list[str], top_k: int = 5) -> list[tuple]:
    """Find similar users and recommend what they liked."""
    target_stocks = set(all_users[target_user])

    # Build binary interaction vectors
    def to_vector(stocks):
        return np.array([1 if s in stocks else 0 for s in stock_names], dtype=float)

    target_vec = to_vector(target_stocks)
    similarities = []

    for user, stocks in all_users.items():
        if user != target_user:
            vec = to_vector(stocks)
            sim = cosine_similarity(target_vec, vec)
            similarities.append((user, sim, set(stocks)))

    similarities.sort(key=lambda x: x[1], reverse=True)

    # Aggregate recommendations from most similar users
    rec_scores = {}
    for user, sim, stocks in similarities:
        for stock in stocks - target_stocks:
            rec_scores[stock] = rec_scores.get(stock, 0) + sim

    sorted_recs = sorted(rec_scores.items(), key=lambda x: x[1], reverse=True)
    return sorted_recs[:top_k]


# ── Hybrid Recommender ─────────────────────────────────────────────────────────

def hybrid_recommend(user_id: str, liked_stocks: list[str],
                      feature_matrix: np.ndarray, stock_names: list[str],
                      all_users: dict, alpha: float = 0.6) -> list[dict]:
    """
    Hybrid = alpha * content_score + (1-alpha) * collab_score
    alpha controls how much to weight content vs collaborative.
    """
    content = dict(content_based_recommend(liked_stocks, feature_matrix, stock_names, top_k=10))
    collab  = dict(collaborative_recommend(user_id, all_users, stock_names, top_k=10))

    all_stocks = set(content) | set(collab)
    hybrid_scores = {}
    for stock in all_stocks:
        c_score = content.get(stock, 0)
        u_score = collab.get(stock, 0)
        # Normalize collab scores to [0,1]
        max_collab = max(collab.values()) if collab else 1
        u_normalized = u_score / max_collab if max_collab > 0 else 0
        hybrid_scores[stock] = alpha * c_score + (1 - alpha) * u_normalized

    sorted_recs = sorted(hybrid_scores.items(), key=lambda x: x[1], reverse=True)

    results = []
    for name, score in sorted_recs[:5]:
        s = STOCKS[name]
        results.append({
            "stock": name,
            "score": round(score, 3),
            "sector": s["sector"],
            "volatility": s["volatility"],
            "pe_ratio": s["pe_ratio"],
            "growth": s["growth"],
            "dividend": s["dividend"],
        })
    return results


# ── Display ────────────────────────────────────────────────────────────────────

def print_recommendations(recs: list[dict], user_type: str):
    print(f"\n{'='*65}")
    print(f"  Recommendations for: {user_type}")
    print(f"{'='*65}")
    print(f"  {'Stock':<14} {'Score':<8} {'Sector':<12} {'PE':<8} {'Volatility':<12} {'Growth'}")
    print(f"  {'─'*60}")
    for r in recs:
        print(f"  {r['stock']:<14} {r['score']:<8} {r['sector']:<12} "
              f"{r['pe_ratio']:<8} {r['volatility']:<12} {r['growth']}")


# ── Pipeline Demo ──────────────────────────────────────────────────────────────

def run_demo():
    # Step 1: Build feature matrix
    print("\n[Step 1: Feature Engineering]")
    feature_matrix, stock_names = build_feature_matrix()
    print(f"  Features: PE ratio, volatility, dividend yield, sector, growth, market cap")

    # Step 2: Run for each user profile
    print("\n[Step 2: Running Hybrid Recommender]")

    for user_id, liked in USER_HISTORY.items():
        print(f"\n  User: {user_id} | Liked: {liked}")
        recs = hybrid_recommend(
            user_id=user_id,
            liked_stocks=liked,
            feature_matrix=feature_matrix,
            stock_names=stock_names,
            all_users=USER_HISTORY,
            alpha=0.6
        )
        print_recommendations(recs, user_id)

    # Step 3: Interactive
    print("\n" + "="*65)
    print("Interactive mode — enter your preferences")
    print("="*65)

    print("\nAvailable stocks:", ", ".join(STOCKS.keys()))
    user_input = input("\nEnter stocks you like (comma separated): ").strip()
    if user_input:
        liked = [s.strip().upper() for s in user_input.split(",") if s.strip().upper() in STOCKS]
        if liked:
            USER_HISTORY["custom_user"] = liked
            recs = hybrid_recommend(
                user_id="custom_user",
                liked_stocks=liked,
                feature_matrix=feature_matrix,
                stock_names=stock_names,
                all_users=USER_HISTORY,
                alpha=0.6
            )
            print_recommendations(recs, f"custom ({liked})")
        else:
            print("No valid stocks entered.")

    print("\n[Pipeline summary]")
    print("  1. Feature engineering: encode stock attributes as vectors")
    print("  2. Content-based: cosine similarity between user profile & stock vectors")
    print("  3. Collaborative: find similar users, surface what they liked")
    print("  4. Hybrid: weighted blend of both scores (alpha controls balance)")


if __name__ == "__main__":
    run_demo()
