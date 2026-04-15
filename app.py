from flask import Flask, render_template, request, jsonify
import pickle

app = Flask(__name__)

@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

# ── Load Model Artifacts ────────────────────────────────────────────────────
print("Loading models...")
try:
    with open("movies_list.pkl", "rb") as f:
        movies_df = pickle.load(f)
    with open("similarity.pkl", "rb") as f:
        similarity = pickle.load(f)
    movie_titles = movies_df["title"].values.tolist()
    print("Models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    movies_df = None
    similarity = None
    movie_titles = ["Inception", "The Dark Knight", "Interstellar"]

# ── Recommendation Engine ───────────────────────────────────────────────────
def get_recommendations(movie_title, n=5):
    """Return top-n similar movies with scores and poster URLs."""
    if movies_df is None or similarity is None:
        return []
        
    idx = movies_df[movies_df["title"] == movie_title].index
    if len(idx) == 0:
        return []
    idx = idx[0]
    distances = sorted(
        list(enumerate(similarity[idx])), key=lambda x: x[1], reverse=True
    )
    
    premium_placeholders = [
        "https://lh3.googleusercontent.com/aida-public/AB6AXuCjmDzg4a4YmgmaAxcGah2_OXOwJ00jWqN9SBd4lNqxaJHjvh7nYAxS9-ma8IdZ0e4OYA1S45E7MNCy7_K33WJskS3G7nxWEPP3bugPZs817Ecp49n4uTkVj-6AXgvqRKNHzXn90m1hY7lavqFSRwZOGPVQis7gBl2uCHwPrPRZipffYHpIfuojF36fZGli0WqtMD29Lhqq5w3I3ndL88XHF6_W0D-4wDgwMEiDf0IA-vDMwJWFG2qZY1FVNuZI0-NBAItdvY4K7j8",
        "https://lh3.googleusercontent.com/aida-public/AB6AXuDE6bxyyfqsK9xHwpGtpCiFXI8mwv_s42Od7amgpXmyoWyoJ9NDxBy9p3kGo1VUtgGJ2wkr_gMWqh4kSndGXVbTvp6irrR90iDE99Cq-RoZfxNrnyg_4IOzHqpfkg9-RtnnAZdhmlzHrGTmKZWx1gE61yz-0_miEtJ2S9rsnLxE10Ax-x57mqVCJNc74au5KH5DMM9ak2LT8X29jgJjHsaVzU8HDGAID4Wd-GLOH-N-FMOspyZHW3PYQFHUBbBEYfMCyGZa4eVdRos",
        "https://lh3.googleusercontent.com/aida-public/AB6AXuDKC5fOOqH-GMwjLq1Zq6riZVijXRu8jQMNifAm38wL55jXGwsK9erQnY-4B0rvBN6Ewad0Z_pb8HjFGBeYsZ9u0M4Nhwt52lxvb-x2t5cFm4a9aPOYMyetTW-gnZG83KRYznbYsN6IsKNrckbfwC1wnID4TZyGZjP9crQU9X3mAeF0iquYdEucSOmQKb7SogMerWgHDoJj2fTiKF-7LyczJKLgm6_qR7B2Hp6sqyIXQ6H9tZdMcFyltTg-vwM28dEp7pnj6hIWBLQ",
        "https://lh3.googleusercontent.com/aida-public/AB6AXuDMUnuCSCS2-G5Ca3uVgU1s5w9je2hwPbo27-BanO-dxHDpmZ1ppuJ0Mu3xRIFQabLLPGvXq9G4iJFybOrvwvTkvLF_MflZchFLZpXwbKaatjUbpqjPpYNMNLQXP71-zl97nlDzVMRbDzikhM0WaNZvyfBlcuhZm1dN0CUETdoQwFpcSIIi_MTulVT-1ng2rUjVE7XrldccS-MuhZsn4rAU7J6uMKWu8Pxi69eAkPKpJQRikop6K--dtR3WlxDH5aUEL10Aazb1W9c",
        "https://lh3.googleusercontent.com/aida-public/AB6AXuCKJ8fagPOw7AcBMESiNEcu8iTvmgyMwPzCDWs_5nVj8-tcMMzu3cXvi6bLamEkSwdkzyIfihXHhO0mYwhUNjBEN5tU4bHhxTpQN2684EYHeykDRKDz1aLxL12zscpdMVuYYBnq7Oi3M9wrWzPLWRt21jDP0bdQ7NDXNx0I4TWyPCWLDhFh9jvTMK63e7BdKQzbKsUBzIQOX5CAIg9bKt1BVq9jZVfy9k40YQZAB5hSjsxROB3RXsqX7W_yXA27-I24k9sjLieEUzU"
    ]
    
    results = []
    for count, (i, score) in enumerate(distances[1 : n + 1]):
        row = movies_df.iloc[i]
        poster_path = row.get("poster_path", "")
        if poster_path and str(poster_path) != "nan" and str(poster_path).strip() != "":
            poster_url = f"https://image.tmdb.org/t/p/w500{poster_path}"
        else:
            poster_url = premium_placeholders[count % len(premium_placeholders)]
        results.append(
            {
                "title": row["title"],
                "score": round(score * 100, 1),
                "poster": poster_url,
            }
        )
    return results

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/api/movies", methods=["GET"])
def get_movies():
    return jsonify(movie_titles)

@app.route("/api/recommend", methods=["POST"])
def recommend():
    data = request.get_json()
    if not data or "movie" not in data:
        return jsonify([])
    movie = data.get("movie")
    return jsonify(get_recommendations(movie))

if __name__ == "__main__":
    app.run(debug=True, port=8501)
