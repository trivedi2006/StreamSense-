"""
Content-Based Movie Recommendation System -- Model Builder
==========================================================
Loads the TMDB 5000 dataset, preprocesses features, builds a cosine
similarity matrix, and saves artifacts (movies_list.pkl, similarity.pkl)
for the Streamlit app.
"""

import ast
import pickle

import nltk
import numpy as np
import pandas as pd
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -- Download NLTK data -------------------------------------------------------
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

# =============================================================================
#   STEP 1 -- DATA LOADING & MERGING
# =============================================================================

print("-" * 60)
print("STEP 1: Loading and merging datasets...")
print("-" * 60)

movies = pd.read_csv("tmdb_5000_movies.csv", engine="python", encoding="utf-8")
credits = pd.read_csv("tmdb_5000_credits.csv", engine="python", encoding="utf-8")

print(f"  Movies shape    : {movies.shape}")
print(f"  Movies columns  : {list(movies.columns)}")
print(f"  Credits shape   : {credits.shape}")
print(f"  Credits columns : {list(credits.columns)}")

# Merge on title
movies = movies.merge(credits, on="title")

print(f"  Merged shape : {movies.shape}")
print()

# Normalize the ID column to 'movie_id'
if "movie_id" not in movies.columns:
    # After merge, 'id' from movies.csv might become 'id_x' or stay 'id'
    for candidate in ["id", "id_x"]:
        if candidate in movies.columns:
            movies = movies.rename(columns={candidate: "movie_id"})
            break

if "movie_id" not in movies.columns:
    raise ValueError(f"Cannot find movie ID column! Available: {list(movies.columns)}")

# Check if poster_path exists; if not, create a placeholder
if "poster_path" not in movies.columns:
    movies["poster_path"] = ""

# Keep only the columns we need
movies = movies[["movie_id", "title", "overview", "genres", "keywords", "cast", "crew", "poster_path"]]

# Drop rows with missing overview
movies.dropna(subset=["overview"], inplace=True)
print(f"  Final working shape: {movies.shape}")

# =============================================================================
#   STEP 2 -- DATA PREPROCESSING
# =============================================================================

print("-" * 60)
print("STEP 2: Preprocessing features...")
print("-" * 60)


def parse_names(text):
    """Parse JSON-like string -> list of 'name' values."""
    try:
        return [item["name"] for item in ast.literal_eval(text)]
    except (ValueError, SyntaxError):
        return []


def parse_top3_cast(text):
    """Extract top 3 actor names from cast JSON."""
    try:
        return [item["name"] for item in ast.literal_eval(text)[:3]]
    except (ValueError, SyntaxError):
        return []


def parse_director(text):
    """Extract only the Director's name from crew JSON."""
    try:
        for member in ast.literal_eval(text):
            if member.get("job") == "Director":
                return [member["name"]]
    except (ValueError, SyntaxError):
        pass
    return []


# Apply parsing
movies["genres"] = movies["genres"].apply(parse_names)
movies["keywords"] = movies["keywords"].apply(parse_names)
movies["cast"] = movies["cast"].apply(parse_top3_cast)
movies["crew"] = movies["crew"].apply(parse_director)

# Remove spaces within names so "Sam Worthington" -> "SamWorthington"
def collapse_spaces(name_list):
    return [name.replace(" ", "").lower() for name in name_list]


movies["genres"] = movies["genres"].apply(collapse_spaces)
movies["keywords"] = movies["keywords"].apply(collapse_spaces)
movies["cast"] = movies["cast"].apply(collapse_spaces)
movies["crew"] = movies["crew"].apply(collapse_spaces)

# Convert overview to list of words
movies["overview"] = movies["overview"].apply(lambda x: x.split() if isinstance(x, str) else [])

print(f"  Sample genres   : {movies['genres'].iloc[0]}")
print(f"  Sample keywords : {movies['keywords'].iloc[0]}")
print(f"  Sample cast     : {movies['cast'].iloc[0]}")
print(f"  Sample crew     : {movies['crew'].iloc[0]}")
print()

# =============================================================================
#   STEP 3 -- FEATURE ENGINEERING (Tags Column)
# =============================================================================

print("-" * 60)
print("STEP 3: Creating 'tags' column with stemming...")
print("-" * 60)

movies["tags"] = (
    movies["overview"]
    + movies["genres"]
    + movies["keywords"]
    + movies["cast"]
    + movies["crew"]
)

# Join list into single string, lowercase
movies["tags"] = movies["tags"].apply(lambda x: " ".join(x).lower())

# Apply PorterStemmer
ps = PorterStemmer()


def stem_text(text):
    return " ".join([ps.stem(word) for word in text.split()])


movies["tags"] = movies["tags"].apply(stem_text)

print(f"  Tags sample (first 200 chars):")
print(f"    {movies['tags'].iloc[0][:200]}...")
print()

# Final dataframe: movie_id, title, tags, poster_path
final_df = movies[["movie_id", "title", "tags", "poster_path"]].reset_index(drop=True)

# =============================================================================
#   STEP 4 -- VECTORIZATION
# =============================================================================

print("-" * 60)
print("STEP 4: Vectorizing with CountVectorizer...")
print("-" * 60)

cv = CountVectorizer(max_features=5000, stop_words="english")
vectors = cv.fit_transform(final_df["tags"]).toarray()

print(f"  Feature matrix shape: {vectors.shape}")
print()

# =============================================================================
#   STEP 5 -- SIMILARITY CALCULATION
# =============================================================================

print("-" * 60)
print("STEP 5: Computing cosine similarity matrix...")
print("-" * 60)

similarity = cosine_similarity(vectors)

print(f"  Similarity matrix shape: {similarity.shape}")
print()

# =============================================================================
#   STEP 6 -- RECOMMENDATION FUNCTION (Test)
# =============================================================================

print("-" * 60)
print("STEP 6: Testing recommendation function...")
print("-" * 60)


def recommend(movie_title, n=10):
    """Return top-n similar movies for the given title."""
    idx = final_df[final_df["title"] == movie_title].index
    if len(idx) == 0:
        print(f"  Movie '{movie_title}' not found.")
        return []
    idx = idx[0]
    distances = sorted(
        list(enumerate(similarity[idx])), key=lambda x: x[1], reverse=True
    )
    results = []
    for i, score in distances[1 : n + 1]:
        results.append(
            {
                "title": final_df.iloc[i]["title"],
                "movie_id": final_df.iloc[i]["movie_id"],
                "score": round(score * 100, 1),
            }
        )
    return results


# Quick test
test_movie = "Inception"
print(f'\n  Recommendations for "{test_movie}":')
recs = recommend(test_movie)
for i, r in enumerate(recs, 1):
    print(f"    {i}. {r['title']}  ({r['score']}% match)")
print()

# =============================================================================
#   STEP 8 -- SAVE MODEL ARTIFACTS
# =============================================================================

print("-" * 60)
print("STEP 8: Saving model artifacts...")
print("-" * 60)

# Save movies list (movie_id, title, poster_path)
movies_list = final_df[["movie_id", "title", "poster_path"]]
with open("movies_list.pkl", "wb") as f:
    pickle.dump(movies_list, f)
print("  [OK] movies_list.pkl saved")

# Save similarity matrix
with open("similarity.pkl", "wb") as f:
    pickle.dump(similarity, f)
print("  [OK] similarity.pkl saved")

print()
print("=" * 60)
print("  ALL DONE! Run 'streamlit run app.py' to launch the app.")
print("=" * 60)
