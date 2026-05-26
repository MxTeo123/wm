import os
os.environ.pop("SSLKEYLOGFILE", None)

import pandas as pd

# 1. Citim ratingurile
ratings_url = "https://files.grouplens.org/datasets/movielens/ml-100k/u.data"

column_names = ["user_id", "movie_id", "rating", "timestamp"]

ratings = pd.read_csv(
    ratings_url,
    sep="\t",
    names=column_names,
    usecols=["user_id", "movie_id", "rating"]
)

# 2. Citim informațiile despre filme
movies_url = "https://files.grouplens.org/datasets/movielens/ml-100k/u.item"

movies = pd.read_csv(
    movies_url,
    sep="|",
    encoding="latin-1",
    names=["movie_id", "title"],
    usecols=[0, 1]
)

# 3. Combinăm ratingurile cu titlurile filmelor
data = pd.merge(ratings, movies, on="movie_id")

# 4. Construim matricea user-film
movie_matrix = data.pivot_table(
    index="user_id",
    columns="title",
    values="rating"
)

# 5. Alegem filmul pentru care vrem recomandări
target_movie = "Star Wars (1977)"

# 6. Luăm ratingurile pentru filmul ales
target_ratings = movie_matrix[target_movie]

# 7. Calculăm similaritatea dintre filmul ales și toate celelalte filme
similar_movies = movie_matrix.corrwith(target_ratings)

# 8. Punem similaritățile într-un DataFrame
recommendations = pd.DataFrame({
    "similarity": similar_movies
})

# 9. Eliminăm filmele fără scor de similaritate
recommendations = recommendations.dropna()

# 10. Calculăm ratingul mediu și numărul de ratinguri pentru fiecare film
rating_stats = data.groupby("title")["rating"].agg(["mean", "count"])

# 11. Adăugăm ratingul mediu și numărul de ratinguri la recomandări
recommendations = recommendations.join(rating_stats)

# 12. Eliminăm filmele cu prea puține ratinguri
recommendations = recommendations[recommendations["count"] > 50]

# 13. Sortăm după similaritate
recommendations = recommendations.sort_values("similarity", ascending=False)

# 14. Afișăm primele recomandări
print(recommendations.head(10))