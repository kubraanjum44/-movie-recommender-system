
import ast
import pickle
import pandas as pd
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# NLTK stemmer for improvement #1
import nltk
try:
    from nltk.stem.porter import PorterStemmer
except LookupError:
    nltk.download('punkt')
    from nltk.stem.porter import PorterStemmer

ps = PorterStemmer()

# 1. LOAD DATA

movies = pd.read_csv('tmdb_5000_movies.csv')
credits = pd.read_csv('tmdb_5000_credits.csv')

movies = movies.merge(credits, on='title')
movies = movies[['movie_id', 'title', 'overview', 'genres', 'keywords',
                  'cast', 'crew', 'vote_average', 'vote_count']]

movies.dropna(inplace=True)


# 2. CLEAN / PARSE JSON-LIKE COLUMNS 

def convert(text):
    return [i['name'] for i in ast.literal_eval(text)]


def convert_cast(text):
    L = []
    for idx, i in enumerate(ast.literal_eval(text)):
        if idx >= 3:
            break
        L.append(i['name'])
    return L


def fetch_director(text):
    return [i['name'] for i in ast.literal_eval(text) if i['job'] == 'Director']


def collapse(L):
    # remove spaces so "Sam Worthington" -> "SamWorthington"
    # (keeps multi-word names/keywords as single tokens)
    return [i.replace(" ", "") for i in L]


movies['genres'] = movies['genres'].apply(convert).apply(collapse)
movies['keywords'] = movies['keywords'].apply(convert).apply(collapse)
movies['cast'] = movies['cast'].apply(convert_cast).apply(collapse)
movies['crew'] = movies['crew'].apply(fetch_director).apply(collapse)
movies['overview'] = movies['overview'].apply(lambda x: x.split())

movies['tags'] = (movies['overview'] + movies['genres'] + movies['keywords']
                   + movies['cast'] + movies['crew'])

new = movies.drop(columns=['overview', 'genres', 'keywords', 'cast', 'crew'])
new['tags'] = new['tags'].apply(lambda x: " ".join(x))
new['tags'] = new['tags'].apply(lambda x: x.lower())



# 3. STEMMING  (improvement #1)

def stem(text):
    return " ".join(ps.stem(word) for word in text.split())


new['tags'] = new['tags'].apply(stem)

# 4. TF-IDF VECTORIZATION  (improvement #2, replaces CountVectorizer)

tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
vector = tfidf.fit_transform(new['tags']).toarray()

similarity = cosine_similarity(vector)

# 5. WEIGHTED RATING (IMDB formula) )
#    WR = (v/(v+m))*R + (m/(v+m))*C
#    v = vote_count, R = vote_average, m = min votes threshold, C = mean rating
#
C = new['vote_average'].mean()
m = new['vote_count'].quantile(0.60)  # only movies above the 60th percentile get a real boost


def weighted_rating(row, m=m, C=C):
    v = row['vote_count']
    R = row['vote_average']
    return (v / (v + m) * R) + (m / (v + m) * C)


new['weighted_score'] = new.apply(weighted_rating, axis=1)
# normalize 0-1 so it can be blended with cosine similarity (also 0-1)
new['weighted_score_norm'] = (
    (new['weighted_score'] - new['weighted_score'].min())
    / (new['weighted_score'].max() - new['weighted_score'].min())
)



# 6. RECOMMEND FUNCTION (hybrid: content similarity + quality)

def recommend(movie, alpha=0.85, top_n=5):
    """
    alpha: weight given to content similarity (0-1).
           (1-alpha) is the weight given to the movie's quality score.
           alpha=1.0 -> pure content-based (same as your original code)
    """
    matches = new[new['title'] == movie]
    if matches.empty:
        print(f"'{movie}' not found in dataset.")
        return

    index = matches.index[0]
    sim_scores = similarity[index]

    hybrid_scores = (alpha * sim_scores) + \
                    ((1 - alpha) * new['weighted_score_norm'].values)

    distances = sorted(list(enumerate(hybrid_scores)), reverse=True, key=lambda x: x[1])

    print(f"Because you watched '{movie}':")
    for i in distances[1:top_n + 1]:
        rec_title = new.iloc[i[0]].title
        rec_rating = new.iloc[i[0]].vote_average
        print(f"  - {rec_title}  (rating: {rec_rating})")



# 7. SIMPLE EVALUATION METRIC (Precision@K using genre overlap)

movies_raw = pd.read_csv('tmdb_5000_movies.csv')
movies_raw.dropna(subset=['genres'], inplace=True)
genre_lookup = {
    row['id']: set(g['name'] for g in ast.literal_eval(row['genres']))
    for _, row in movies_raw.iterrows()
}


def precision_at_k(movie, k=5, alpha=0.85):
    matches = new[new['title'] == movie]
    if matches.empty:
        print(f"'{movie}' not found in dataset.")
        return None

    index = matches.index[0]
    sim_scores = similarity[index]
    hybrid_scores = (alpha * sim_scores) + \
                    ((1 - alpha) * new['weighted_score_norm'].values)
    distances = sorted(list(enumerate(hybrid_scores)), reverse=True, key=lambda x: x[1])

    input_movie_id = new.iloc[index]['movie_id']
    input_genres = genre_lookup.get(input_movie_id, set())

    if not input_genres:
        print(f"No genre data for '{movie}', can't score.")
        return None

    hits = 0
    for i in distances[1:k + 1]:
        rec_movie_id = new.iloc[i[0]]['movie_id']
        rec_genres = genre_lookup.get(rec_movie_id, set())
        if input_genres & rec_genres:  # any overlap counts as a hit
            hits += 1

    precision = hits / k
    print(f"Precision@{k} for '{movie}': {precision:.2f}  ({hits}/{k} recommendations share a genre)")
    return precision


def evaluate_average_precision(sample_movies, k=5):
    """Run precision@k across a handful of movies and average the result."""
    scores = []
    for m in sample_movies:
        p = precision_at_k(m, k=k)
        if p is not None:
            scores.append(p)
    if scores:
        avg = sum(scores) / len(scores)
        print(f"\nAverage Precision@{k} across {len(scores)} movies: {avg:.2f}")
        return avg
    return None

pickle.dump(new, open('movie_list.pkl', 'wb'))
pickle.dump(similarity, open('similarity.pkl', 'wb'))
