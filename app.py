import pickle
import streamlit as st
import requests


movies = pickle.load(open('movie_list.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

st.set_page_config(page_title="Movie Recommender", layout="centered")
st.title("🎬 Movie Recommender System")
st.write("Content-based recommender using TF-IDF + Cosine Similarity")


import os
TMDB_API_KEY = st.secrets.get("TMDB_API_KEY", os.environ.get("TMDB_API_KEY", ""))


def fetch_poster(movie_id):
    try:
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={TMDB_API_KEY}&language=en-US"
        data = requests.get(url, timeout=5).json()
        poster_path = data.get('poster_path')
        if poster_path:
            return f"https://image.tmdb.org/t/p/w500/{poster_path}"
    except Exception:
        pass
    return "https://via.placeholder.com/500x750?text=No+Image"


def recommend(movie, alpha=0.85, top_n=5):
    matches = movies[movies['title'] == movie]
    if matches.empty:
        return [], []

    index = matches.index[0]
    sim_scores = similarity[index]
    hybrid_scores = (alpha * sim_scores) + \
                    ((1 - alpha) * movies['weighted_score_norm'].values)
    distances = sorted(list(enumerate(hybrid_scores)), reverse=True, key=lambda x: x[1])

    rec_titles = []
    rec_posters = []
    for i in distances[1:top_n + 1]:
        rec_titles.append(movies.iloc[i[0]].title)
        rec_posters.append(fetch_poster(movies.iloc[i[0]].movie_id))
    return rec_titles, rec_posters



movie_list = movies['title'].values
selected_movie = st.selectbox("Pick a movie you like:", movie_list)

if st.button("Recommend"):
    names, posters = recommend(selected_movie)

    if not names:
        st.error("Movie not found.")
    else:
        cols = st.columns(5)
        for col, name, poster in zip(cols, names, posters):
            with col:
                st.text(name)
                st.image(poster)
