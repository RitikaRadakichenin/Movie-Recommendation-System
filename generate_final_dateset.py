import pandas as pd

# Load raw files
movies = pd.read_csv('dataset/movies.csv')
ratings = pd.read_csv('dataset/ratings.csv')

# --- Step 1: Clean genres ---
movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)

# --- Step 2: Compute rating stats ---
ratings_summary = ratings.groupby('movieId').agg(
    vote_average=('rating', 'mean'),
    vote_count=('rating', 'count')
).reset_index()

# --- Step 3: Merge rating stats with movies ---
movies = movies.merge(ratings_summary, on='movieId', how='left')

# --- Step 4: Create basic tags column ---
movies['tags'] = movies['genres']

# --- Step 5: Drop missing titles or duplicates ---
movies = movies.dropna(subset=['title', 'tags'])
movies = movies.drop_duplicates(subset='title')

# --- Step 6: Save final dataset ---
movies.to_csv('dataset/final_dataset.csv', index=False)
print("✅ final_dataset.csv created successfully!")
