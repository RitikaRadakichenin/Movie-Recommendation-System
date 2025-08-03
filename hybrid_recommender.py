import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches

# Step 1: Load raw data
movies = pd.read_csv('dataset/movies.csv')
ratings = pd.read_csv('dataset/ratings.csv')

# Step 2: Clean genres
movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)

# Step 3: Compute average rating and count per movie
ratings_summary = ratings.groupby('movieId').agg(
    vote_average=('rating', 'mean'),
    vote_count=('rating', 'count')
).reset_index()

# Step 4: Merge stats with movies
movies = movies.merge(ratings_summary, on='movieId', how='left')

# Step 5: Create basic tags column
movies['tags'] = movies['genres']

# Step 6: Drop rows with missing or duplicate titles
movies = movies.dropna(subset=['title', 'tags'])
movies = movies.drop_duplicates(subset='title')

# Step 7: Save final dataset
movies.to_csv('dataset/final_dataset.csv', index=False)
print("✅ final_dataset.csv created successfully!")

# Step 8: Load final dataset
df = pd.read_csv('dataset/final_dataset.csv')

# Step 9: Compute content-based similarity matrix
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(df['tags']).toarray()
similarity = cosine_similarity(vectors)

# Step 10: Normalize vote counts using weighted rating
C = df['vote_average'].mean()
m = df['vote_count'].quantile(0.70)

def weighted_rating(x, m=m, C=C):
    v = x['vote_count']
    R = x['vote_average']
    return (v / (v + m) * R) + (m / (m + v) * C)

df['score'] = df.apply(weighted_rating, axis=1)

# Step 11: Define fuzzy title matcher
def get_closest_title(input_title):
    titles = df['title'].tolist()
    matches = get_close_matches(input_title, titles, n=1, cutoff=0.6)
    if matches:
        return matches[0]
    return None

# Step 12: Define hybrid recommender function
def hybrid_recommend(title, top_n=10):
    index = df[df['title'] == title].index
    if len(index) == 0:
        return pd.DataFrame()
    index = index[0]
    
    distances = similarity[index]
    movie_scores = list(enumerate(distances))
    movie_scores = sorted(movie_scores, key=lambda x: x[1], reverse=True)
    
    # Skip first (self), get top N
    top_indices = [i for i, score in movie_scores[1:top_n+1]]
    results = df.iloc[top_indices][['title', 'vote_average', 'score']]
    return results

# Step 13: Start interactive CLI
if __name__ == "__main__":
    print("\n🔍 Sample movie titles:")
    print(df['title'].sample(10).to_list())

    movie_name = input("\n🎬 Enter a movie title: ")
    matched_title = get_closest_title(movie_name)

    if not matched_title:
        print("❌ Movie not found. Try again with a correct or close title.")
    else:
        print(f"\n✅ Showing recommendations for: {matched_title}")
        recommendations = hybrid_recommend(matched_title)
        if len(recommendations):
            for i, row in recommendations.iterrows():
                print(f"{row['title']} — Rating: {row['vote_average']:.2f} | Score: {row['score']:.2f}")
        else:
            print("⚠️ No recommendations found.")
