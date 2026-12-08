
from google_play_scraper import reviews, Sort
import pandas as pd
import os

def scrape_spotify_reviews():

    print("Scraping Spotify reviews...")

    result, continuation_token = reviews(
        'com.spotify.music',
        lang='en',
        country='us',
        sort=Sort.NEWEST,
        count=1500
    )

    df = pd.DataFrame(result)

    df = df[['content', 'score']]

    df.columns = ['review', 'rating']

    os.makedirs("data", exist_ok=True)

    df.to_csv("data/reviews.csv", index=False)

    print("Scraping completed!")
    print("Total reviews:", len(df))

    return df


if __name__ == "__main__":
    scrape_spotify_reviews()

