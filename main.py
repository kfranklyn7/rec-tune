import kagglehub
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Download latest version
path = kagglehub.dataset_download("serkantysz/annas-archive-top-10k-spotify-songs-metadata-2025")



def main():
    print("Hello from rec-tune!")
    print("dataset downloaded")
    songs,artists,genres = import_data(path)
    print(songs.head())
    print(artists.head())
    print(genres.head())


def import_data(path : str) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    songs = pd.read_csv(path + "\\data\\songs.csv")
    artists = pd.read_csv(path + "\\data\\artists.csv")
    genres = pd.read_csv(path + "\\data\\genres.csv")
    return songs,artists,genres

if __name__ == "__main__":
    main()
