from icrawler.builtin import BingImageCrawler
import os

# -----------------------------
# 10 Cattle Breed Names
# -----------------------------
breeds = [
    "Gir cow",
    "Jersey cow",
    "Holstein Friesian cow",
    "Sahiwal cow",
    "Red Sindhi cow",
    "Tharparkar cow",
    "Kankrej cow",
    "Hariana cow",
    "Ongole cow",
    "Brown Swiss cow"
]

# -----------------------------
# Images per Breed
# -----------------------------
num_images = 50

# -----------------------------
# Dataset Folder
# -----------------------------
dataset_folder = "cattle_dataset"

if not os.path.exists(dataset_folder):
    os.makedirs(dataset_folder)

# -----------------------------
# Download Images Breed-wise
# -----------------------------
for breed in breeds:

    folder_name = breed.replace(" ", "_")
    breed_path = os.path.join(dataset_folder, folder_name)

    print("\n===================================")
    print(f"Downloading images for: {breed}")
    print("===================================")

    bing_crawler = BingImageCrawler(storage={"root_dir": breed_path})

    bing_crawler.crawl(
        keyword=breed,
        max_num=num_images
    )

print("\n✅ Image Download Completed Successfully!")
print("Saved inside folder:", dataset_folder)