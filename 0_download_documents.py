import os
import requests

articles = [
    "Python (programming language)",
    "Artificial intelligence",
    "Machine learning",
    "Database",
    "Natural language processing"
]

os.makedirs("documents", exist_ok=True)

headers = {
    "User-Agent": "RAGLearningProject/1.0 (Python requests)"
}

for article in articles:
    url = "https://en.wikipedia.org/w/api.php"

    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": True,
        "titles": article,
        "format": "json",
        "formatversion": 2
    }

    try:
        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()

        data = response.json()
        page = data["query"]["pages"][0]

        content = page.get("extract", "")

        if not content:
            print(f"No content found: {article}")
            continue

        filename = article.lower().replace(" ", "_")
        filename = filename.replace("(", "").replace(")", "")

        with open(
            f"documents/{filename}.txt",
            "w",
            encoding="utf-8"
        ) as file:
            file.write(content)

        print(f"Downloaded: {article}")

    except requests.exceptions.RequestException as error:
        print(f"Failed to download {article}: {error}")

print("Download process completed!")
