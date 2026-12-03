
from langchain.tools import tool
from ddgs import DDGS
import requests
from bs4 import BeautifulSoup


# WEB SEARCH TOOL

@tool
def web_search(query: str) -> str:
    """Search the web and return title, URL and snippet."""

    try:
        with DDGS() as ddgs:
            results = list(
                ddgs.text(query, max_results=5)
            )

        if not results:
            return "No search results found."

        output = []

        for r in results:
            output.append(
                f"Title: {r.get('title', 'N/A')}\n"
                f"URL: {r.get('href', 'N/A')}\n"
                f"Snippet: {r.get('body', 'N/A')}\n"
            )

        return "\n".join(output)

    except Exception as e:
        return f"Search Error: {e}"


# WEB SCRAPER TOOL

@tool
def scrape_url(url: str) -> str:
    """Scrape a URL and return its text content."""

    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15
        )

        response.raise_for_status()

        soup = BeautifulSoup(
            response.text,
            "html.parser"
        )

        for tag in soup(
            ["script", "style", "nav", "footer", "header"]
        ):
            tag.decompose()

        return soup.get_text(
            separator=" ",
            strip=True
        )[:15000]

    except Exception as e:
        return f"Scraping Error: {e}"


# TEST

'''if __name__ == "__main__":

    print("\nTesting Web Search...\n")

    result = web_search.invoke({
        "query": "Latest AI technology news"
    })

    print(result)'''

