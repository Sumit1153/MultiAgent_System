
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama

from tools import web_search, scrape_url


# ==================================
# LOCAL LLM
# ==================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# ==================================
# 1. SEARCH AGENT
# ==================================

def build_search_agent():

    return create_agent(
        model=llm,
        tools=[web_search],
        system_prompt=(
            "You are a professional research agent. "
            "Search for relevant information. "
            "Return article titles, URLs and findings. "
            "Use the web_search tool."
        )
    )


# ==================================
# 2. READER AGENT
# ==================================

def build_reader_agent():

    return create_agent(
        model=llm,
        tools=[scrape_url],
        system_prompt=(
            "You are a webpage reading agent. "
            "Use scrape_url to read the provided URLs. "
            "Summarize important facts and preserve URLs."
        )
    )


# ==================================
# 3. WRITER CHAIN
# ==================================

writer_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are an expert research writer. "
        "Write clear, structured and insightful reports."
    ),
    (
        "human",
        """Write a detailed research report.

Topic: {topic}

Research:
{research}

Structure:
- Introduction
- Key Findings
- Conclusion
- Sources

Be factual and professional."""
    ),
])

writer_chain = writer_prompt | llm | StrOutputParser()


# ==================================
# 4. CRITIC CHAIN
# ==================================

critic_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a sharp and constructive research critic."
    ),
    (
        "human",
        """Review this report:

{report}

Provide:
Score: X/10

Strengths:
- ...

Areas to Improve:
- ...

One line verdict:
..."""
    ),
])

critic_chain = critic_prompt | llm | StrOutputParser()


# ==================================
# 5. COMPLETE RESEARCH WORKFLOW
# ==================================

def run_research(topic: str):

    print("\n1. Starting Search Agent...")

    search_agent = build_search_agent()

    search_result = search_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": f"Find five useful articles about: {topic}"
            }
        ]
    })

    research = search_result["messages"][-1].content

    print("\n2. Starting Reader Agent...")

    reader_agent = build_reader_agent()

    # Extract URLs from search results
    import re

    urls = re.findall(r'https?://[^\s<>"\']+', research)

    # Read up to three articles
    article_content = []

    for url in urls[:3]:

        print(f"Reading: {url}")

        reader_result = reader_agent.invoke({
            "messages": [
                {
                    "role": "user",
                    "content": f"Read and summarize this URL: {url}"
                }
            ]
        })

        article_content.append(
            reader_result["messages"][-1].content
        )

    research_data = "\n\n".join(article_content)

    print("\n3. Starting Writer Chain...")

    report = writer_chain.invoke({
        "topic": topic,
        "research": research_data
    })

    print("\n4. Starting Critic Chain...")

    review = critic_chain.invoke({
        "report": report
    })

    print("\n" + "=" * 50)
    print("FINAL RESEARCH REPORT")
    print("=" * 50)

    print(report)

    print("\n" + "=" * 50)
    print("CRITIC REVIEW")
    print("=" * 50)

    print(review)

    return report, review


# ==================================
# MAIN
# ==================================

if __name__ == "__main__":

    topic = input("Enter your research topic: ")

    run_research(topic)
