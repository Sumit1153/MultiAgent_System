from Agents import build_search_agent, build_reader_agent,writer_chain,critic_chain

def run_research_pipeline(topic : str)->dict:

    state={}

    #search agent
    print("\n"+" ="*50)
    print("step 1 - Search agent is working...")
    print("="*50)

    search_agent = build_search_agent()
    search_result = search_agent.invoke({
        "messages": [("user",f"Find recent, reliable and detailed information about: {topic}")]
    })
    state["search_result"] = search_result["messages"][-1].content

    print("\n search result",state["search_result"])

    #step 2 reader agent
     
    print("\n"+" ="*50)
    print("step 2 - Reader agent is working...")
    print("="*50)

    reader_agent = build_reader_agent()
    reader_result = reader_agent.invoke({
        "messages": [("user",
                      f"Based on the following search results about '{topic}',"
                      f"pick the most relevant URL and scrape it for deeper content.\n\n"
                      f"Search Result:\n{state['search_result'][:800]}"
                      )]
    
    })
    state['scrape_content'] = reader_result['messages'][-1].content

    print("\n scrape content",state['scrape_content'])
    #step3 writer chain
    print("\n"+" ="*50)
    print("step 3 - Writer chain is working...")
    print("="*50)

    research_combined = (
        f"Search result :\n {state['search_results']} \n\n"
        f"Detailed Scraped content : \n {state['scrape_content']}"
    )

    state["report"] = writer_chain.invoke({
        "topic": topic,
        "research": research_combined
    })

    print("\n Final Report\n", state["report"])

    #critic report
    print("\n"+" ="*50)
    print("step 4 - Critic chain is working...")
    print("="*50)

    critic_result = critic_chain.invoke({
        "report": state["report"]
    })
    print("\n Critic Result\n", state['feedback'])

    return state


if  __name__ == "__main__":
    topic = input("The impact of AI on modern education")
    run_research_pipeline(topic)
