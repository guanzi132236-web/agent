"""提供单 Agent 评估基线，命令行默认启动多专员工作流。"""
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from agents.support import model, search_knowledge, RULES

config = {"configurable": {"thread_id": "customer_support_rag"}}
agent = create_agent(model=model, tools=[search_knowledge], checkpointer=InMemorySaver(),
                     system_prompt=RULES + "明确问题后调用 search_knowledge，结合会话理解追问。")


def main():
    from router import main as run_chat
    run_chat()


if __name__ == "__main__":
    main()
