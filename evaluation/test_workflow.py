from unittest.mock import Mock,patch
from langchain_core.messages import AIMessage,HumanMessage,ToolMessage
import router
from evaluation import evaluate
from retrieval import ingest,demo
def test_evidence():
    decisions = [router.RouteDecision(next_agent=b, strategy="graph", query="test", reason="test")
                 for b in ["plan_consulting", "clarify"]]
    agent = Mock()
    agent.invoke.return_value = {"messages": [
        ToolMessage("old", name="search_knowledge", tool_call_id="1"),
        HumanMessage("test"),
        ToolMessage("new", name="compare_plans", tool_call_id="2"),
        AIMessage("answer")]}
    with patch.object(router, "router_model") as model, patch.object(router, "plan_agent", agent), patch.object(router, "retrieve", return_value="first"):
        model.invoke.side_effect = decisions
        state = router.graph.invoke({"question": "test", "thread_id": "test"})
        assert state["evidence"] == "first\n\nnew"
        state = router.graph.invoke({**state, "question": "?"})
        assert state["evidence"] == ""
    assert evaluate.find_missing_terms("a", ["a", "b"]) == ["b"]

if __name__ == "__main__":
    test_evidence()
    print("OK")
