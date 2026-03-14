import pytest
from rag_evaluation import evaluate

def test_technical_query():
    result = evaluate("What causes overfitting?")
    assert result["scores"]["faithfulness"] >= 7
    assert result["scores"]["relevance"] >= 7

def test_out_of_scope():
    result = evaluate("What's the weather today?")
    assert result["scores"]["relevance"] <= 5

if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
