
import os
from unittest.mock import patch

import llm


# Mock responses in execution order:
# Fundamentalist, Newsdesk, Bull, Bear, Judge
mock_responses = [
    {
        "summary": "Strong financial performance.",
        "strengths": ["Revenue growth [R1]"],
        "risks": ["Debt exposure [R2]"],
        "growth_opportunities": ["Expansion [R3]"],
        "data_gaps": []
    },
    {
        "summary": "Recent company developments are mixed.",
        "positive_developments": ["New business expansion [R1]"],
        "negative_developments": [],
        "potential_impact": "Potential positive business impact.",
        "data_gaps": []
    },
    {
        "score": 80,
        "reasons": [
            "Positive analyst outlook.",
            "Strong available fundamentals."
        ]
    },
    {
        "score": 35,
        "reasons": [
            "Some short-term price weakness."
        ]
    },
    {
        "verdict": "BUY",
        "confidence": 7,
        "rationale": "Positive evidence outweighs the identified risks.",
        "key_catalyst": "Positive analyst outlook."
    }
]


# Sample stock evidence
evidence = {
    "symbol": "INFY",
    "name": "Infosys",
    "price": {"live": 1500},
    "technicals": {},
    "analyst": {},
    "news": {},
    "data_gaps": []
}


# Existing rule-based analysis
baseline = {
    "scores": {
        "Technician": {"score": 65},
        "Fundamentalist": {"score": 70},
        "Newsdesk": {"score": 60}
    },
    "verdict": {
        "verdict": "WATCH",
        "confidence": 5
    }
}


# Mock RAG evidence
rag_evidence = {
    "symbol": "INFY",
    "company": "Infosys",
    "retrieval_mode": "cache",
    "insufficient_evidence": False,
    "chunks": [
        {
            "text": (
                "Infosys reported strong demand for its "
                "digital transformation services."
            ),
            "metadata": {
                "symbol": "INFY",
                "company": "Infosys",
                "doc_name": "Annual Report 2025",
                "document_name": "Annual Report 2025",
                "section": "Business Overview",
                "publication_date": "2025-05-01",
                "source_url": "https://example.com/infosys-report",
                "source_tier": 3,
                "page": 25
            }
        }
    ]
}


# Test all five LLM agents with shared RAG evidence
with patch.dict(os.environ, {"LLM_PROVIDER": "openai"}):

    with patch(
        "llm._call_openai",
        side_effect=mock_responses
    ) as mocked_call:

        result = llm.analyze_debate(
            evidence,
            baseline,
            rag_evidence=rag_evidence
        )

        # Verify all five agents executed
        assert mocked_call.call_count == 5, (
            f"Expected 5 LLM calls, got {mocked_call.call_count}"
        )

        assert result is not None, "LLM analysis returned None"

        # Verify Fundamentalist
        assert (
            result["scores"]["Fundamentalist"]["summary"]
            == "Strong financial performance."
        )

        # Verify Newsdesk
        assert (
            result["scores"]["Newsdesk"]["summary"]
            == "Recent company developments are mixed."
        )

        # Verify Bull
        assert result["scores"]["Bull"]["score"] == 80

        # Verify Bear
        assert result["scores"]["Bear"]["score"] == 35

        # Verify Judge
        assert result["verdict"]["verdict"] == "BUY"
        assert result["verdict"]["confidence"] == 7

        # Verify original Technician score is preserved
        assert result["scores"]["Technician"]["score"] == 65

        # Verify RAG evidence reaches all five prompts
        prompts = [
            str(call.args[0])
            for call in mocked_call.call_args_list
        ]

        agent_names = [
            "Fundamentalist",
            "Newsdesk",
            "Bull",
            "Bear",
            "Judge"
        ]

        for index, prompt in enumerate(prompts):
            agent = agent_names[index]

            assert "Infosys" in prompt, (
                f"Company name missing from {agent} prompt"
            )

            assert "Annual Report 2025" in prompt, (
                f"Document name missing from {agent} prompt"
            )

            assert "R1" in prompt, (
                f"RAG evidence ID missing from {agent} prompt"
            )

            assert "digital transformation services" in prompt, (
                f"RAG evidence text missing from {agent} prompt"
            )

        print("SUCCESS: All five agents executed.")
        print(
            "Fundamentalist:",
            result["scores"]["Fundamentalist"]["summary"]
        )
        print(
            "Newsdesk:",
            result["scores"]["Newsdesk"]["summary"]
        )
        print("Bull score:", result["scores"]["Bull"]["score"])
        print("Bear score:", result["scores"]["Bear"]["score"])
        print("Judge verdict:", result["verdict"]["verdict"])
        print("Confidence:", result["verdict"]["confidence"])
        print("LLM calls:", mocked_call.call_count)
        print("SUCCESS: RAG evidence passed to all five agents.")
