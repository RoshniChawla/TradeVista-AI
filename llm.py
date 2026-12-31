
import json
import os
import re

import time

import requests
import logging

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")


def _extract_json(text):
    """Parse a JSON object from an LLM response."""
    if not isinstance(text, str):
        raise ValueError("LLM response was not text.")

    text = text.strip()

    # Remove optional Markdown code fences.
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    start = text.find("{")
    end = text.rfind("}")

    if start < 0 or end <= start:
        raise ValueError("No JSON object found in LLM response.")

    result = json.loads(text[start:end + 1])

    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")

    return result


def _call_anthropic(prompt):
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured.")

    model = os.getenv(
        "ANTHROPIC_MODEL",
        "claude-3-5-haiku-latest"
    )

    response = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": model,
            "max_tokens": 1800,
            "temperature": 0.2,
            "messages": [
                {"role": "user", "content": prompt}
            ],
        },
        timeout=60,
    )
    response.raise_for_status()

    data = response.json()
    text = "".join(
        block.get("text", "")
        for block in data.get("content", [])
        if block.get("type") == "text"
    )

    return _extract_json(text)


def _call_openai(prompt):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured.")

    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={
            "model": model,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a careful stock research analyst. "
                        "Use only supplied evidence. Never invent facts."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        },
        timeout=60,
    )
    response.raise_for_status()

    text = response.json()["choices"][0]["message"]["content"]
    return _extract_json(text)


def _call_gemini(prompt):
    """Send a prompt to the Gemini API and parse its JSON response."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    url = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{model}:generateContent"
    )

    
    max_retries = 2
    retryable_status_codes = {429, 500, 502, 503, 504}

    for attempt in range(max_retries + 1):
        try:
            response = requests.post(
                url,
                params={"key": api_key},
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [
                        {
                            "role": "user",
                            "parts": [{"text": prompt}]
                        }
                    ],
                    "generationConfig": {
                        "temperature": 0.2,
                        "responseMimeType": "application/json"
                    }
                },
                timeout=60,
            )

            if response.status_code in retryable_status_codes:
                if attempt < max_retries:
                    delay = 2 ** (attempt + 1)
                    logging.warning(
                        "Gemini temporary HTTP error %s. "
                        "Retrying in %s seconds (%s/%s).",
                        response.status_code,
                        delay,
                        attempt + 1,
                        max_retries
                    )
                    time.sleep(delay)
                    continue

            if not response.ok:
                raise RuntimeError(
                    f"Gemini API error {response.status_code}: "
                    f"{response.text[:1000]}"
                )

            break

        except requests.RequestException:
            if attempt >= max_retries:
                raise

            delay = 2 ** (attempt + 1)
            logging.warning(
                "Gemini network error. Retrying in %s seconds.",
                delay
            )
            time.sleep(delay)


    data = response.json()
    candidates = data.get("candidates", [])

    if not candidates:
        raise ValueError("Gemini returned no response candidates.")

    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(
        part.get("text", "")
        for part in parts
        if isinstance(part.get("text"), str)
    )

    if not text.strip():
        raise ValueError("Gemini returned an empty response.")

    return _extract_json(text)





def _format_rag_evidence(rag_evidence, max_chunks=8):
    """Format shared RAG evidence for the debate agents."""

    if not isinstance(rag_evidence, dict):
        return "No additional RAG evidence available."

    chunks = rag_evidence.get("chunks", [])

    if not isinstance(chunks, list) or not chunks:
        return "No relevant RAG evidence found."

    formatted = []

    for chunk in chunks:

        if not isinstance(chunk, dict):
            continue

        metadata = chunk.get("metadata", {})

        if not isinstance(metadata, dict):
            metadata = {}

        # Exclude untrusted sources.
        tier = metadata.get("source_tier", 1)

        if tier == 0:
            continue

        credibility = {
            3: "Official company/regulatory source",
            1: "Third-party source"
        }.get(tier, "Unclassified source")

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        formatted.append({
            "source_id": f"R{len(formatted) + 1}",
            "company": metadata.get("company"),
            "symbol": metadata.get("symbol"),
            "document": metadata.get("document_name"),
            "section": metadata.get("section"),
            "publication_date": metadata.get("publication_date"),
            "source_url": metadata.get("source_url"),
            "source_tier": tier,
            "source_credibility": credibility,
            "page": metadata.get("page"),
            "evidence": text[:2500]
        })

        if len(formatted) >= max_chunks:
            break

    if not formatted:
        return "No usable RAG evidence found."

    return json.dumps(
        formatted,
        ensure_ascii=False,
        allow_nan=False,
        indent=2
    )


def _build_fundamentalist_prompt(evidence, rag_context):
    """Build the Fundamentalist agent prompt."""

    return f"""
You are the FUNDAMENTALIST agent in a stock research platform.

Analyze the company's underlying business and financial fundamentals.

Focus on:
- Revenue and profit performance.
- Financial position and debt-related risks.
- Business segments and their performance.
- Growth opportunities and business strategy.
- Management commentary and company outlook.

Use the supplied stock data and RAG research evidence.
Prioritize official company reports and regulatory filings.
Clearly distinguish reported facts from third-party opinions.
Do not invent financial figures or assume missing data is positive.

STOCK EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, allow_nan=False)}

RAG RESEARCH EVIDENCE:
{rag_context}

Return JSON only:
{{
    "summary": "Concise fundamental analysis.",
    "strengths": ["Evidence-supported strength [R1]"],
    "risks": ["Evidence-supported risk [R2]"],
    "growth_opportunities": ["Evidence-supported opportunity [R3]"],
    "data_gaps": ["Important unavailable information"]
}}

Rules:
- Use only supplied evidence.
- Cite RAG sources using IDs such as [R1].
- Do not present third-party opinions as official company facts.
- Explicitly mention when information is unavailable.
"""


def _build_newsdesk_prompt(evidence, rag_context):
    """Build the Newsdesk agent prompt."""

    return f"""
You are the NEWSDESK agent in a stock research platform.

Analyze recent company developments and news that may affect the stock.

Focus on:
- Recent company announcements and filings.
- Business developments and strategic decisions.
- Regulatory developments.
- Positive and negative developments.
- Potential impact on the company's business and stock outlook.

Use the supplied stock news and RAG research evidence.
Prioritize official company announcements and exchange filings.
Do not treat old information as recent.
Do not invent events or assume an announcement has a positive impact.

STOCK EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, allow_nan=False)}

RAG RESEARCH EVIDENCE:
{rag_context}

Return JSON only:
{{
    "summary": "Concise news analysis.",
    "positive_developments": ["Evidence-supported development [R1]"],
    "negative_developments": ["Evidence-supported development [R2]"],
    "potential_impact": "Brief explanation of possible business impact.",
    "data_gaps": ["Important unavailable information"]
}}

Rules:
- Use only supplied evidence.
- Cite RAG sources using IDs such as [R1].
- Clearly distinguish confirmed announcements from third-party reporting.
- If recent news is unavailable, explicitly say so.
"""


def _build_bull_prompt(evidence, baseline, rag_context="No additional RAG evidence available."):
    """Create an independent prompt for the Bull agent."""

    return f"""
You are the BULL agent in a stock research debate.

Your job is to identify the strongest evidence-based reasons
why this stock may perform well.

Analyze:
- Positive price trends and technical indicators.
- Analyst consensus and target-price upside.
- Positive company news and potential catalysts.
- Business strengths, growth opportunities and financial performance.

Do not ignore risks, but focus on the positive case.
Do not invent facts or assume missing data is positive.

STOCK EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, allow_nan=False)}

RULE-BASED BASELINE:
{json.dumps(baseline, ensure_ascii=False, allow_nan=False)}

ADDITIONAL RAG RESEARCH EVIDENCE:
{rag_context}

Rules for RAG evidence:
- Use only relevant evidence.
- Cite supporting sources using their IDs, such as [R1].
- Do not treat third-party opinions as verified company facts.
- Give greater weight to official company filings and reports.
- Do not assume missing or outdated information is current.
- If evidence is insufficient, explicitly acknowledge it.

Return JSON only:
{{
    "score": 0,
    "reasons": ["reason 1 [R1]", "reason 2 [R2]"]
}}

Rules:
- Score must be an integer from 0 to 100.
- Give at most 4 concise reasons.
- Use only the supplied evidence.
- If positive evidence is insufficient, give a lower score.
"""




def _build_bear_prompt(evidence, baseline, rag_context="No additional RAG evidence available."):
    """Create an independent prompt for the Bear agent."""

    return f"""
You are the BEAR agent in a stock research debate.

Your job is to identify the strongest evidence-based reasons
why this stock may perform poorly or carry investment risks.

Analyze:
- Negative price movements and technical indicators.
- Negative analyst outlook or downside to target prices.
- Negative company news and possible risks.
- Financial weaknesses, business challenges and vulnerabilities.

Do not ignore positive evidence, but focus on the risk case.
Do not invent facts or assume missing data is negative.

STOCK EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, allow_nan=False)}

RULE-BASED BASELINE:
{json.dumps(baseline, ensure_ascii=False, allow_nan=False)}

ADDITIONAL RAG RESEARCH EVIDENCE:
{rag_context}

Rules for RAG evidence:
- Use only relevant evidence.
- Cite supporting sources using their IDs, such as [R1].
- Distinguish official disclosures from third-party opinions.
- Do not present outdated information as current.
- Do not interpret missing evidence as proof of a risk.
- If negative evidence is insufficient, acknowledge it.

Return JSON only:
{{
    "score": 0,
    "reasons": ["reason 1 [R1]", "reason 2 [R2]"]
}}

Rules:
- Score must be an integer from 0 to 100.
- Give at most 4 concise reasons.
- Use only the supplied evidence.
- If negative evidence is insufficient, give a lower score.
"""



def _build_judge_prompt(
    evidence,
    bull_analysis,
    bear_analysis,
    baseline,
    rag_context="No additional RAG evidence available."
):
    """Create a prompt for the Judge to evaluate both arguments."""

    return f"""
You are the JUDGE agent in a stock research debate.

You must evaluate the Bull and Bear arguments independently.
Do not automatically agree with either side.

STOCK EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, allow_nan=False)}

BULL ARGUMENT:
{json.dumps(bull_analysis, ensure_ascii=False, allow_nan=False)}

BEAR ARGUMENT:
{json.dumps(bear_analysis, ensure_ascii=False, allow_nan=False)}

RULE-BASED BASELINE:
{json.dumps(baseline, ensure_ascii=False, allow_nan=False)}

ADDITIONAL RAG RESEARCH EVIDENCE:
{rag_context}

Your evaluation must:
- Verify Bull and Bear claims against the supplied evidence.
- Check whether cited source IDs actually support the claims.
- Give more weight to official company filings and disclosures.
- Consider source dates and distinguish historical from current information.
- Identify unsupported claims and conflicting evidence.
- Avoid treating missing information as positive or negative evidence.
- Prefer WATCH when important evidence is unavailable or inconclusive.

Return JSON only:
{{
    "verdict": "WATCH",
    "confidence": 5,
    "rationale": "Brief explanation of the decision.",
    "key_catalyst": "Most important factor affecting the decision."
}}

Rules:
- Verdict must be BUY, WATCH, or AVOID.
- Confidence must be an integer from 1 to 10.
- BUY requires convincing positive evidence and acceptable risks.
- AVOID requires material negative evidence.
- WATCH means evidence is mixed or insufficient.
- Keep rationale to two short sentences.
- Never invent facts or financial information.
"""



def analyze_debate(evidence, rule_based_analysis, rag_evidence=None):
    """
    Run independent Bull and Bear agents, followed by the Judge.

    Returns the combined analysis or None if an LLM call fails.
    The caller then uses the rule-based fallback.
    """
    provider = os.getenv("LLM_PROVIDER", "none").strip().lower()

    if provider not in {"anthropic", "openai", "gemini"}:
        return None

    try:
        safe_evidence = {
            "symbol": evidence.get("symbol"),
            "name": evidence.get("name"),
            "cap_segment": evidence.get("cap_segment"),
            "sector": evidence.get("sector"),
            "price": evidence.get("price", {}),
            "range_52w": evidence.get("range_52w", {}),
            "technicals": evidence.get("technicals", {}),
            "analyst": evidence.get("analyst", {}),
            "news": evidence.get("news", {}),
            "data_gaps": evidence.get("data_gaps", []),
        }
        
                # Format shared RAG evidence for all debate agents.
        rag_context = _format_rag_evidence(rag_evidence)
        
        
        # 1. Fundamentalist analyzes company fundamentals.
        fundamentalist_prompt = _build_fundamentalist_prompt(
            safe_evidence,
            rag_context
        )

        if provider == "anthropic":
            fundamentalist_result = _call_anthropic(fundamentalist_prompt)
        elif provider == "openai":
            fundamentalist_result = _call_openai(fundamentalist_prompt)
        else:
            fundamentalist_result = _call_gemini(fundamentalist_prompt)

        if not isinstance(fundamentalist_result, dict):
            raise ValueError("Invalid Fundamentalist response.")

        # 2. Newsdesk analyzes company developments.
        newsdesk_prompt = _build_newsdesk_prompt(
            safe_evidence,
            rag_context
        )

        if provider == "anthropic":
            newsdesk_result = _call_anthropic(newsdesk_prompt)
        elif provider == "openai":
            newsdesk_result = _call_openai(newsdesk_prompt)
        else:
            newsdesk_result = _call_gemini(newsdesk_prompt)

        if not isinstance(newsdesk_result, dict):
            raise ValueError("Invalid Newsdesk response.")


        # 1. Bull agent independently builds the positive case.
        bull_prompt = _build_bull_prompt(
    safe_evidence,
    rule_based_analysis,
    rag_context
)

        if provider == "anthropic":
            bull_result = _call_anthropic(bull_prompt)
        elif provider == "openai":
             bull_result = _call_openai(bull_prompt)
        else:
            bull_result = _call_gemini(bull_prompt)

        # 2. Bear agent independently builds the risk case.
        
        bear_prompt = _build_bear_prompt(
    safe_evidence,
    rule_based_analysis,
    rag_context
)

        if provider == "anthropic":
            bear_result = _call_anthropic(bear_prompt)
        elif provider == "openai":
            bear_result = _call_openai(bear_prompt)
        else:
            bear_result = _call_gemini(bear_prompt)

        # Validate both agent responses.
        for role, agent in (
            ("Bull", bull_result),
            ("Bear", bear_result),
        ):
            if not isinstance(agent, dict):
                raise ValueError(f"Invalid {role} response.")

            score = agent.get("score")
            reasons = agent.get("reasons")

            if (
                not isinstance(score, int)
                or isinstance(score, bool)
                or not 0 <= score <= 100
            ):
                raise ValueError(f"Invalid {role} score.")

            if (
                not isinstance(reasons, list)
                or not all(
                    isinstance(reason, str) and reason.strip()
                    for reason in reasons
                )
            ):
                raise ValueError(f"Invalid {role} reasons.")

            agent["reasons"] = [
                reason.strip()[:250]
                for reason in reasons[:4]
            ]

        # 3. Judge evaluates both independent arguments.
        
        
        judge_prompt = _build_judge_prompt(
    safe_evidence,
    bull_result,
    bear_result,
    rule_based_analysis,
    rag_context
)

        if provider == "anthropic":
            judge_result = _call_anthropic(judge_prompt)
        elif provider == "openai":
            judge_result = _call_openai(judge_prompt)
        else:
            judge_result = _call_gemini(judge_prompt)

        if not isinstance(judge_result, dict):
            raise ValueError("Invalid Judge response.")

        verdict = judge_result

        if verdict.get("verdict") not in {"BUY", "WATCH", "AVOID"}:
            raise ValueError("Invalid Judge verdict.")

        confidence = verdict.get("confidence")

        if (
            not isinstance(confidence, int)
            or isinstance(confidence, bool)
            or not 1 <= confidence <= 10
        ):
            raise ValueError("Invalid Judge confidence.")

        rationale = verdict.get("rationale")
        key_catalyst = verdict.get("key_catalyst")

        if not isinstance(rationale, str) or not rationale.strip():
            raise ValueError("Missing Judge rationale.")

        if not isinstance(key_catalyst, str) or not key_catalyst.strip():
            raise ValueError("Missing Judge key catalyst.")

        verdict["rationale"] = rationale.strip()[:500]
        verdict["key_catalyst"] = key_catalyst.strip()[:300]

        bull_score = bull_result["score"]
        bear_score = bear_result["score"]

        # Check that the verdict agrees with the debate scores.
        if verdict["verdict"] == "BUY" and bull_score <= bear_score:
            raise ValueError("BUY verdict conflicts with debate scores.")

        if verdict["verdict"] == "AVOID" and bear_score <= bull_score:
            raise ValueError("AVOID verdict conflicts with debate scores.")

        # Merge the new agents with existing rule-based agents.
        merged_scores = dict(rule_based_analysis.get("scores", {}))

        merged_scores["Fundamentalist"] = fundamentalist_result
        merged_scores["Newsdesk"] = newsdesk_result
        merged_scores["Bull"] = bull_result
        merged_scores["Bear"] = bear_result

        # Preserve all other rule-based analysis information.
        final_analysis = dict(rule_based_analysis)
        final_analysis["scores"] = merged_scores

        verdict["bull_score"] = bull_score
        verdict["bear_score"] = bear_score
        verdict["net"] = bull_score - bear_score

        verdict["winner"] = (
            "Bull" if bull_score > bear_score
            else "Bear" if bear_score > bull_score
            else "Tie"
        )

        final_analysis["verdict"] = verdict

        return final_analysis

    except Exception as exc:
        logging.warning(
            "LLM debate failed (%s). Using rule-based fallback.",
            type(exc).__name__
        )
        return None
