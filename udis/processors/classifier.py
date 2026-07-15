from __future__ import annotations

import re
from typing import Any

from loguru import logger

from udis.core.config import settings
from udis.core.models import ClassificationResult


class DocumentClassifier:
    CATEGORIES = {
        "academic": {
            "keywords": ["abstract", "methodology", "hypothesis", "conclusion", "references",
                        "citation", "journal", "research", "experiment", "findings"],
            "subcategories": ["paper", "thesis", "report", "review"],
        },
        "business": {
            "keywords": ["invoice", "receipt", "purchase", "order", "contract", "agreement",
                        "company", "business", "client", "customer", "payment"],
            "subcategories": ["invoice", "contract", "report", "memo", "proposal"],
        },
        "legal": {
            "keywords": ["court", "legal", "law", "statute", "regulation", "plaintiff",
                        "defendant", "jurisdiction", "clause", "amendment"],
            "subcategories": ["contract", "lawsuit", "compliance", "policy"],
        },
        "technical": {
            "keywords": ["specification", "technical", "system", "architecture", "database",
                        "api", "documentation", "manual", "guide", "installation"],
            "subcategories": ["documentation", "manual", "specification", "guide"],
        },
        "medical": {
            "keywords": ["patient", "diagnosis", "treatment", "symptom", "medical",
                        "clinical", "health", "disease", "therapy", "prescription"],
            "subcategories": ["report", "research", "record", "prescription"],
        },
        "financial": {
            "keywords": ["balance sheet", "income statement", "revenue", "profit",
                        "financial", "accounting", "budget", "forecast", "tax", "audit"],
            "subcategories": ["report", "statement", "audit", "forecast"],
        },
        "news": {
            "keywords": ["breaking", "exclusive", "reporter", "editorial", "headline",
                        "interview", "analysis", "opinion", "column", "press"],
            "subcategories": ["article", "editorial", "interview", "opinion"],
        },
        "resume": {
            "keywords": ["experience", "skills", "education", "qualification",
                        "employment", "career", "objective", "achievement", "reference"],
            "subcategories": ["cv", "cover_letter", "portfolio"],
        },
    }

    def __init__(self) -> None:
        self.llm_client = None

    async def classify_with_rules(self, text: str) -> ClassificationResult:
        text_lower = text.lower()
        scores: dict[str, float] = {}

        for category, info in self.CATEGORIES.items():
            score = sum(
                text_lower.count(kw) for kw in info["keywords"]
            )
            scores[category] = score

        if not scores or max(scores.values()) == 0:
            return ClassificationResult(
                category="unknown",
                confidence=0.0,
                labels=["unclassified"],
            )

        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        best_category = sorted_scores[0][0]
        best_score = sorted_scores[0][1]

        total = sum(scores.values()) or 1
        probs = {cat: score / total for cat, score in scores.items() if score > 0}

        return ClassificationResult(
            category=best_category,
            confidence=min(best_score / max(total, 1), 1.0),
            labels=[cat for cat, _ in sorted_scores if _ > 0],
            probabilities=probs,
        )

    async def classify_with_llm(self, text: str) -> ClassificationResult:
        try:
            from udis.llm.client import LLMClient

            if self.llm_client is None:
                self.llm_client = LLMClient()

            prompt = f"""Classify the following document into one of these categories:
{', '.join(self.CATEGORIES.keys())}

Provide:
1. The main category
2. A subcategory (if applicable)
3. A confidence score (0-1)
4. Alternative labels

Document text (first 2000 chars):
{text[:2000]}

Respond in JSON format:
{{
    "category": "...",
    "subcategory": "...",
    "confidence": 0.95,
    "labels": ["...", "..."]
}}"""

            response = await self.llm_client.generate(prompt)

            import json
            import re
            json_match = re.search(r'\{[^{}]*\}', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return ClassificationResult(**data)
        except Exception as e:
            logger.warning(f"LLM classification failed, using rules: {e}")

        return await self.classify_with_rules(text)

    async def classify(self, text: str, use_llm: bool = False) -> ClassificationResult:
        if use_llm:
            return await self.classify_with_llm(text)
        return await self.classify_with_rules(text)
