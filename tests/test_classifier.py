"""Tests for document classifier."""

import pytest

from udis.processors.classifier import DocumentClassifier
from udis.core.models import ClassificationResult


class TestDocumentClassifier:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.classifier = DocumentClassifier()

    @pytest.mark.asyncio
    async def test_classify_academic(self):
        text = (
            "This research paper presents our methodology and hypothesis. "
            "The experiment was conducted with references to prior findings. "
            "Our conclusion supports the original citation in the journal."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "academic"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_business(self):
        text = (
            "Invoice #12345 for payment of services rendered to the client. "
            "Please process the purchase order and issue a receipt. "
            "The contract agreement with the company is attached."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "business"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_legal(self):
        text = (
            "The court ruled that the plaintiff had standing under the statute. "
            "The regulation compliance requires jurisdiction review of the amendment. "
            "Legal counsel reviewed the clause in the lawsuit."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "legal"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_technical(self):
        text = (
            "This technical documentation provides the system architecture. "
            "The API specification includes the database guide and installation manual. "
            "Refer to the documentation for the installation steps."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "technical"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_medical(self):
        text = (
            "The patient diagnosis indicates a treatment plan for the symptom. "
            "Medical clinical health records show disease history. "
            "The doctor prescribed therapy for the prescription."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "medical"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_financial(self):
        text = (
            "The balance sheet shows revenue and profit for the income statement. "
            "Financial accounting reveals the budget forecast and tax audit. "
            "The financial report includes the budget forecast."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "financial"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_news(self):
        text = (
            "Breaking news from the exclusive report by the reporter. "
            "The editorial headline covers the interview analysis. "
            "This opinion column is from the press."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "news"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_resume(self):
        text = (
            "My experience includes skills in education and qualification. "
            "Employment history shows career achievements and objectives. "
            "I provide references from my portfolio."
        )
        result = await self.classifier.classify_with_rules(text)
        assert result.category == "resume"
        assert result.confidence > 0

    @pytest.mark.asyncio
    async def test_classify_unknown(self):
        text = "Just a random sentence with no relevant keywords."
        result = await self.classifier.classify_with_rules(text)
        assert result.confidence == 0.0
        assert result.category == "unknown"

    @pytest.mark.asyncio
    async def test_classify_default_rules(self):
        result = await self.classifier.classify("Payment invoice for the client.", use_llm=False)
        assert isinstance(result, ClassificationResult)

    def test_categories_defined(self):
        assert len(self.classifier.CATEGORIES) > 0
        for cat, info in self.classifier.CATEGORIES.items():
            assert "keywords" in info
            assert "subcategories" in info
            assert len(info["keywords"]) > 0
