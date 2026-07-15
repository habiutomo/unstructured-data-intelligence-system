from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import spacy
from loguru import logger

from udis.core.config import settings
from udis.core.models import DataType, Entity, ProcessingResult, ProcessingStatus, TextAnalysis
from udis.core.utils import chunk_text, generate_id


class TextProcessor:
    def __init__(self) -> None:
        try:
            self.nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spacy model not found. Installing en_core_web_sm...")
            import subprocess
            subprocess.check_call(["python", "-m", "spacy", "download", "en_core_web_sm"])
            self.nlp = spacy.load("en_core_web_sm")

    async def process(self, file_path: Path) -> ProcessingResult:
        doc_id = generate_id("txt")
        logger.info(f"Processing text file: {file_path.name}")

        try:
            text_content = self._extract_text(file_path)
            text_analysis = self._analyze_text(text_content)
            entities = self._extract_entities(text_content)
            chunks = chunk_text(text_content)

            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.TEXT,
                status=ProcessingStatus.COMPLETED,
                text_content=text_content,
                text_analysis=text_analysis,
                entities=entities,
                chunks=chunks,
                metadata={
                    "file_path": str(file_path),
                    "file_size": file_path.stat().st_size,
                },
            )
        except Exception as e:
            logger.error(f"Error processing text file: {e}")
            return ProcessingResult(
                document_id=doc_id,
                filename=file_path.name,
                data_type=DataType.TEXT,
                status=ProcessingStatus.FAILED,
                error=str(e),
            )

    def process_string(self, text: str, filename: str = "input.txt") -> ProcessingResult:
        doc_id = generate_id("txt")
        text_analysis = self._analyze_text(text)
        entities = self._extract_entities(text)
        chunks = chunk_text(text)

        return ProcessingResult(
            document_id=doc_id,
            filename=filename,
            data_type=DataType.TEXT,
            status=ProcessingStatus.COMPLETED,
            text_content=text,
            text_analysis=text_analysis,
            entities=entities,
            chunks=chunks,
        )

    def _extract_text(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext in [".txt", ".md"]:
            return file_path.read_text(encoding="utf-8", errors="ignore")
        elif ext == ".csv":
            import pandas as pd
            df = pd.read_csv(file_path)
            return df.to_string(index=False)
        elif ext == ".json":
            import json
            data = json.loads(file_path.read_text(encoding="utf-8"))
            from udis.core.utils import extract_text_from_json
            return extract_text_from_json(data)
        elif ext == ".xml":
            from lxml import etree
            tree = etree.parse(str(file_path))
            return etree.tostring(tree, pretty_print=True, encoding="unicode")
        elif ext == ".html":
            from udis.core.utils import extract_text_from_html
            return extract_text_from_html(file_path.read_text(encoding="utf-8", errors="ignore"))
        else:
            return file_path.read_text(encoding="utf-8", errors="ignore")

    def _analyze_text(self, text: str) -> TextAnalysis:
        doc = self.nlp(text)

        words = [token.text for token in doc if not token.is_punct and not token.is_space]
        sentences = list(doc.sents)

        sentiment_words = {
            "positive": ["good", "great", "excellent", "amazing", "wonderful", "fantastic",
                        "love", "happy", "best", "beautiful", "perfect", "brilliant"],
            "negative": ["bad", "terrible", "awful", "horrible", "hate", "ugly", "worst",
                        "poor", "sad", "angry", "disappointing", "broken"],
        }

        word_counter = Counter(words)
        pos_count = sum(word_counter[w] for w in sentiment_words["positive"] if w in word_counter)
        neg_count = sum(word_counter[w] for w in sentiment_words["negative"] if w in word_counter)

        if pos_count > neg_count:
            sentiment = "positive"
            sentiment_score = min(1.0, pos_count / max(len(words), 1))
        elif neg_count > pos_count:
            sentiment = "negative"
            sentiment_score = -min(1.0, neg_count / max(len(words), 1))
        else:
            sentiment = "neutral"
            sentiment_score = 0.0

        keywords = self._extract_keywords(doc)
        summary = self._generate_summary(sentences)

        topics = []
        if any(w in text.lower() for w in ["ai", "artificial intelligence", "machine learning", "deep learning"]):
            topics.append("Artificial Intelligence")
        if any(w in text.lower() for w in ["finance", "financial", "money", "investment", "bank"]):
            topics.append("Finance")
        if any(w in text.lower() for w in ["health", "medical", "disease", "patient", "doctor"]):
            topics.append("Healthcare")
        if any(w in text.lower() for w in ["technology", "software", "computer", "programming"]):
            topics.append("Technology")

        return TextAnalysis(
            word_count=len(words),
            sentence_count=len(sentences),
            language=doc.lang_,
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            keywords=keywords[:10],
            summary=summary,
            topics=topics,
        )

    def _generate_summary(self, sentences: list, max_sentences: int = 3) -> str:
        if not sentences:
            return ""
        if len(sentences) <= max_sentences:
            return " ".join(sent.text for sent in sentences)
        return " ".join(sent.text for sent in sentences[:max_sentences])

    def _extract_keywords(self, doc: spacy.tokens.Doc) -> list[str]:
        keywords = []
        for token in doc:
            if (
                token.is_alpha
                and not token.is_stop
                and not token.is_punct
                and token.pos_ in ["NOUN", "PROPN", "ADJ"]
                and len(token.text) > 2
            ):
                keywords.append(token.lemma_.lower())
        keyword_counts = Counter(keywords)
        return [kw for kw, _ in keyword_counts.most_common(20)]

    def _extract_entities(self, text: str) -> list[Entity]:
        doc = self.nlp(text)
        entities = []
        seen = set()

        for ent in doc.ents:
            if ent.text not in seen:
                seen.add(ent.text)
                entities.append(
                    Entity(
                        text=ent.text,
                        label=ent.label_,
                        start=ent.start_char,
                        end=ent.end_char,
                        confidence=1.0,
                        metadata={"spacy_label": ent.label_},
                    )
                )
        return entities
