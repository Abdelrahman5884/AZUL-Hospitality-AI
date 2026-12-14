from app.rag.embeddings import EmbeddingModel
from app.rag.qdrant import QdrantManager
from app.rag.bm25 import BM25Index
from app.rag.reranker import BGE_Reranker


_ARABIC_TRANSLATION_MAP = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ة": "ه",
    "ى": "ي",
    "ؤ": "و",
    "ئ": "ي",
})

# Zero-token bilingual query expansion so Egyptian Arabic / Franco queries
# reliably retrieve English hotel Knowledge Base entries in both dense & BM25 search.
_HOSPITALITY_SYNONYMS: list[tuple[tuple[str, ...], str]] = [
    (
        ("لوكيشن", "موقع", "فين", "مكان", "عنوان", "خريطه", "طريق", "اوصل", "وصل", "الفيوم", "وادي", "location", "map", "maps", "where", "address", "directions", "reach"),
        "location address google maps link wadi el rayan desert reach camp directions",
    ),
    (
        ("سعر", "اسعار", "بكام", "كام", "تكلفه", "فلوس", "تمن", "ثمن", "ميزانيه", "price", "prices", "rate", "rates", "cost", "charge", "how much"),
        "price rates cost included room tent day use restaurant menu currency EGP USD",
    ),
    (
        ("غرف", "غرفه", "اوض", "اوضه", "خيم", "خيمه", "اقامه", "شاليه", "دوم", "مبيت", "نوم", "سراير", "سرير", "متاح", "متاحه", "فاضي", "فاضيه", "افيلابل", "محجوز", "دلوقتي", "room", "rooms", "tent", "tents", "dome", "chalet", "accommodation", "available", "availability", "vacant"),
        "room types rooms tents domes private toilet capacity description amenities included",
    ),
    (
        ("اكل", "فطار", "غدا", "عشا", "عشاء", "مطعم", "منيو", "طعام", "وجبه", "وجبات", "نباتي", "حلويات", "حلو", "شوي", "مطبخ", "food", "breakfast", "lunch", "dinner", "menu", "restaurant", "meal"),
        "food dining breakfast lunch dinner restaurant menu vegetarian desserts bring own food",
    ),
    (
        ("انشطه", "نشاط", "سفاري", "تزحلق", "العاب", "ترفيه", "بحيره", "شلال", "بيتش", "باجي", "خيل", "هايكنج", "نار", "سمر", "activities", "safari", "entertainment", "sandboarding"),
        "activities entertainment safari trips sandboarding hiking beach buggy horseback riding board games",
    ),
    (
        ("داي يوز", "داي", "يوم واحد", "قضاء يوم", "day use", "dayuse"),
        "day use breakfast dinner free activities ticket",
    ),
    (
        ("تشيك", "دخول", "وصول", "مغادره", "خروج", "ساعه كام", "امتي", "ميعاد", "مواعيد", "اقعد بعد", "check in", "check out", "checkin", "checkout"),
        "check-in check-out time stay after checking out",
    ),
    (
        ("دفع", "انستاباي", "تحويل", "كاش", "فيزا", "بنك", "عمله", "دولار", "جنيه", "payment", "pay", "instapay", "currency"),
        "payment bank transfer instapay currency EGP USD",
    ),
    (
        ("الغاء", "الغي", "كنسل", "استرداد", "cancel", "cancellation", "refund"),
        "cancellation policy fees",
    ),
    (
        ("مواصلات", "عربيه", "سياره", "سواقه", "ميكروباص", "باص", "اتوبيس", "نقل", "transport", "transportation", "car", "bus"),
        "transportation reach camp sedan suv 4x4 microbus bus",
    ),
    (
        ("اطفال", "طفل", "ولاد", "عيله", "عائله", "حيوان", "حيوانات", "كلب", "قطه", "كحول", "خمره", "تدخين", "سجاير", "children", "kids", "pets", "alcohol", "smoking"),
        "children kids friendly pets allowed alcohol smoking policy",
    ),
    (
        ("كهربا", "كهرباء", "شحن", "نت", "واي فاي", "شبكه", "موبايل", "برد", "سقعه", "بطانيه", "حمام", "دش", "ملايات", "تواليت", "electricity", "network", "wifi", "cold", "shower", "toilet", "blanket"),
        "electricity mobile network tents cold blankets shower toilet bedsheets",
    ),
    (
        ("تليفون", "رقم", "تواصل", "انستا", "انستجرام", "ايميل", "ويبسايت", "فروع", "فرع", "phone", "email", "instagram", "website", "contact", "branch"),
        "phone number email instagram website branches contact",
    ),
]


def expand_query_for_retrieval(query: str) -> str:
    """Append matching English hospitality terms for Arabic/Franco queries."""
    raw = (query or "").strip()
    if not raw:
        return ""
    normalized = raw.lower().translate(_ARABIC_TRANSLATION_MAP)
    extras: list[str] = []
    for keywords, expansion in _HOSPITALITY_SYNONYMS:
        if any(kw in normalized for kw in keywords):
            extras.append(expansion)
    if not extras:
        return raw
    return f"{raw}\n{' '.join(extras)}"


class Retriever:
    def __init__(
        self,
        qdrant: QdrantManager,
        embedding_model: EmbeddingModel,
        reranker: BGE_Reranker | None = None,
        use_reranker: bool = True,
    ):
        self.qdrant = qdrant
        self.embedding_model = embedding_model
        self.use_reranker = use_reranker

        # BM25 indexes are cached per hotel and explicitly invalidated whenever
        # KnowledgeBaseService changes that hotel's knowledge.
        self.bm25_indexes: dict[str, BM25Index] = {}
        # Fast in-memory KB documents loaded directly from Laravel JSON (0ms cold-start,
        # zero OpenAI Embedding calls on every chat request!).
        self.fast_documents: dict[str, list[dict]] = {}
        self._compact_kb_cache: dict[str, str] = {}

        if reranker is not None:
            self.reranker = reranker
        elif use_reranker:
            self.reranker = BGE_Reranker()
        else:
            self.reranker = None

    @staticmethod
    def _build_compact_kb_text(docs: list[dict]) -> str:
        lines: list[str] = []
        for d in docs:
            kid = d.get("knowledge_id")
            q = " ".join(str(d.get("question") or "").split())
            a = " ".join(str(d.get("answer") or "").split())
            if kid is not None and (q or a):
                lines.append(f"[ID={kid}] {q} => {a}")
        return "\n".join(lines)

    def get_full_fast_documents(self, hotel_slug: str, max_entries: int = 80) -> tuple[list[dict], str] | None:
        """Return (all_docs, cached_compact_text) if hotel fits in prompt-cached full-KB mode."""
        docs = self.fast_documents.get(hotel_slug)
        if not docs or len(docs) > max_entries:
            return None
        compact = self._compact_kb_cache.get(hotel_slug)
        if compact is None:
            compact = self._build_compact_kb_text(docs)
            self._compact_kb_cache[hotel_slug] = compact
        return docs, compact

    def load_fast_documents(self, grouped_docs: dict[str, list[dict]]) -> int:
        """Load hotel KB documents into in-memory BM25 indexes (zero embedding API latency)."""
        total = 0
        for hotel_slug, docs in grouped_docs.items():
            clean_docs = [dict(d) for d in docs if d.get("knowledge_id") is not None]
            self.fast_documents[hotel_slug] = clean_docs
            self._compact_kb_cache[hotel_slug] = self._build_compact_kb_text(clean_docs)
            index = BM25Index()
            index.build(clean_docs)
            self.bm25_indexes[hotel_slug] = index
            total += len(clean_docs)
        return total

    def upsert_fast_document(self, hotel_slug: str, doc: dict) -> None:
        docs = [
            d for d in self.fast_documents.get(hotel_slug, [])
            if d.get("knowledge_id") != doc.get("knowledge_id")
        ]
        if doc.get("status", "approved") in {"approved", "active"}:
            docs.append(dict(doc))
        self.fast_documents[hotel_slug] = docs
        self._compact_kb_cache[hotel_slug] = self._build_compact_kb_text(docs)
        index = BM25Index()
        index.build(docs)
        self.bm25_indexes[hotel_slug] = index

    def delete_fast_document(self, hotel_slug: str, knowledge_id: int) -> None:
        if hotel_slug not in self.fast_documents:
            return
        docs = [
            d for d in self.fast_documents[hotel_slug]
            if d.get("knowledge_id") != knowledge_id
        ]
        self.fast_documents[hotel_slug] = docs
        self._compact_kb_cache[hotel_slug] = self._build_compact_kb_text(docs)
        index = BM25Index()
        index.build(docs)
        self.bm25_indexes[hotel_slug] = index

    def retrieve(
        self,
        query: str,
        hotel_slug: str,
        top_k: int = 3,
    ) -> list[dict]:
        if not query.strip() or top_k <= 0:
            return []

        expanded_query = expand_query_for_retrieval(query)

        # =========================================================
        # 0. ULTRA-FAST IN-MEMORY BILINGUAL BM25 PATH (~2ms, 0 API calls!)
        # When running with API embeddings (no local GPU reranker), skip the
        # ~800ms OpenAI Embedding HTTP round-trip whenever bilingual BM25 finds hits.
        # =========================================================
        if self.reranker is None and hotel_slug in self.fast_documents:
            bm25_index = self._get_bm25_index(hotel_slug)
            fast_hits = bm25_index.search(query=expanded_query, top_k=top_k)
            if fast_hits:
                for doc in fast_hits:
                    doc["score"] = float(doc.get("bm25_score", 0.0))
                return fast_hits

        # =========================================================
        # 1. DENSE RETRIEVAL
        # =========================================================
        query_vector = self.embedding_model.embed_query(expanded_query)
        dense_results = self.qdrant.search(
            query_vector=query_vector,
            hotel_slug=hotel_slug,
            top_k=max(12, top_k),
        )

        dense_documents = []
        for result in dense_results:
            payload = result.payload or {}
            knowledge_id = payload.get("knowledge_id")
            if knowledge_id is None:
                # A dense hit without an identity cannot be safely fused with
                # BM25 or referenced by the LLM.
                continue

            dense_documents.append(
                {
                    "knowledge_id": knowledge_id,
                    "hotel_slug": payload.get("hotel_slug", hotel_slug),
                    "question": payload.get("question"),
                    "answer": payload.get("answer"),
                    "category": payload.get("category"),
                    "subcategory": payload.get("subcategory"),
                    "language": payload.get("language"),
                    "priority": payload.get("priority"),
                    "dense_score": float(result.score),
                }
            )

        # =========================================================
        # 2. BM25 RETRIEVAL
        # =========================================================
        bm25_index = self._get_bm25_index(hotel_slug)
        bm25_results = bm25_index.search(query=expanded_query, top_k=max(12, top_k))

        # =========================================================
        # 3. RRF FUSION
        # =========================================================
        fused_results = self._rrf_fusion(
            dense_results=dense_documents,
            sparse_results=bm25_results,
            top_k=max(12, top_k),
        )

        if not fused_results:
            return []

        # =========================================================
        # 4. RERANKING (optional — skipped in lightweight API mode)
        # =========================================================
        if self.reranker is None:
            return fused_results[:top_k]

        return self.reranker.rerank(
            query=expanded_query,
            documents=fused_results,
            top_k=top_k,
        )

    def invalidate_hotel(self, hotel_slug: str) -> None:
        """Drop the cached BM25 index for one hotel."""
        self.bm25_indexes.pop(hotel_slug, None)

    def invalidate_all(self) -> None:
        """Drop all cached BM25 indexes."""
        self.bm25_indexes.clear()

    def _get_bm25_index(self, hotel_slug: str) -> BM25Index:
        cached = self.bm25_indexes.get(hotel_slug)
        if cached is not None:
            return cached

        if hotel_slug in self.fast_documents:
            index = BM25Index()
            index.build(self.fast_documents[hotel_slug])
            self.bm25_indexes[hotel_slug] = index
            return index

        points = self.qdrant.list_by_hotel(hotel_slug)
        documents = []

        for point in points:
            payload = point.payload or {}

            if payload.get("status") != "approved":
                continue

            knowledge_id = payload.get("knowledge_id")
            question = payload.get("question")
            answer = payload.get("answer")
            if knowledge_id is None or not question or not answer:
                continue

            documents.append(
                {
                    "knowledge_id": knowledge_id,
                    "hotel_slug": payload.get("hotel_slug", hotel_slug),
                    "question": question,
                    "answer": answer,
                    "category": payload.get("category"),
                    "subcategory": payload.get("subcategory"),
                    "language": payload.get("language"),
                    "priority": payload.get("priority"),
                }
            )

        index = BM25Index()
        index.build(documents)
        self.bm25_indexes[hotel_slug] = index
        return index

    @staticmethod
    def _rrf_fusion(
        dense_results: list[dict],
        sparse_results: list[dict],
        top_k: int,
        rrf_k: int = 60,
    ) -> list[dict]:
        if top_k <= 0:
            return []

        scores: dict[str, float] = {}
        documents: dict[str, dict] = {}

        for rank, document in enumerate(dense_results, start=1):
            knowledge_id = document.get("knowledge_id")
            if knowledge_id is None:
                continue

            key = str(knowledge_id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
            documents[key] = dict(document)

        for rank, document in enumerate(sparse_results, start=1):
            knowledge_id = document.get("knowledge_id")
            if knowledge_id is None:
                continue

            key = str(knowledge_id)
            scores[key] = scores.get(key, 0.0) + 1.0 / (rrf_k + rank)

            if key not in documents:
                documents[key] = dict(document)
            else:
                # Dense results are the primary document source, but keep
                # sparse metadata/scores when the dense side lacks them.
                for field, value in document.items():
                    documents[key].setdefault(field, value)

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True,
        )

        results = []
        for knowledge_id, rrf_score in ranked[:top_k]:
            document = dict(documents[knowledge_id])
            document["rrf_score"] = rrf_score
            # Keep the existing `score` field for API compatibility. It is
            # explicitly the RRF score, not a semantic similarity score.
            document["score"] = rrf_score
            results.append(document)

        return results
