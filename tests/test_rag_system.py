"""Official Automated Test Suite for Project 3: Grounded Multimodal RAG with Citations.

Run fast unit tests:
    python -m unittest discover -s tests -v

Run including live GPU end-to-end integration tests:
    $env:RUN_E2E_TESTS="1"; python -m unittest discover -s tests -v
"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import unittest

from src.cache_manager import EvidenceDiskCache, QueryResultCache
from src.model_registry import ModelRegistry
from src.rag_pipeline import CJK_CHAR_RE, build_bounded_context, extract_cited_ids, verify_and_repair_citations
from src.retriever import _clean_keyword_core, _strip_accents


class TestCoreTechnicalComponents(unittest.TestCase):
    """Unit tests covering Model Registry, 2-Tier Cache, Citation Parsing, and Normalization."""

    def test_model_registry_lazy_loading_and_telemetry(self) -> None:
        reg = ModelRegistry()
        self.assertFalse(reg.is_loaded("clip"))
        load_calls = 0

        def fake_loader() -> dict[str, str]:
            nonlocal load_calls
            load_calls += 1
            return {"model": "dummy_clip"}

        inst1 = reg.get_or_load("clip", fake_loader)
        inst2 = reg.get_or_load("clip", fake_loader)
        self.assertIs(inst1, inst2)
        self.assertEqual(load_calls, 1)
        self.assertTrue(reg.is_loaded("clip"))

        rows = reg.list_status()
        self.assertEqual(len(rows), 8)
        mem = reg.get_memory_stats()
        self.assertGreater(mem["ram_rss_gb"], 0.0)

    def test_evidence_disk_cache_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "evidence_cache.json"
            c1 = EvidenceDiskCache(path=cache_file)
            self.assertIsNone(c1.get_caption("img_1"))
            c1.set_caption("img_1", "a woman wearing ao dai")
            c1.set_ocr("img_1", "VIETNAM")
            c1.flush()

            c2 = EvidenceDiskCache(path=cache_file)
            self.assertEqual(c2.get_caption("img_1"), "a woman wearing ao dai")
            self.assertEqual(c2.get_ocr("img_1"), "VIETNAM")
            stats = c2.stats()
            self.assertEqual(stats["cached_captions"], 1)
            self.assertEqual(stats["cached_ocr"], 1)
            self.assertEqual(stats["caption_hits"], 1)
            self.assertEqual(stats["ocr_hits"], 1)

    def test_query_result_cache_lru_and_normalization(self) -> None:
        qc = QueryResultCache(maxsize=2)
        k1 = qc.make_key("  Áo dài   Việt Nam ", "full_rag", 15, 4, 0.25, 0.21, True, True, True, 0.85, True)
        k1_same = qc.make_key("áo dài việt nam", "full_rag", 15, 4, 0.25, 0.21, True, True, True, 0.85, True)
        k2 = qc.make_key("Lễ hội Đền Hùng", "full_rag", 15, 4, 0.25, 0.21, True, True, True, 0.85, True)
        k3 = qc.make_key("Thả diều", "full_rag", 15, 4, 0.25, 0.21, True, True, True, 0.85, True)

        self.assertEqual(k1, k1_same)
        qc.set(k1, {"answer": "Áo dài [IMG-01]."})
        got = qc.get(k1_same)
        self.assertIsNotNone(got)
        assert got is not None
        got["answer"] = "mutated"
        # Deep copy protects cached entry from external mutation
        self.assertEqual(qc.get(k1)["answer"], "Áo dài [IMG-01].")

        qc.set(k2, {"answer": "Phú Thọ [IMG-01]."})
        qc.set(k3, {"answer": "Thả diều [IMG-01]."})
        # k1 was touched most recently before k2, so LRU evicts k1 only after k2/k3 fill capacity=2
        self.assertEqual(qc.stats()["size"], 2)

    def test_citation_extraction_and_cjk_detection(self) -> None:
        valid = {"[IMG-01]", "[IMG-02]", "[IMG-03]", "[IMG-04]"}
        cited = extract_cited_ids("Lễ hội tổ chức ở Phú Thọ [IMG-02] và [IMG-09] cùng [IMG-02].", valid)
        self.assertEqual(cited, ["[IMG-02]"])
        self.assertTrue(bool(CJK_CHAR_RE.search("cùng với nhiều người围观观看它。")))
        self.assertFalse(bool(CJK_CHAR_RE.search("Áo dài là trang phục truyền thống của Việt Nam [IMG-01].")))

    def test_vietnamese_normalization_and_keyword_core(self) -> None:
        self.assertEqual(_strip_accents("Khăn piêu Đầu"), "khan pieu dau")
        self.assertEqual(_clean_keyword_core("đàn bầu Việt Nam"), "dan bau")
        self.assertEqual(_clean_keyword_core("ao ba ba truyền thống"), "ao ba ba")

    def test_bounded_context_respects_budget_and_cultural_fields(self) -> None:
        sample_items = [
            {
                "citation_id": "[IMG-01]",
                "source": "VietCulturalVQA#le_hoi#000014",
                "blip_score": 0.91,
                "category_vi": "Lễ hội Truyền thống",
                "keyword": "lễ hội Đền Hùng",
                "text_evidence": [
                    "Hình ảnh đoàn rước kiệu trong lễ hội Đền Hùng.",
                    "Lễ hội Đền Hùng được tổ chức ở Phú Thọ hàng năm.",
                ],
                "caption": "a festival procession",
                "vqa_answer": "festival",
                "ocr_text": "",
            }
        ]
        ctx = build_bounded_context(sample_items, max_chars=800, translate_to_en=False, query="Lễ hội Đền Hùng ở đâu?")
        self.assertIn("[IMG-01]", ctx)
        self.assertIn("Phú Thọ", ctx)
        self.assertLessEqual(len(ctx), 800)

    def test_citation_grounding_verifier_repairs_misattributed_id(self) -> None:
        ev_items = [
            {
                "citation_id": "[IMG-01]",
                "keyword": "kiệu hoa",
                "text_evidence": [
                    "Kiệu hoa được sử dụng trong các lễ hội rước kiệu tín ngưỡng và nghi lễ tôn giáo Công giáo."
                ],
            },
            {
                "citation_id": "[IMG-04]",
                "keyword": "cơm âm phủ Huế",
                "text_evidence": [
                    "Hình ảnh chụp cận cảnh món ăn đặc trưng Cơm Âm Phủ Huế với dưa leo và rau sống."
                ],
            },
        ]
        raw = "Kiệu hoa thường được sử dụng trong các lễ hội rước kiệu tín ngưỡng và nghi lễ Công giáo [IMG-04]."
        fixed_ans, fixed_ids = verify_and_repair_citations(raw, ["[IMG-04]"], ev_items)
        self.assertEqual(fixed_ids, ["[IMG-01]"])
        self.assertIn("[IMG-01]", fixed_ans)
        self.assertNotIn("[IMG-04]", fixed_ans)


@unittest.skipUnless(os.environ.get("RUN_E2E_TESTS") == "1", "Set RUN_E2E_TESTS=1 to run full GPU integration tests.")
class TestEndToEndPipeline(unittest.TestCase):
    """Live GPU integration tests verifying IDF ranking, Grounded RAG, Abstention, CJK block, and Cache."""

    @classmethod
    def setUpClass(cls) -> None:
        from src.rag_pipeline import MultimodalRAGPipeline

        cls.pipe = MultimodalRAGPipeline(preload_all=True)

    def test_kite_query_and_cache_speedup(self) -> None:
        q = "trò chơi thả diều của trẻ em Việt Nam"
        self.pipe.clear_caches(include_disk=False)
        res1 = self.pipe.run(q, mode="full_rag", top_k=4, use_cache=True)
        self.assertFalse(res1["abstained"])
        self.assertFalse(res1["cache_hit"])
        self.assertTrue(bool(res1["cited_ids"]))
        self.assertFalse(bool(CJK_CHAR_RE.search(res1["answer"])))

        res2 = self.pipe.run(q, mode="full_rag", top_k=4, use_cache=True)
        self.assertTrue(res2["cache_hit"])
        self.assertLess(res2["timings_ms"]["total_ms"], 50.0)

    def test_trap_query_abstains(self) -> None:
        res = self.pipe.run("Trò chơi Delta Force của người Việt Nam", mode="full_rag", top_k=4, use_cache=False)
        self.assertTrue(res["abstained"])


if __name__ == "__main__":
    unittest.main()
