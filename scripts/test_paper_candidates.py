"""Offline tests for the boundary between screening, review and publishing."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import unittest
from unittest.mock import patch

import paper_candidates as pc

SHA = "a" * 40
ID = "2612.12345"


def paper(title="A Vision-Language Model for Video Understanding", **extras):
    return dict({"title": title, "abstract": "We introduce a vision-language model for video understanding.",
                 "authors": ["A. Author"], "RELEVANCE": 8, "NOVELTY": 7}, **extras)


def select(row, known=(), seen=(), key=ID):
    return pc.shortlist([(SHA, {key: row})], list(known), set(seen))[0]


class CandidateTests(unittest.TestCase):
    def test_selection(self):
        self.assertFalse(select(paper("Language models", abstract="A text-only assistant.")))
        self.assertFalse(select(paper(NOVELTY=5)))
        self.assertFalse(select(paper("Indirect match", RELEVANCE=6)))
        self.assertTrue(select(paper(RELEVANCE=6)))
        self.assertFalse(select(paper(ARXIVID="2612.99999")))
        self.assertFalse(select(paper(), key="../README"))
        self.assertFalse(select(paper(RELEVANCE="9")))
        self.assertFalse(select(paper(authors=[])))

    def test_multilabel_and_version(self):
        record = select(paper("Vision-Language Models for Manipulation Tasks and Video Understanding"), key=ID+"v4")[0][0]
        self.assertEqual(record["id"], ID)
        self.assertEqual(set(record["objective"]), {pc.INTERACT, pc.UNDERSTAND})
        self.assertEqual(record["task"], ["Manipulation", "Video understanding"])

    def test_3d_generation(self):
        for title in ("LLM-Powered Mesh Code Generation from Point Clouds",
                      "A Vision-Language Model for 3D Scene Synthesis",
                      "Text-to-CAD Generation with Large Language Models",
                      "Editing 3D Graphics with Vision-Language Models",
                      "A 3D Layout Agent for 3D Scene Generation"):
            with self.subTest(title=title):
                record = select(paper(title, abstract="We use an LLM to plan the object."))[0][0]
                self.assertIn("3D generation & editing", record["task"])
                self.assertIn(pc.GENERATE, record["objective"])
        self.assertFalse(select(paper("Mesh Generation", abstract="A diffusion model for 3D assets.")))
        self.assertFalse(select(paper("3D Scene Generation", abstract="An LLM plans the room.", RELEVANCE=6)))
        labels, _ = pc.classify("3D Scene Understanding with VLMs", "We locate objects in point clouds.")
        self.assertNotIn(pc.GENERATE, labels["objective"])
        labels, _ = pc.classify("VLMs for Text-to-3D Retrieval", "We generate 3D bounding boxes.")
        self.assertNotIn(pc.GENERATE, labels["objective"])
        labels, _ = pc.classify("Benchmarking 3D Mesh Editing with Coding Agents", "We use images and text.")
        self.assertEqual(set(labels["topic"]), {"3D shapes & meshes", "3D editing", "3D evaluation"})

    def test_new_manual_batch_preserves_earlier_digests(self):
        with TemporaryDirectory() as tmp, patch.object(pc, "ROOT", Path(tmp)), \
             patch.object(pc, "load", return_value=[dict(id="a", title="First"), dict(
                 id="b", title="Curated", batch=3, task=["Video understanding"],
                 objective=[pc.UNDERSTAND], type=["Study"])]):
            folder = Path(tmp) / "data" / "reviewed"
            folder.mkdir(parents=True)
            for i in (1, 2):
                aid = f"2612.0000{i}"
                entry = dict(id=aid, title=f"Digest {i}", authors=["A. Author"], date="2026-12-01",
                             url=f"https://arxiv.org/abs/{aid}", task=["Video understanding"],
                             objective=[pc.UNDERSTAND], type=["Study"], digest=SHA)
                (folder / f"{i}.json").write_text(json.dumps([entry]))
            self.assertEqual([p["batch"] for p in pc.approved()], [2, 4])

    def test_deduplication(self):
        known = [dict(id="ref-90", title="Other", url=f"https://arxiv.org/pdf/{ID}v2")]
        self.assertFalse(select(paper(), known))
        self.assertFalse(select(paper(), seen=[ID]))
        known[0].update(title="A vision language model for VIDEO understanding!", url="https://example.org")
        self.assertFalse(select(paper(), known))
        result, _ = pc.shortlist([(SHA, {ID: paper()}), (SHA, {ID+"v1": paper()})], [], set())
        self.assertEqual(len(result), 1)

    @patch.object(pc, "github")
    def test_pending_and_declined_batches(self, api):
        api.return_value = [dict(head=dict(repo=dict(full_name=pc.TARGET), ref="papers/x"),
                                 body=f"https://arxiv.org/abs/{ID}", state=status) for status in ("open", "closed")]
        self.assertEqual(pc.previously_proposed(), {ID})

    @patch.object(pc, "fetch")
    def test_arxiv_identity(self, fetch):
        entry = select(paper())[0][0]
        fetch.return_value = (f'<meta name="citation_arxiv_id" content="{ID}">'
                              f'<meta name="citation_title" content="{entry["title"]}">'
                              '<meta name="citation_date" content="2026/12/05">')
        pc.verify(entry)
        self.assertEqual(entry["date"], "2026-12-05")
        fetch.return_value = fetch.return_value.replace(ID, "2612.99999")
        with self.assertRaises(ValueError):
            pc.verify(entry)

    @patch.dict(os.environ, GH_TOKEN="fixture")
    @patch("subprocess.check_output", return_value=b"{}")
    def test_token_is_not_sent_to_arxiv_or_raw(self, curl):
        for host in ("arxiv.org", "raw.githubusercontent.com"):
            pc.fetch(f"https://{host}/example")
            self.assertIsNone(curl.call_args.kwargs["input"])
        pc.fetch("https://api.github.com/repos/example/test")
        self.assertNotIn("fixture", " ".join(curl.call_args.args[0]))
        self.assertIn(b"Bearer fixture", curl.call_args.kwargs["input"])

    def test_propose_is_separate_from_publication(self):
        with TemporaryDirectory() as tmp, patch.object(pc, "ROOT", Path(tmp)), \
             patch.object(pc, "recent_digests", return_value=[(SHA, {ID: paper()})]), \
             patch.object(pc, "previously_proposed", return_value=set()), \
             patch.object(pc, "verify", side_effect=lambda item: item.update(date="2026-12-05")), \
             patch.dict(os.environ, GITHUB_OUTPUT=""):
            root = Path(tmp)
            (root/"README.md").write_text((Path(__file__).resolve().parents[1]/"README.md").read_text())
            pc.propose(7, root/"pr.md")
            self.assertFalse((root/"data/daily.js").exists())
            self.assertIn(ID, (root/"pr.md").read_text())
            path = next((root/"data/reviewed").glob("*.json"))
            rows = json.loads(path.read_text())
            self.assertEqual(len(rows), 1)
            pc.build()
            before = (root/"data/daily.js").read_bytes()
            self.assertIn(ID.encode(), before)
            pc.build()
            self.assertEqual(before, (root/"data/daily.js").read_bytes())
            path.write_text(json.dumps(rows*2))
            with self.assertRaises(ValueError):
                pc.build()
            self.assertEqual(before, (root/"data/daily.js").read_bytes())


if __name__ == "__main__":
    unittest.main()
