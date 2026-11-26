from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
PROVENANCE_PATH = REPO_ROOT / "LongCat_Video" / "UPSTREAM_VERSION.md"


class UpstreamProvenanceTests(unittest.TestCase):
    def test_provenance_file_declares_required_upstream_identity(self):
        text = PROVENANCE_PATH.read_text(encoding="utf-8")

        self.assertIn("https://github.com/meituan-longcat/LongCat-Video", text)
        self.assertIn("6b3f4b8582a8bc3f20f795735f5383716c4ba794", text)  # pragma: allowlist secret
        self.assertIn("https://meigen-ai.github.io/LongCat-Video-Avatar-1.5-Page/", text)
        self.assertIn("LongCat_Video/longcat_video/", text)

    def test_provenance_file_documents_boundaries_and_legacy_cleanup(self):
        text = PROVENANCE_PATH.read_text(encoding="utf-8")

        self.assertIn("Embedded Source Boundary", text)
        self.assertIn("Local Patch Categories", text)
        self.assertIn("Legacy Cleanup Policy", text)
        self.assertIn("stale debris", text)
        self.assertIn("supported Avatar 1.5 contract", text)

    def test_provenance_file_lists_the_partial_sync_and_what_is_not_synced(self):
        text = PROVENANCE_PATH.read_text(encoding="utf-8")

        self.assertIn("## Partial Sync From Upstream 58eb336", text)
        self.assertIn("58eb336edc5c8c63389838727e40b8c18434e54e", text)  # pragma: allowlist secret
        for ported in (
            "enable_lora_mix",
            "set_lora_mix_step",
            "use_loudness_norm",
            "get_audio_embedding",
            "generate_at2v",
            "generate_ai2v",
            "generate_avc",
        ):
            with self.subTest(ported=ported):
                self.assertIn(ported, text)
        not_synced = text.split("Intentionally not synced", 1)
        self.assertEqual(len(not_synced), 2)
        self.assertIn("merge_lora", not_synced[1])

    def test_provenance_file_stays_public_safe(self):
        text = PROVENANCE_PATH.read_text(encoding="utf-8")

        forbidden_fragments = [
            ".planning/",
            ".planning\\",
            "reference/",
            "reference\\",
            "b:\\",
            "C:\\Users\\",
            "token",
            "secret",
        ]
        for fragment in forbidden_fragments:
            self.assertNotIn(fragment, text)


if __name__ == "__main__":
    unittest.main()
