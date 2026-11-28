import sys, tempfile, unittest
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from voice_identity import audio_input as ai
from voice_identity.enrollment import cohesion, extract, EnrollmentError
from voice_identity.profile_store import ProfileStore, ProfileError
from voice_identity.runtime import load_entries, identify


def vecs(seed, n=10, d=192):
    r = np.random.default_rng(seed)
    base = r.normal(size=d)
    v = base + 0.15 * r.normal(size=(n, d))
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


class Store(unittest.TestCase):
    def setUp(self):
        self.s = ProfileStore(tempfile.mkdtemp())

    def test_save_list_delete(self):
        rec = self.s.save("Ann Lee", vecs(1), consent=True)
        self.assertEqual(self.s.list_profiles()[0]["id"], rec["id"])
        self.assertEqual(self.s.load(rec["id"]).shape, (10, 192))
        self.assertTrue(self.s.delete(rec["id"]))
        self.assertEqual(self.s.list_profiles(), [])

    def test_consent_required(self):
        with self.assertRaises(ProfileError):
            self.s.save("X", vecs(1), consent=False)

    def test_duplicate_and_replace_preserves_others(self):
        a = self.s.save("Ann", vecs(1), True)
        self.s.save("Bob", vecs(2), True)
        with self.assertRaises(ProfileError):
            self.s.save("ann", vecs(3), True)
        self.s.save("ann", vecs(3), True, replace=True)
        self.assertEqual(sorted(p["name"] for p in self.s.list_profiles()), ["Bob", "ann"])
        self.assertFalse((self.s.vector_dir / f"{a['id']}.npz").exists())

    def test_permissions(self):
        rec = self.s.save("Ann", vecs(1), True)
        self.assertEqual((self.s.vector_dir / f"{rec['id']}.npz").stat().st_mode & 0o777, 0o600)

    def test_runtime_identify(self):
        self.s.save("Ann", vecs(1), True); self.s.save("Bob", vecs(2), True)
        e = load_entries(self.s)
        self.assertEqual(identify(vecs(1, 1)[0], e)[0], "Ann")
        self.assertEqual(identify(vecs(2, 1)[0], e)[0], "Bob")
        self.assertIsNone(identify(vecs(99, 1)[0], e)[0])


class Audio(unittest.TestCase):
    def test_drive_ids(self):
        i = "1vRq3l5cS2gkGrtPAF_-ZfI3x4nf_hm6J"
        for l in (f"https://drive.google.com/file/d/{i}/view?usp=drive_link",
                  f"https://drive.google.com/open?id={i}", i):
            self.assertEqual(ai.drive_file_id(l), i)
        with self.assertRaises(ai.AudioInputError):
            ai.drive_file_id("https://example.com")

    def test_missing_path(self):
        with self.assertRaises(ai.AudioInputError):
            ai.from_path("/nonexistent.wav")

    def test_convert(self):
        import shutil, soundfile as sf
        if not shutil.which("ffmpeg"):
            self.skipTest("no ffmpeg")
        d = Path(tempfile.mkdtemp())
        sf.write(d / "a.wav", np.random.randn(44100 * 2).astype("float32") * 0.1, 44100)
        out = ai.convert_to_wav(d / "a.wav", d)
        x, sr = sf.read(out)
        self.assertEqual((sr, x.ndim), (16000, 1))


class Pipeline(unittest.TestCase):
    class FakeVAD:
        def speech_mask(self, x): return np.ones(len(x) // 512, bool)
    class FakeEx:
        def embed(self, w): return vecs(5, 1)[0]

    def test_extract_and_short_audio(self):
        import soundfile as sf
        d = Path(tempfile.mkdtemp())
        sf.write(d / "ok.wav", np.zeros(16000 * 20, "float32"), 16000)
        r = extract(d / "ok.wav", self.FakeVAD(), self.FakeEx(), progress=lambda *_: None)
        self.assertGreaterEqual(len(r.embeddings), 3)
        sf.write(d / "short.wav", np.zeros(16000 * 2, "float32"), 16000)
        with self.assertRaises(EnrollmentError):
            extract(d / "short.wav", self.FakeVAD(), self.FakeEx(), progress=lambda *_: None)

    def test_cohesion_detects_mixed(self):
        self.assertGreater(cohesion(vecs(1)), 0.8)
        self.assertLess(cohesion(np.vstack([vecs(1, 10), vecs(2, 10)])), 0.6)


if __name__ == "__main__":
    unittest.main()
