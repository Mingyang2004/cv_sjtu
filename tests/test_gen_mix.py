"""Tests for mixing generated (img2img) images into the PACS training set."""

from pathlib import Path

import pytest

from cv_sjtu.config import load_config
from cv_sjtu.pacs import mix_generated, scan_pacs, split_by_domain


def _make_tree(tmp_path: Path) -> Path:
    root = tmp_path / "pacs"
    for domain in ("photo", "sketch"):
        for cls in ("dog", "horse"):
            d = root / domain / cls
            d.mkdir(parents=True)
            for i in range(10):
                (d / f"{i:06d}.jpg").write_bytes(b"x")
    return root


def _make_gen(tmp_path: Path, root: Path) -> Path:
    gen = tmp_path / "gen"
    for cls in ("dog", "horse"):
        d = gen / cls
        d.mkdir(parents=True)
        for f in sorted((root / "photo" / cls).iterdir()):
            (d / f"{f.stem}.png").write_bytes(b"x")
    return gen


@pytest.fixture
def pacs_fixture(tmp_path):
    root = _make_tree(tmp_path)
    gen = _make_gen(tmp_path, root)
    samples, classes = scan_pacs(root, ["photo"])
    train, val = split_by_domain(samples, 0.25, seed=1)  # 15 train, 5 val
    return train, val, gen


class TestMixCounts:
    @pytest.mark.parametrize(
        "ratio,expected_gen,expected_real",
        [(0.2, 3, 12), (0.6, 9, 6), (0.8, 12, 3)],
    )
    def test_ratio_composition(self, pacs_fixture, ratio, expected_gen, expected_real):
        train, _, gen = pacs_fixture
        mixed, stats = mix_generated(train, gen, ratio, seed=42)
        assert stats["generated"] == expected_gen
        assert stats["real"] == expected_real
        assert stats["total"] == len(train)  # total training size preserved
        gen_samples = [s for s in mixed if s.domain == "generated"]
        assert len(gen_samples) == expected_gen

    def test_ratio_zero_keeps_real_only(self, pacs_fixture):
        train, _, gen = pacs_fixture
        mixed, stats = mix_generated(train, gen, 0.0, seed=42)
        assert stats["generated"] == 0 and stats["real"] == len(train)
        assert all(s.domain == "photo" for s in mixed)

    def test_gen_capped_at_pool_size(self, pacs_fixture):
        train, _, gen = pacs_fixture
        # pool has 20 generated images; ratio 1.0 asks for 15 -> fine
        mixed, stats = mix_generated(train, gen, 1.0, seed=42)
        assert stats["generated"] == len(train) and stats["real"] == 0


class TestMixDeterminismAndLeakage:
    def test_same_seed_same_mixture(self, pacs_fixture):
        train, _, gen = pacs_fixture
        m1, _ = mix_generated(train, gen, 0.6, seed=7)
        m2, _ = mix_generated(train, gen, 0.6, seed=7)
        assert [s.path for s in m1] == [s.path for s in m2]

    def test_different_seed_different_mixture(self, pacs_fixture):
        train, _, gen = pacs_fixture
        m1, _ = mix_generated(train, gen, 0.6, seed=7)
        m2, _ = mix_generated(train, gen, 0.6, seed=8)
        assert {s.path for s in m1 if s.domain == "generated"} != {
            s.path for s in m2 if s.domain == "generated"
        }

    def test_no_val_leakage(self, pacs_fixture):
        train, val, gen = pacs_fixture
        val_ids = {(s.label, s.path.stem) for s in val}
        mixed, stats = mix_generated(train, gen, 0.8, seed=42)
        assert stats["generated"] > 0
        for s in mixed:
            if s.domain == "generated":
                assert (s.label, s.path.stem) not in val_ids

    def test_labels_preserved(self, pacs_fixture):
        train, _, gen = pacs_fixture
        mixed, _ = mix_generated(train, gen, 0.6, seed=42)
        assert {s.label for s in mixed} <= {"dog", "horse"}


class TestMixErrors:
    def test_missing_gen_root(self, pacs_fixture, tmp_path):
        train, _, _ = pacs_fixture
        with pytest.raises(FileNotFoundError, match="gen_root"):
            mix_generated(train, tmp_path / "nope", 0.2, seed=42)

    def test_empty_pool(self, pacs_fixture, tmp_path):
        train, _, _ = pacs_fixture
        empty = tmp_path / "empty"
        (empty / "dog").mkdir(parents=True)
        with pytest.raises(FileNotFoundError, match="match the training split"):
            mix_generated(train, empty, 0.2, seed=42)


class TestConfigValidation:
    def test_ratio_out_of_range(self):
        with pytest.raises(ValueError, match="gen_ratio"):
            load_config(["--set", "data.gen_ratio=1.5"])

    def test_ratio_requires_pacs(self, tmp_path):
        (tmp_path / "gen").mkdir()
        with pytest.raises(ValueError, match="dataset=pacs"):
            load_config(["--set", f"data.gen_root={tmp_path}/gen", "data.gen_ratio=0.2"])

    def test_ratio_requires_existing_root(self):
        with pytest.raises(ValueError, match="gen_root"):
            load_config([
                "--set",
                "data.dataset=pacs",
                "data.gen_root=/nonexistent",
                "data.gen_ratio=0.2",
            ])
