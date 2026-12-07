"""Tests for the SD1.5 img2img helpers (no torch/diffusers needed)."""

from pathlib import Path

import pytest
from PIL import Image

from cv_sjtu.i2i import find_images, parse_args, prep_image, seed_for


class TestSeedStrategy:
    def test_fixed_returns_base(self):
        assert seed_for("fixed", 123, "a.jpg") == 123
        assert seed_for("fixed", 123, "b.jpg") == 123

    def test_per_image_deterministic(self):
        s1 = seed_for("per-image", 42, "dog/pacs_001.jpg")
        s2 = seed_for("per-image", 42, "dog/pacs_001.jpg")
        assert s1 == s2

    def test_per_image_differs_across_paths(self):
        assert seed_for("per-image", 42, "dog/a.jpg") != seed_for("per-image", 42, "dog/b.jpg")

    def test_per_image_differs_across_base_seeds(self):
        assert seed_for("per-image", 1, "dog/a.jpg") != seed_for("per-image", 2, "dog/a.jpg")

    def test_random_within_range(self):
        for _ in range(100):
            s = seed_for("random", 42, "x.jpg")
            assert 0 <= s < 2**31 - 1

    def test_unknown_strategy_raises(self):
        with pytest.raises(ValueError, match="unknown seed strategy"):
            seed_for("bogus", 0, "x.jpg")


class TestPrepImage:
    def _make(self, tmp_path: Path, size: tuple[int, int]) -> Path:
        path = tmp_path / "img.jpg"
        Image.new("RGB", size, (10, 20, 30)).save(path)
        return path

    def test_wide_image_cropped_to_square(self, tmp_path):
        out = prep_image(self._make(tmp_path, (1200, 800)), 512)
        assert out.size == (512, 512)

    def test_tall_image_cropped_to_square(self, tmp_path):
        out = prep_image(self._make(tmp_path, (300, 900)), 512)
        assert out.size == (512, 512)

    def test_small_image_upscaled(self, tmp_path):
        out = prep_image(self._make(tmp_path, (200, 200)), 512)
        assert out.size == (512, 512)


class TestFindImages:
    def test_finds_images_recursively(self, tmp_path):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        Image.new("RGB", (8, 8)).save(tmp_path / "a" / "x.jpg")
        Image.new("RGB", (8, 8)).save(tmp_path / "b" / "y.png")
        (tmp_path / "z.txt").write_text("nope")
        found = find_images(tmp_path)
        assert [p.name for p in found] == ["x.jpg", "y.png"]

    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="input_root"):
            find_images(tmp_path / "nope")


class TestParseArgs:
    def test_defaults_match_spec(self):
        cfg = parse_args([])
        assert cfg.size == 512
        assert cfg.strengths == (0.25, 0.45, 0.65)
        assert cfg.steps == 30
        assert cfg.guidance == 7.5
        assert cfg.seed_strategy == "per-image"
        assert cfg.prompt and cfg.negative_prompt

    def test_bad_strength_rejected(self):
        with pytest.raises(ValueError, match="strengths"):
            parse_args(["--strengths", "1.5"])

    def test_limit_and_overwrite(self):
        cfg = parse_args(["--limit", "4", "--overwrite"])
        assert cfg.limit == 4 and cfg.overwrite


class TestYamlConfig:
    def test_yaml_values_used(self, tmp_path):
        (tmp_path / "c.yaml").write_text("guidance: 5.0\nsteps: 20\nstrengths: [0.45]\n")
        cfg = parse_args(["--config", str(tmp_path / "c.yaml")])
        assert cfg.guidance == 5.0
        assert cfg.steps == 20
        assert cfg.strengths == (0.45,)

    def test_cli_overrides_yaml(self, tmp_path):
        (tmp_path / "c.yaml").write_text("guidance: 5.0\nsteps: 20\n")
        cfg = parse_args(["--config", str(tmp_path / "c.yaml"), "--guidance", "9"])
        assert cfg.guidance == 9.0
        assert cfg.steps == 20

    def test_unknown_key_rejected(self, tmp_path):
        (tmp_path / "c.yaml").write_text("bogus: 1\n")
        with pytest.raises(ValueError, match="unknown keys"):
            parse_args(["--config", str(tmp_path / "c.yaml")])

    def test_missing_file_rejected(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            parse_args(["--config", str(tmp_path / "nope.yaml")])

    def test_strengths_must_be_list(self, tmp_path):
        (tmp_path / "c.yaml").write_text("strengths: 0.45\n")
        with pytest.raises(ValueError, match="YAML list"):
            parse_args(["--config", str(tmp_path / "c.yaml")])
