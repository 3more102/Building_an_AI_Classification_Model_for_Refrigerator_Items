"""Header-only verification must not admit undecodable image payloads."""
from io import BytesIO

from PIL import Image

from src.data.validate import DataValidator


def _jpeg_bytes():
    image = Image.effect_noise((192, 128), 80).convert("RGB")
    stream = BytesIO()
    image.save(stream, format="JPEG")
    return stream.getvalue()


def test_truncated_jpeg_with_intact_header(tmp_path):
    path = tmp_path / "truncated.jpg"
    data = _jpeg_bytes()
    path.write_bytes(data[:len(data) // 2])
    # Demonstrate actual difference, not a malformed header fixture.
    with Image.open(path) as image:
        image.verify()
    valid, reason = DataValidator().validate_image(path)
    assert not valid
    assert reason.startswith("Error:")


def test_complete_jpeg_still_valid(tmp_path):
    path = tmp_path / "full.jpg"
    path.write_bytes(_jpeg_bytes())
    assert DataValidator().validate_image(path) == (True, "Valid")


def test_directory_counts_decodable_images_only(tmp_path):
    good, bad = tmp_path / "good.jpg", tmp_path / "bad.jpg"
    data = _jpeg_bytes()
    good.write_bytes(data)
    bad.write_bytes(data[:len(data) // 2])
    result = DataValidator().validate_directory(tmp_path)
    assert result["total_files"] == 2
    assert result["valid_images"] == 1
    assert result["invalid_images"] == 1
    assert result["errors"][0].startswith("bad.jpg:")
