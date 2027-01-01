"""Test that the labelling tool routes work correctly.

All files go into a temporary folder that is removed when the test ends, whether
it passes or fails. datasets/real/ is never written to.

Run:  python test_labelling.py     (or: python -m pytest test_labelling.py)
"""
import io
import json
import os
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.getcwd())

import webapp.app as web


def make_tiny_png():
    """Create a minimal valid PNG file."""
    # Minimal 8x8 white PNG
    width, height = 8, 8
    raw = b''
    for y in range(height):
        raw += b'\x00'  # filter byte
        raw += b'\xff\xff\xff' * width  # RGB
    
    def chunk(ctype, data):
        c = ctype + data
        crc = struct.pack('>I', zlib.crc32(c) & 0xffffffff)
        return struct.pack('>I', len(data)) + c + crc
    
    sig = b'\x89PNG\r\n\x1a\n'
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw)
    return sig + chunk(b'IHDR', ihdr) + chunk(b'IDAT', idat) + chunk(b'IEND', b'')


def run_checks():
    client = web.app.test_client()

    print("=" * 60)
    print("  TESTING LABELLING TOOL (Phase 6)")
    print("=" * 60)

    # Test 1: Label page loads
    print("\n1. GET /label ...")
    resp = client.get("/label")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    assert b"Kolam Labelling Tool" in resp.data
    print("   PASS: Label page loads")

    # Test 2: Health check still works
    print("\n2. GET /api/health ...")
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"
    print("   PASS: Health check ok")

    # Test 3: List images (empty)
    print("\n3. GET /api/label/list ...")
    resp = client.get("/api/label/list")
    assert resp.status_code == 200
    data = resp.get_json()
    print(f"   Images: {data['total']}")
    print("   PASS: List endpoint works")

    # Test 4: Upload a test image
    print("\n4. POST /api/label/upload ...")
    # Create a simple test PNG (1x1 pixel)
    png_data = make_tiny_png()
    resp = client.post("/api/label/upload", data={
        "file": (io.BytesIO(png_data), "test_kolam.png")
    }, content_type="multipart/form-data")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"]
    test_filename = data["filename"]
    print(f"   Uploaded as: {test_filename}")
    print("   PASS: Upload works")

    # Test 5: Save labels
    print("\n5. POST /api/label/save ...")
    label_payload = {
        "image_file": test_filename,
        "grid_rows": 3,
        "grid_cols": 3,
        "symmetry": "none",
        "tiles": [["+", "/"], ["\\", "+"]],
        "grid_origin_x": 1,
        "grid_origin_y": 1,
        "grid_spacing": 3,
        "notes": "Test image for validation",
    }
    resp = client.post("/api/label/save",
        data=json.dumps(label_payload),
        content_type="application/json")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["success"]
    assert data["cells_labelled"] == 4
    print(f"   Saved: {data['label_file']} ({data['cells_labelled']} cells)")
    print("   PASS: Label save works")

    # Test 6: List now shows the image
    print("\n6. GET /api/label/list (after upload) ...")
    resp = client.get("/api/label/list")
    data = resp.get_json()
    assert data["total"] >= 1
    labelled_items = [i for i in data["images"] if i["labelled"]]
    assert len(labelled_items) >= 1
    print(f"   Total images: {data['total']}, Labelled: {len(labelled_items)}")
    print("   PASS: List shows labelled image")

    # Test 7: Verify saved label JSON
    print("\n7. Verify saved JSON ...")
    from pathlib import Path
    label_path = web.REAL_LABELS_DIR / (Path(test_filename).stem + ".json")
    with open(label_path, "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["source"] == "real"
    assert saved["split"] == "test"
    assert saved["kolam"]["grid_rows"] == 3
    assert saved["kolam"]["tiles"] == [["+", "/"], ["\\", "+"]]
    assert len(saved["per_cell_labels"]) == 4
    print(f"   Label file valid: {label_path.name}")
    print("   PASS: JSON format correct")

    # Test 8: Generator page still works
    print("\n8. GET / (generator page) ...")
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Kolam" in resp.data
    print("   PASS: Generator page still works")


def test_labelling_flow():
    with tempfile.TemporaryDirectory() as tmp:
        images, labels = Path(tmp) / "images", Path(tmp) / "labels"
        images.mkdir()
        labels.mkdir()
        with mock.patch.object(web, "REAL_IMAGES_DIR", images), \
                mock.patch.object(web, "REAL_LABELS_DIR", labels):
            run_checks()


if __name__ == "__main__":
    print("=" * 60)
    print("  TESTING LABELLING TOOL (Phase 6)")
    print("=" * 60)
    test_labelling_flow()
    print("\n" + "=" * 60)
    print("  ALL 8 TESTS PASSED")
    print("=" * 60)
