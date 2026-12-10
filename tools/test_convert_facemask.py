import tempfile
import unittest
from pathlib import Path

from convert_facemask import convert


class ConvertFaceMask(unittest.TestCase):
    def test_unpinned_pickle_is_refused_before_unpickling_or_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "comfy" / "ultralytics" / "bbox" / "face_yolov8m.pt"
            weights.parent.mkdir(parents=True)
            weights.write_bytes(b"not the pinned face weights")
            output = root / "facemask"
            with self.assertRaisesRegex(ValueError, r"face_yolov8m\.pt: SHA256 mismatch"):
                convert(root / "comfy", output)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main()
