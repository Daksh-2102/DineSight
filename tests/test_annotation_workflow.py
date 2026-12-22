"""
DineSight AI - Phase 1.2 Crop Annotation & Dataset Audit Verification Tests
===========================================================================
Verifies:
1. Complete 183-crop integrity check against source MP4s, splits, & contact sheets.
2. Preservation of previously verified annotations across incremental updates.
3. Rejection of invalid role labels, traversal crop_ids, and unverified training.
4. FastAPI /api/intelligence/annotations/* routes & Owner/Manager RBAC.
5. Audit of the separate 1,288 draft YOLO bounding boxes.
"""

import csv
import os
import shutil
import sys
import tempfile
import unittest
from fastapi import HTTPException

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.dependencies import get_current_user, require_role
from backend.app.api.routes.intelligence import (
    get_role_annotation_crops,
    get_role_crop_context_frame,
    get_role_crop_image,
)
from backend.app.main import app
from dataset.audit_role_annotations import audit_role_crops_and_drafts
from dataset.prepare_role_crops import save_role_annotation_updates


class TestRoleAnnotationWorkflow(unittest.TestCase):
    def test_01_live_183_crop_and_1288_draft_integrity(self):
        """Verify all 183 extracted crops map cleanly to source MP4 frames/tracks and 1,288 draft boxes audit cleanly."""
        rep = audit_role_crops_and_drafts(out_json="")
        self.assertTrue(rep["integrity_passed"], f"Integrity errors found: {rep['integrity_issues']}")
        self.assertEqual(rep["total_crops"], 183)
        self.assertEqual(rep["crops_per_video"], {"cctv1": 39, "ccvt7": 48, "ccvt8": 48, "ccvt9": 48})
        self.assertEqual(rep["crops_per_split"], {"train": 135, "validation": 48})
        self.assertEqual(rep["verified_crops"], 0)
        self.assertFalse(rep["ready_for_3class_role_training"])
        self.assertFalse(rep["ready_for_4class_manager_training"])

        drafts = rep["draft_yolo_object_annotations"]
        self.assertEqual(drafts["total_images"], 144)
        self.assertEqual(drafts["total_boxes"], 1288)
        self.assertEqual(drafts["bad_coord_boxes"], 0)
        self.assertEqual(drafts["verification_status"], "UNVERIFIED_COCO_STARTER_DRAFTS_ONLY")

    def test_02_save_preserves_previous_verified_labels_and_validates(self):
        """Incremental saves preserve previous verified annotations and block invalid roles."""
        src_csv = "dataset/role_crops/role_labeling_sheet.csv"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_csv = os.path.join(tmp, "sheet.csv")
            shutil.copy2(src_csv, tmp_csv)

            with open(tmp_csv, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            cid1, cid2 = rows[0]["crop_id"], rows[1]["crop_id"]

            # Save crop 1 as WAITER
            r1 = save_role_annotation_updates(tmp_csv, [{"crop_id": cid1, "manual_role_label": "WAITER", "annotator_notes": "uniform"}])
            self.assertEqual(r1["verified_rows"], 1)

            # Save crop 2 as CUSTOMER -> crop 1 WAITER must stay preserved
            r2 = save_role_annotation_updates(tmp_csv, [{"crop_id": cid2, "manual_role_label": "CUSTOMER"}])
            self.assertEqual(r2["verified_rows"], 2)

            with open(tmp_csv, "r", encoding="utf-8") as f:
                after = {r["crop_id"]: r for r in csv.DictReader(f)}
            self.assertEqual(after[cid1]["manual_role_label"], "WAITER")
            self.assertEqual(after[cid1]["label_status"], "VERIFIED")
            self.assertEqual(after[cid2]["manual_role_label"], "CUSTOMER")

            # Invalid label and unknown crop_id fail explicitly
            with self.assertRaises(ValueError):
                save_role_annotation_updates(tmp_csv, [{"crop_id": cid1, "manual_role_label": "CHEF"}])
            with self.assertRaises(KeyError):
                save_role_annotation_updates(tmp_csv, [{"crop_id": "fake_crop_999", "manual_role_label": "CUSTOMER"}])

    def test_03_annotation_routes_and_rbac(self):
        """Verify /api/intelligence/annotations/* routes, RBAC, crop image & context frame handlers."""
        paths = {
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes if hasattr(r, "original_router")
            for sr in r.original_router.routes
        }
        for ep in (
            "/api/intelligence/annotations/crops",
            "/api/intelligence/annotations/save",
            "/api/intelligence/annotations/crop-image/{crop_id}",
            "/api/intelligence/annotations/context-frame/{crop_id}",
        ):
            self.assertIn(ep, paths)

        with self.assertRaises(HTTPException) as ctx401:
            get_current_user(credentials=None)
        self.assertEqual(ctx401.exception.status_code, 401)

        checker = require_role("owner", "manager")
        with self.assertRaises(HTTPException) as ctx403:
            checker(current_user={"username": "guest", "role": "guest"})
        self.assertEqual(ctx403.exception.status_code, 403)

        owner = {"username": "owner", "role": "owner", "full_name": "Owner"}
        resp = get_role_annotation_crops(video_id="ccvt7", status_filter=None, current_user=owner)
        self.assertEqual(resp["count"], 48)
        first_cid = resp["crops"][0]["crop_id"]

        img_resp = get_role_crop_image(first_cid)
        self.assertTrue(os.path.exists(img_resp.path))

        ctx_resp = get_role_crop_context_frame(first_cid)
        self.assertEqual(ctx_resp.media_type, "image/jpeg")
        self.assertGreater(len(ctx_resp.body), 5000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
