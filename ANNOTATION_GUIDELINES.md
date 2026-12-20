# DineSight AI — Phase 1 Annotation Guidelines (Objects & Person Roles)

**Purpose:** Standardized labeling instructions for creating clean, consistent ground-truth bounding boxes and role annotations before custom model fine-tuning (Phase E/F).  
**Target Taxonomy:** `CUSTOMER`, `WAITER`, `MANAGER`, `DINING_TABLE`, `CHAIR`, `TRAY`, `FOOD` (plus `UNKNOWN` policy for ambiguous humans).

---

## 1. Recommended Annotation Tools

Use **either** of these free/academic-friendly tools that export directly in **YOLO v8 (`.txt` normalized `class x_c y_c w h`)** and **COCO JSON**:

1. **CVAT (Computer Vision Annotation Tool — Recommended for CCTV Video Tracks)**  
   - *Why:* Supports video frame interpolation across sequential frames, drastically reducing bounding-box work on 15–30s CCTV clips while preserving track IDs (`track_id`).  
   - *Workflow:* Upload video → extract frames at **1–2 FPS** (avoid annotating every 50 FPS frame!) → label keyframes and interpolate → export `YOLO 1.1` / `CVAT for video`.
2. **Roboflow Annotate (Web UI)**  
   - *Why:* Fast browser-based labeling with direct `YOLOv8` YAML + folder export (`train/valid/test`).  
   - *Important Warning:* Turn **OFF** random image-level split in Roboflow; upload pre-split frames by complete video (`dataset/frames/train`, `validation`, `test`) so frames from the same video never leak across splits!

---

## 2. Priority Videos for Annotation

| Priority | Video(s) | Focus Classes | Notes |
| :---: | :--- | :--- | :--- |
| **1st** | `ccvt7.mp4`, `ccvt8.mp4`, `ccvt9.mp4` | `CUSTOMER`, `WAITER`, `DINING_TABLE`, `CHAIR`, `FOOD` | Clear visual contrast: burgundy-white uniformed waiters (cleaning table with bottle, taking orders with notepad) alongside seated customers |
| **2nd** | `cctv1.mp4` *(sampled clips)* | `CUSTOMER`, `WAITER`, `DINING_TABLE`, `CHAIR` | Busy multi-zone lobby + dining hall; hostess/staff at front podium vs waiting/seated guests |
| **3rd** | `ccvt2.mp4`, `ccvt5.mp4` | `CUSTOMER`, `DINING_TABLE`, `CHAIR`, `FOOD` | Held-out validation/test verification clips (`ccvt2` for test, `ccvt5` for val) |
| **4th** | `ccvt3.mp4`, `ccvt4.mp4`, `ccvt6.mp4`, `ccvt10.mp4` | `DINING_TABLE`, `CHAIR` | Empty restaurant negatives (`0` humans); verifies zero false-positive customer/waiter detections |

### Critical Dataset Gap: `MANAGER` Role
Inspection across all 10 uploaded videos showed **no clear, unambiguous `MANAGER` examples** (`cctv1` podium staff and `ccvt8` background staff are either hostess/waiters or too ambiguous to label definitively as manager).  
- **Do NOT guess or force-label a waiter/host as `MANAGER`.**  
- Until verified manager footage is collected (e.g., floor supervisor in distinct managerial blazer/attire overseeing POS, staff, or guest check-ins across multiple frames), either:
  1. Label ambiguous supervisors as `UNKNOWN`, **or**
  2. Supply 2–3 dedicated restaurant clips containing verified manager behavior before training a 3-role classifier.

---

## 3. Target Class Definitions & Bounding-Box Rules

Draw tight bounding boxes enclosing the **visible body/object** (include occluded torso/legs only when strongly inferred; never draw huge loose boxes covering adjacent tables).

### Class 0: `CUSTOMER`
- **Definition:** A guest/patron visiting the restaurant to order, wait for seating, dine, or leave.
- **Visual & Contextual Evidence Required:**
  - Seated at a dining table/booth/bar eating, drinking, conversing, or browsing a menu, **OR**
  - Waiting in lobby/entrance/counter in civilian attire, arriving/departing with personal bags/coats, ordering at POS rather than operating POS.
- **Never use as sole proof:** Simply being seated for 1 frame if wearing restaurant apron/uniform, or standing near a table briefly.

### Class 1: `WAITER` (Server / Busser)
- **Definition:** Service staff actively serving food/drinks, taking table orders, clearing/wiping tables, or carrying trays/menus for guests.
- **Visual & Contextual Evidence Required (Need ≥ 2 consistent cues across frames):**
  - Staff uniform / apron / matching collared work shirt (e.g. burgundy-white polo in `ccvt7`–`ccvt9`), **AND/OR**
  - Active service behavior across multiple frames: holding order notepad/tablet while leaning toward seated guests (`ccvt9`), wiping empty tables with cloth/spray bottle (`ccvt7`), carrying serving trays/plates between kitchen and dining tables, or operating staff podium/POS behind counter.
- **STRICT ANTI-SHORTCUT RULE:** **Never** label someone `WAITER` purely because they are standing next to a dining table! Standing guests waiting to sit, putting on coats, or talking to friends at a table are `CUSTOMER` (or `UNKNOWN` if ambiguous).

### Class 2: `MANAGER`
- **Definition:** Restaurant floor manager or shift supervisor overseeing operations, inspecting floor service, coaching staff, or handling register overrides/guest escalations.
- **Visual & Contextual Evidence Required:**
  - Distinct supervisory attire/badge/dress code differentiating them from both casual guests and aproned servers/kitchen staff, **AND**
  - Sustained supervisory behavior across multiple frames (interacting with podium/register + multiple staff members, greeting guests without carrying food trays).
- **STRICT ANTI-SHORTCUT RULE:** **Never** label someone `MANAGER` solely because they wear a suit or formal jacket (business guests at cafe tables in suits, such as in `1796713816471.mp4`, are `CUSTOMER`!).

### Excluded / Ambiguous Role Policy: `UNKNOWN`
- **When to Use `UNKNOWN` (during evaluation / crop role dataset tagging):**
  - Person is heavily occluded (> 60% body hidden, only head/back shoulder visible).
  - Person appears briefly (< 1.5s) walking in far background with no uniform/service context (`ccvt8` far counter).
  - Clothing and posture match neither clear guest nor clear uniformed staff.
- Note: In YOLO object detection training YAML, `UNKNOWN` people should either be tagged with an `ignore` mask or tracked strictly in a separate `role_classifier/` evaluation tag rather than corrupted into fake `CUSTOMER`/`WAITER` training boxes!

### Supporting Object Classes (3–6)
- **Class 3 — `DINING_TABLE`**: Physical table surface + base (tag each distinct table cleanly; distinguish from desk/shelf in non-restaurant videos).
- **Class 4 — `CHAIR`**: Dining chair, booth seat, or bar stool used by patrons.
- **Class 5 — `TRAY`**: Waiter serving tray or counter food tray (key secondary clue separating `WAITER` carrying food from patrons).
- **Class 6 — `FOOD` (`FOOD / SERVING_ITEM`)**: Plates, bowls, cups, wine glasses, or serving baskets on tables or carried by staff. *(In empty-restaurant frames with only folded napkins/flowers/empty condiment holders, keep `FOOD` unlabelled unless actual dishware/glassware is clearly visible.)*

---

## 4. Proposed YOLO Dataset Configuration Template (`dataset/annotations/dinesight_phase1.yaml`)

*(Template ready for Phase E/F once annotations exist — do not train until labels are populated and verified.)*

```yaml
# DineSight AI Phase 1 Custom Object & Role Detection Schema
path: ../dataset/frames
train: train/images
val: validation/images
test: test/images

names:
  0: customer
  1: waiter
  2: manager
  3: dining_table
  4: chair
  5: tray
  6: food
```

---

## 5. Quality Verification Checklist Before Training

1. Every video clip in `dataset/manifests/videos.json` has `"labels_verified": true` for its scene and occupancy tags.
2. All 4 non-restaurant videos (`office_01.mp4`, `shopping_01.mp4`, `waiting_room_01.mp4`, `public_indoor_01.mp4`) are supplied and readable.
3. No frames from the same video (and ideally no frames from the same `venue_group`) cross between `train` and `test`.
4. Minimum suggested starting annotation target for role prototyping: `>= 150–300` clean frames sampled across `ccvt7`, `ccvt8`, `ccvt9`, `cctv1`, and empty/non-restaurant negatives, with balanced bounding boxes and double-checked `WAITER` vs `CUSTOMER` labels.
