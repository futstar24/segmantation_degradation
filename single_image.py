import cv2
import torch
from transformers import AutoImageProcessor, SegformerForSemanticSegmentation
import numpy as np

image_name = "frankfurt/frankfurt_000000_000294"
image_path = f"data/cityscapes/leftImg8bit_trainvaltest/leftImg8bit/val/{image_name}_leftImg8bit.png"
image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError("Check image path")

image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

model_name = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
processor = AutoImageProcessor.from_pretrained(model_name)
model = SegformerForSemanticSegmentation.from_pretrained(model_name)
model.eval()

inputs = processor(images=image_rgb, return_tensors="pt")

with torch.inference_mode():
    outputs = model(**inputs)

prediction = processor.post_process_semantic_segmentation(
    outputs,
    target_sizes=[image_rgb.shape[:2]]
)[0]

print("Prediction shape:", prediction.shape)
print("Predicted class IDs:", torch.unique(prediction))

# Colors are RGB.
colors = np.array([
    [128, 64, 128],   # 0: road          — purple
    [244, 35, 232],   # 1: sidewalk      — bright pink
    [70, 70, 70],     # 2: building      — dark gray
    [102, 102, 156],  # 3: wall          — grayish lavender
    [190, 153, 153],  # 4: fence         — dusty pink
    [153, 153, 153],  # 5: pole          — light gray
    [250, 170, 30],   # 6: traffic light — orange
    [220, 220, 0],    # 7: traffic sign  — yellow
    [107, 142, 35],   # 8: vegetation    — olive green
    [152, 251, 152],  # 9: terrain       — pale green
    [70, 130, 180],   # 10: sky          — steel blue
    [220, 20, 60],    # 11: person       — crimson
    [255, 0, 0],      # 12: rider        — bright red
    [0, 0, 142],      # 13: car          — dark blue
    [0, 0, 70],       # 14: truck        — very dark blue
    [0, 60, 100],     # 15: bus          — dark blue-green
    [0, 80, 100],     # 16: train        — dark teal
    [0, 0, 230],      # 17: motorcycle   — bright blue
    [119, 11, 32],    # 18: bicycle      — burgundy
], dtype=np.uint8)

prediction_array = prediction.cpu().numpy()
segmentation_rgb = colors[prediction_array]

mask_path = f"data/cityscapes/gtFine_trainvaltest/gtFine/val/{image_name}_gtFine_labelIds.png"

ground_truth = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)

if ground_truth is None:
    raise FileNotFoundError(f"Could not load: {mask_path}")

print("Ground-truth shape:", ground_truth.shape)
print("Ground-truth label IDs:", np.unique(ground_truth))

assert ground_truth.shape == prediction_array.shape, \
    "Ground truth and prediction must have matching dimensions"

# Cityscapes label ID → model class ID
label_to_train_id = {
    7: 0,    # road
    8: 1,    # sidewalk
    11: 2,   # building
    12: 3,   # wall
    13: 4,   # fence
    17: 5,   # pole
    19: 6,   # traffic light
    20: 7,   # traffic sign
    21: 8,   # vegetation
    22: 9,   # terrain
    23: 10,  # sky
    24: 11,  # person
    25: 12,  # rider
    26: 13,  # car
    27: 14,  # truck
    28: 15,  # bus
    31: 16,  # train
    32: 17,  # motorcycle
    33: 18,  # bicycle
}

mapped_ground_truth = np.full(ground_truth.shape, 255, dtype=np.uint8)

for label_id, train_id in label_to_train_id.items():
    mapped_ground_truth[ground_truth == label_id] = train_id


print("Original IDs:", np.unique(ground_truth))
print("Mapped IDs:", np.unique(mapped_ground_truth))

classes_to_score = {
    "road": 0,
    "building": 2,
    "vegetation": 8,
}

# Exclude pixels without an evaluated ground-truth class.
valid_pixels = mapped_ground_truth != 255

for class_name, class_id in classes_to_score.items():
    predicted = (prediction_array == class_id) & valid_pixels
    actual = (mapped_ground_truth == class_id) & valid_pixels

    intersection = np.logical_and(predicted, actual).sum()
    union = np.logical_or(predicted, actual).sum()

    if union == 0:
        print(f"{class_name}: N/A (absent from prediction and ground truth)")
    else:
        iou = intersection / union
        print(f"{class_name} IoU: {iou:.4f} ({iou:.1%})")

segmentation_bgr = cv2.cvtColor(segmentation_rgb, cv2.COLOR_RGB2BGR)
overlay = cv2.addWeighted(image, 0.5, segmentation_bgr, 0.5, 0)

display_width = 900
display_height = round(image.shape[0] * display_width / image.shape[1])

cv2.imshow(
    "Segmentation",
    cv2.resize(segmentation_bgr, (display_width, display_height),
               interpolation=cv2.INTER_NEAREST)
)

cv2.imshow(
    "Overlay",
    cv2.resize(overlay, (display_width, display_height),
               interpolation=cv2.INTER_AREA)
)

# Color the ground truth; ignored pixels remain black.
ground_truth_rgb = np.zeros(
    (*mapped_ground_truth.shape, 3),
    dtype=np.uint8
)

valid_pixels = mapped_ground_truth != 255
ground_truth_rgb[valid_pixels] = colors[mapped_ground_truth[valid_pixels]]

ground_truth_bgr = cv2.cvtColor(
    ground_truth_rgb, cv2.COLOR_RGB2BGR
)

cv2.imshow(
    "Ground Truth",
    cv2.resize(
        ground_truth_bgr,
        (display_width, display_height),
        interpolation=cv2.INTER_NEAREST
    )
)

while True:
    key = cv2.waitKey(50) & 0xFF
    if key == ord("q"):
        break

cv2.destroyAllWindows()