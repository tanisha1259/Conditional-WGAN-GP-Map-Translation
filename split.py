import os
import cv2

def split_folder(input_dir, output_base):
    sketch_dir = os.path.join(output_base, "sketch")
    real_dir = os.path.join(output_base, "real")

    os.makedirs(sketch_dir, exist_ok=True)
    os.makedirs(real_dir, exist_ok=True)

    for img_name in os.listdir(input_dir):
        print("Reading:", img_name)   # 👈 ADD THIS
        path = os.path.join(input_dir, img_name)

        img = cv2.imread(path)
        if img is None:
            continue

        h, w, _ = img.shape
        mid = w // 2

        sketch = img[:, :mid]   # LEFT → map
        real = img[:, mid:]     # RIGHT → satellite

        sketch = cv2.resize(sketch, (64, 64))
        real = cv2.resize(real, (64, 64))

        cv2.imwrite(os.path.join(sketch_dir, img_name), sketch)
        cv2.imwrite(os.path.join(real_dir, img_name), real)

    print(f"✅ Done: {input_dir}")


# RUN
split_folder("maps/train", "data/train")
split_folder("maps/val", "data/val")