# model_download.py
from huggingface_hub import snapshot_download

REPO_ID = "OpenVINO/Phi-3.5-vision-instruct-fp16-ov"
LOCAL_DIR = "vision_model"

if __name__ == "__main__":
    print(f"Downloading {REPO_ID} to {LOCAL_DIR} ...")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=LOCAL_DIR,
        local_dir_use_symlinks=False,  # makes a real copy, easier to move around
    )
    print("Done ✅")
