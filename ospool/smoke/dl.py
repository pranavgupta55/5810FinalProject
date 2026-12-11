from huggingface_hub import snapshot_download
import sys
R="/Users/pranavgupta/Desktop/Sem3/5810/FinalProject/ospool/weights/"
for repo,d in [("ustc-community/dfine-nano-coco","dfine-nano-coco"),("harshaljanjani/DEIMv2_HGNetv2_PICO_COCO_Transformers","deimv2-pico-coco")]:
    print(snapshot_download(repo, local_dir=R+d))
