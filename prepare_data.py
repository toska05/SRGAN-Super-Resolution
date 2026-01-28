import os
import shutil
import random
from PIL import Image
from tqdm import tqdm
from pillow_heif import register_heif_opener

register_heif_opener()

DIR_UEC = 'raw_uec' 
DIR_MY = 'raw_my_photos'   
DEST_ROOT = 'dataset'     

UEC_LIMIT = 4500         
TARGET_SIZE = 256       
SPLIT_RATIO = (0.8, 0.1, 0.1) 

def prepare_full_dataset():

    for split in ['train', 'val', 'test']:
        path = os.path.join(DEST_ROOT, split)
        if os.path.exists(path):
            shutil.rmtree(path)
        os.makedirs(path)
    
    all_tasks = []

    if os.path.exists(DIR_UEC):
        uec_files = []
        for root, dirs, files in os.walk(DIR_UEC):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    uec_files.append(os.path.join(root, file))
        
        random.shuffle(uec_files)
        # uec_files = uec_files[:UEC_LIMIT]
        for f in uec_files:
            all_tasks.append({'path': f, 'type': 'uec'})

    if os.path.exists(DIR_MY):
        my_files = [os.path.join(DIR_MY, f) for f in os.listdir(DIR_MY) 
                    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.heic', '.heif'))]
        
        for f in my_files:
            all_tasks.append({'path': f, 'type': 'mine'})

    print(f"{len(all_tasks)} photos")
    random.shuffle(all_tasks)

    total = len(all_tasks)
    n_train = int(total * SPLIT_RATIO[0])
    n_val = int(total * SPLIT_RATIO[1])

    datasets = [
        ('train', all_tasks[:n_train]),
        ('val', all_tasks[n_train : n_train + n_val]),
        ('test', all_tasks[n_train + n_val:])
    ]

    global_idx = 0
    
    for split_name, task_list in datasets:
        dest_path = os.path.join(DEST_ROOT, split_name)
        
        for task in tqdm(task_list, desc=f"Generating {split_name}"):
            try:
                with Image.open(task['path']) as img:
                    img = img.convert('RGB')
                    w, h = img.size
                    
                    min_dim = min(w, h) 
                    
                    left = (w - min_dim) / 2
                    top = (h - min_dim) / 2
                    right = (w + min_dim) / 2
                    bottom = (h + min_dim) / 2
                    
                    img_square = img.crop((left, top, right, bottom))
                    
                    final_img = img_square.resize((TARGET_SIZE, TARGET_SIZE), Image.Resampling.LANCZOS)
                    
                    prefix = "uec" if task['type'] == 'uec' else "custom"
                    fname = f"{prefix}_{global_idx:05d}.jpg"
                    
                    final_img.save(os.path.join(dest_path, fname), quality=95)
                    global_idx += 1
                        
            except Exception as e:
                # print(f"Error with file {task['path']}: {e}")
                pass

if __name__ == "__main__":
    prepare_full_dataset()