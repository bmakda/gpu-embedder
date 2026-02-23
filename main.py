import boto3
import torch
import io
import uuid
import logging
import time
import os
import sys
from dotenv import load_dotenv
from PIL import Image
from pymongo import MongoClient, UpdateOne
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from transformers import AutoImageProcessor, AutoModel
import gc
from concurrent.futures import ThreadPoolExecutor
from botocore.config import Config
from tqdm import tqdm

# ==========================================
# 0. SETUP
# ==========================================
load_dotenv()

# --- Custom Logger for TQDM Compatibility ---
class TqdmLoggingHandler(logging.Handler):
    def __init__(self, level=logging.NOTSET):
        super().__init__(level)

    def emit(self, record):
        try:
            msg = self.format(record)
            tqdm.write(msg)
            self.flush()
        except Exception:
            self.handleError(record)

# Format: Date Time [Level] Message
formatter = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s')

# File Handler (Full logs)
file_handler = logging.FileHandler("plant_processing_gpu.log")
file_handler.setFormatter(formatter)

# Console Handler (TQDM safe)
tqdm_handler = TqdmLoggingHandler()
tqdm_handler.setFormatter(formatter)

logging.basicConfig(level=logging.INFO, handlers=[file_handler, tqdm_handler])
logger = logging.getLogger(__name__)

# --- CONFIGURATION ---
def get_env_or_fail(key, default=None):
    value = os.getenv(key, default)
    if value is None:
        logger.critical(f"Missing required environment variable: {key}")
        sys.exit(1)
    return value

AWS_ACCESS_KEY = get_env_or_fail('AWS_ACCESS_KEY_ID')
AWS_SECRET_KEY = get_env_or_fail('AWS_SECRET_ACCESS_KEY')
REGION = get_env_or_fail('AWS_REGION', 'us-east-1')
BUCKET = get_env_or_fail('S3_BUCKET_NAME')

MONGO_URI = get_env_or_fail('MONGO_URI', 'mongodb://localhost:27017/')
DB_NAME = get_env_or_fail('MONGO_DB_NAME')
COLLECTION_NAME = get_env_or_fail('MONGO_COLLECTION_NAME', 'plants')

QDRANT_URL = get_env_or_fail('QDRANT_URL', 'http://localhost:6333')
QDRANT_COLLECTION = get_env_or_fail('QDRANT_COLLECTION', 'plant_embeddings')

# --- TUNING FOR 2.4 MILLION IMAGES ---
# 1. KNOWN TOTAL: Set this to 2400000 so we don't waste time counting
KNOWN_TOTAL = int(os.getenv('KNOWN_TOTAL', '2400000')) 

# 2. BATCH SIZE: 64 is safe for T4 GPU. 
BATCH_SIZE = int(os.getenv('BATCH_SIZE', '64')) 

# 3. THREADS: 40 threads to keep the GPU fed (High IO)
DOWNLOAD_THREADS = 40 

limit_env = os.getenv('TEST_LIMIT')
TEST_LIMIT = int(limit_env) if limit_env and limit_env.lower() != 'none' else None

if torch.cuda.is_available():
    DEVICE = 'cuda'
    torch.backends.cudnn.benchmark = True 
    logger.info(f"🚀 GPU DETECTED: {torch.cuda.get_device_name(0)}")
else:
    DEVICE = 'cpu'
    logger.warning("⚠️ NO GPU DETECTED. Running in slow CPU mode.")

# ==========================================
# 1. INITIALIZATION
# ==========================================

# Connection Pool > Thread Count to prevent warnings
boto_config = Config(max_pool_connections=60, retries={'max_attempts': 3})
s3 = boto3.client(
    's3', 
    region_name=REGION, 
    aws_access_key_id=AWS_ACCESS_KEY, 
    aws_secret_access_key=AWS_SECRET_KEY,
    config=boto_config
)

mongo = MongoClient(MONGO_URI)
plants_col = mongo[DB_NAME][COLLECTION_NAME]

qdrant = QdrantClient(url=QDRANT_URL)

logger.info("Loading DINOv2 Model to GPU...")
try:
    processor = AutoImageProcessor.from_pretrained('facebook/dinov2-small')
    model = AutoModel.from_pretrained('facebook/dinov2-small')
    model.to(DEVICE)
    model.eval()
except Exception as e:
    logger.critical(f"Failed to load model: {e}")
    sys.exit(1)

if not qdrant.collection_exists(QDRANT_COLLECTION):
    logger.info(f"Creating collection {QDRANT_COLLECTION}...")
    qdrant.create_collection(QDRANT_COLLECTION, vectors_config=VectorParams(size=384, distance=Distance.COSINE))

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def parse_s3_key(key):
    try:
        parts = key.split('/')
        if len(parts) < 2: return None
        scientific_name = parts[0]
        filename = parts[-1]
        powo_id = filename.rsplit('_', 1)[0]
        return {
            "key": key,
            "scientific_name": scientific_name,
            "powo_id": powo_id
        }
    except Exception:
        return None

def download_image(item):
    try:
        resp = s3.get_object(Bucket=BUCKET, Key=item['key'])
        img_bytes = resp['Body'].read()
        image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        return item, image
    except Exception:
        # Return None so we can track failure
        return item, None

def process_batch_vectorized(batch_items, pbar_handle):
    # --- A. Mongo Filter (Minimize DB Hits) ---
    unique_pids = list(set(x['powo_id'] for x in batch_items))
    
    # Projection reduces network usage
    cursor = plants_col.find(
        {"powo_id": {"$in": unique_pids}}, 
        {"_id": 1, "powo_id": 1, "processed_s3_keys": 1}
    )
    
    plant_map = {}
    for doc in cursor:
        plant_map[doc['powo_id']] = {
            "mid": str(doc['_id']), 
            "done": set(doc.get('processed_s3_keys', []))
        }

    to_download = []
    skipped_count = 0
    
    for item in batch_items:
        pid = item['powo_id']
        # Condition: Plant exists AND Image not processed yet
        if pid in plant_map and item['key'] not in plant_map[pid]['done']:
            item['mongo_id'] = plant_map[pid]['mid']
            to_download.append(item)
        else:
            skipped_count += 1

    # Update pbar for skipped items
    if skipped_count > 0:
        pbar_handle.update(skipped_count)

    if not to_download:
        return

    # --- B. Parallel Download ---
    valid_images = []
    valid_items = []
    
    with ThreadPoolExecutor(max_workers=DOWNLOAD_THREADS) as executor:
        results = executor.map(download_image, to_download)
        for item, img in results:
            if img:
                valid_items.append(item)
                valid_images.append(img)
            else:
                pbar_handle.update(1) # Failed download counts as processed

    if not valid_images:
        return

    # --- C. Batch Inference ---
    try:
        inputs = processor(images=valid_images, return_tensors="pt")
        inputs = {k: v.to(DEVICE, non_blocking=True) for k, v in inputs.items()}
        
        with torch.no_grad():
            if DEVICE == 'cuda':
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(**inputs)
            else:
                outputs = model(**inputs)
        
        embeddings = outputs.last_hidden_state[:, 0, :].float().cpu().tolist()
        
    except Exception as e:
        logger.error(f"Batch Inference Failed: {e}")
        pbar_handle.update(len(valid_images))
        torch.cuda.empty_cache()
        return

    # --- D. Save Data ---
    points = []
    mongo_groups = {}

    for i, item in enumerate(valid_items):
        vector = embeddings[i]
        key = item['key']
        pid = item['powo_id']
        
        points.append(PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
            vector=vector,
            payload={
                "scientific_name": item['scientific_name'],
                "powo_id": pid,
                "mongo_id": item['mongo_id'],
                "s3_key": key
            }
        ))
        
        if pid not in mongo_groups: mongo_groups[pid] = []
        mongo_groups[pid].append(key)

    # Upsert Qdrant
    if points: 
        try:
            qdrant.upsert(QDRANT_COLLECTION, points)
        except Exception as e:
            logger.error(f"Qdrant Upsert Error: {e}")

    # Update Mongo
    if mongo_groups:
        bulk = []
        for pid, ks in mongo_groups.items():
            bulk.append(UpdateOne(
                {"powo_id": pid}, 
                {"$addToSet": {"processed_s3_keys": {"$each": ks}}}
            ))
        try:
            plants_col.bulk_write(bulk, ordered=False)
        except Exception as e:
            logger.error(f"Mongo Bulk Write Error: {e}")

    # Update Progress
    pbar_handle.update(len(points))

# ==========================================
# 3. MAIN LOOP
# ==========================================
def main():
    logger.info("Service Started.")
    plants_col.create_index("powo_id")
    
    # Use User Provided Total to start immediately
    total_files = TEST_LIMIT if TEST_LIMIT else KNOWN_TOTAL
    logger.info(f"🚀 Processing approx {total_files:,} images...")

    paginator = s3.get_paginator('list_objects_v2')
    batch_buffer = []
    
    # Progress Bar Settings
    # miniters=50 -> only updates screen every 50 items to save CPU
    with tqdm(total=total_files, unit="img", smoothing=0.05, miniters=50) as pbar:
        try:
            for page in paginator.paginate(Bucket=BUCKET):
                if 'Contents' not in page: continue
                
                for obj in page['Contents']:
                    key = obj['Key']
                    if key.endswith('/'): continue
                    
                    parsed = parse_s3_key(key)
                    if parsed:
                        batch_buffer.append(parsed)
                    else:
                        pbar.update(1) # Skip invalid

                    if len(batch_buffer) >= BATCH_SIZE:
                        process_batch_vectorized(batch_buffer, pbar)
                        batch_buffer = []
                        
                        # --- Memory Maintenance for Long Runs ---
                        # Every 5000 images, force clear VRAM to prevent fragmentation
                        if pbar.n > 0 and pbar.n % 5000 == 0:
                            gc.collect()
                            if DEVICE == 'cuda':
                                torch.cuda.empty_cache()

                    if TEST_LIMIT and pbar.n >= TEST_LIMIT:
                        logger.info("Test Limit Reached.")
                        return

            if batch_buffer:
                process_batch_vectorized(batch_buffer, pbar)
            
            logger.info("All S3 objects processed.")

        except KeyboardInterrupt:
            logger.info("Process interrupted by user.")
        except Exception as e:
            logger.error(f"Critical Loop Crash: {e}")

            
if __name__ == "__main__":
    main()