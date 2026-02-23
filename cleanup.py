import os
import sys
import logging
from dotenv import load_dotenv
from pymongo import MongoClient
from qdrant_client import QdrantClient

# ==========================================
# SETUP
# ==========================================
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

# Config
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/')
DB_NAME = os.getenv('MONGO_DB_NAME')
COLLECTION_NAME = os.getenv('MONGO_COLLECTION_NAME', 'plants')

QDRANT_URL = os.getenv('QDRANT_URL', 'http://localhost:6333')
QDRANT_COLLECTION = os.getenv('QDRANT_COLLECTION', 'plant_embeddings')

def cleanup():
    print("\n" + "="*50)
    print("   ⚠️  DANGER ZONE: CLEANUP SCRIPT ⚠️")
    print("="*50)
    print(f"1. QDRANT: Delete collection '{QDRANT_COLLECTION}' (All vectors lost)")
    print(f"2. MONGO:  Unset 'processed_s3_keys' in '{DB_NAME}.{COLLECTION_NAME}'")
    print("   (Note: This preserves plant metadata but resets download status)")
    print("-" * 50)
    
    confirm = input("Type 'DELETE' to confirm and start fresh: ")
    
    if confirm != "DELETE":
        print("❌ Aborted. No changes made.")
        sys.exit(0)

    # ------------------------------------------
    # 1. Clean Qdrant
    # ------------------------------------------
    try:
        logger.info("Connecting to Qdrant...")
        qdrant = QdrantClient(url=QDRANT_URL)
        
        if qdrant.collection_exists(QDRANT_COLLECTION):
            qdrant.delete_collection(QDRANT_COLLECTION)
            logger.info(f"✅ Qdrant collection '{QDRANT_COLLECTION}' DELETED.")
        else:
            logger.info(f"Qdrant collection '{QDRANT_COLLECTION}' not found. Skipping.")
            
    except Exception as e:
        logger.error(f"❌ Qdrant Cleanup Failed: {e}")

    # ------------------------------------------
    # 2. Clean MongoDB
    # ------------------------------------------
    try:
        logger.info("Connecting to MongoDB...")
        mongo = MongoClient(MONGO_URI)
        col = mongo[DB_NAME][COLLECTION_NAME]
        
        # Only remove the specific tracking field, do not delete the documents!
        logger.info("Removing 'processed_s3_keys' field from all documents...")
        result = col.update_many(
            {}, 
            {"$unset": {"processed_s3_keys": ""}}
        )
        
        logger.info(f"✅ MongoDB Cleaned. Tracking reset on {result.modified_count} documents.")
        
    except Exception as e:
        logger.error(f"❌ MongoDB Cleanup Failed: {e}")

    print("\n✨ System is fresh. You can run the main script now.")

if __name__ == "__main__":
    cleanup()