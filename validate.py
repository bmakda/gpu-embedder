import os
import random
import requests
import json
from pymongo import MongoClient
from dotenv import load_dotenv

load_dotenv()

# Config
MONGO_URI = os.getenv('MONGO_URI', 'mongodb://localhost:27017/')
DB_NAME = os.getenv('MONGO_DB_NAME')
COLLECTION_NAME = os.getenv('MONGO_COLLECTION_NAME', 'plants')
QDRANT_URL = os.getenv('QDRANT_URL', 'http://localhost:6333').rstrip('/')
QDRANT_COLLECTION = os.getenv('QDRANT_COLLECTION', 'plant_embeddings')

def verify_raw():
    print("\n🔍 STARTING RAW DATA VERIFICATION (No Library)...")

    # 1. Check MongoDB
    print("   Checking MongoDB...")
    try:
        mongo = MongoClient(MONGO_URI)
        mongo_count = mongo[DB_NAME][COLLECTION_NAME].count_documents({"processed_s3_keys": {"$exists": True, "$not": {"$size": 0}}})
        print(f"✅ MongoDB Plants (Species): {mongo_count:,}")
    except Exception as e:
        print(f"❌ MongoDB Error: {e}")
        return

    # 2. Check Qdrant (via HTTP API)
    print("   Checking Qdrant (REST API)...")
    try:
        url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}"
        resp = requests.get(url)
        
        if resp.status_code == 200:
            data = resp.json()
            # Handle different API response structures
            if 'result' in data:
                q_count = data['result']['points_count']
            else:
                q_count = data.get('points_count', 0)
                
            print(f"✅ Qdrant Vectors (Images):  {q_count:,}")
        else:
            print(f"❌ Qdrant Error: API returned {resp.status_code}")
            print(resp.text)
            return
            
    except Exception as e:
        print(f"❌ Connection Failed: {e}")
        return

    # 3. Test Search (via HTTP API)
    print("\n🧪 Running Test Vector Search (Direct HTTP)...")
    dummy_vector = [random.random() for _ in range(384)]
    
    search_payload = {
        "vector": dummy_vector,
        "limit": 3,
        "with_payload": True
    }
    
    try:
        search_url = f"{QDRANT_URL}/collections/{QDRANT_COLLECTION}/points/search"
        resp = requests.post(search_url, json=search_payload)
        
        if resp.status_code == 200:
            results = resp.json().get('result', [])
            if results:
                print(f"✅ Search Successful! Found {len(results)} results.")
                print(f"   Top Score: {results[0]['score']:.4f}")
                print(f"   Sample ID: {results[0]['id']}")
                print(f"   Scientific Name: {results[0]['payload'].get('scientific_name', 'N/A')}")
            else:
                print("❌ Search returned 0 results.")
        else:
            print(f"❌ Search Failed: API returned {resp.status_code}")
            print(resp.text)

    except Exception as e:
        print(f"❌ Search Request Failed: {e}")

if __name__ == "__main__":
    verify_raw()