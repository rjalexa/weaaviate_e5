#!/usr/bin/env python3
"""
Test script for Weaviate with multilingual-e5-large model
"""
import requests
import time

# Configuration
WEAVIATE_URL = "http://localhost:8080"
TRANSFORMER_URL = "http://localhost:8000"

def test_services_health():
    """Test if both services are running and healthy"""
    print("🔍 Testing service health...")
    
    # Test Weaviate
    try:
        response = requests.get(f"{WEAVIATE_URL}/v1/meta")
        if response.status_code == 200:
            print("✅ Weaviate is running")
            meta = response.json()
            print(f"   Version: {meta.get('version', 'Unknown')}")
        else:
            print(f"❌ Weaviate health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to Weaviate: {e}")
        return False
    
    # Test Transformer service
    try:
        response = requests.get(f"{TRANSFORMER_URL}/.well-known/ready")
        if response.status_code in [200, 204]:
            print("✅ Transformer service is running")
        else:
            print(f"❌ Transformer service health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to Transformer service: {e}")
        return False
    
    return True

def test_transformer_direct():
    """Test the transformer service directly"""
    print("\n🧪 Testing transformer service directly...")
    
    test_text = "Hello, how are you?"
    
    payload = {
        "text": test_text
    }
    
    try:
        response = requests.post(f"{TRANSFORMER_URL}/vectors", json=payload)
        if response.status_code == 200:
            vectors = response.json()
            print(f"✅ Got embedding for a single text")
            print(f"   Vector dimension: {len(vectors['vector'])}")
            print(f"   Sample vector (first 5 dims): {vectors['vector'][:5]}")
            return True
        else:
            print(f"❌ Transformer request failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Transformer request error: {e}")
        return False

def create_schema(schema_definition):
    """Helper function to create a schema in Weaviate"""
    class_name = schema_definition["class"]
    print(f"\n📝 Creating schema for class '{class_name}'...")
    try:
        response = requests.post(f"{WEAVIATE_URL}/v1/schema", json=schema_definition)
        if response.status_code == 200:
            print(f"✅ Schema for '{class_name}' created successfully")
            return True
        elif response.status_code == 422:
            print(f"ℹ️  Schema for '{class_name}' already exists (that's okay)")
            return True
        else:
            print(f"❌ Schema creation failed for '{class_name}': {response.status_code}")
            print(f"   Response: {response.text}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Schema creation error for '{class_name}': {e}")
        return False

def create_article_schema():
    """Create the Article schema in Weaviate"""
    article_schema = {
        "class": "Article",
        "description": "A test article class",
        "properties": [
            {
                "name": "title",
                "dataType": ["text"],
                "description": "The title of the article"
            },
            {
                "name": "content",
                "dataType": ["text"],
                "description": "The content of the article"
            },
            {
                "name": "language",
                "dataType": ["text"],
                "description": "The language of the article"
            }
        ],
        "vectorizer": "text2vec-transformers",
        "moduleConfig": {
            "text2vec-transformers": {
                "poolingStrategy": "masked_mean",
                "vectorizeClassName": False
            }
        }
    }
    return create_schema(article_schema)

def create_load_test_doc_schema():
    """Create the LoadTestDoc schema in Weaviate"""
    load_test_doc_schema = {
        "class": "LoadTestDoc",
        "description": "Load test document class",
        "properties": [
            {
                "name": "content",
                "dataType": ["text"],
                "description": "The content of the document"
            },
            {
                "name": "language",
                "dataType": ["text"],
                "description": "The language of the document"
            },
            {
                "name": "timestamp",
                "dataType": ["text"],
                "description": "When the document was created"
            },
            {
                "name": "doc_id",
                "dataType": ["int"],
                "description": "Document ID for tracking"
            }
        ],
        "vectorizer": "text2vec-transformers",
        "moduleConfig": {
            "text2vec-transformers": {
                "poolingStrategy": "masked_mean",
                "vectorizeClassName": False
            }
        }
    }
    return create_schema(load_test_doc_schema)

def add_test_data():
    """Add multilingual test data"""
    print("\n📄 Adding multilingual test data...")
    
    test_articles = [
        {
            "title": "Artificial Intelligence",
            "content": "Artificial intelligence is transforming the world through machine learning and deep learning technologies.",
            "language": "English"
        },
        {
            "title": "Intelligence Artificielle",
            "content": "L'intelligence artificielle transforme le monde grâce aux technologies d'apprentissage automatique et d'apprentissage profond.",
            "language": "French"
        },
        {
            "title": "Inteligencia Artificial",
            "content": "La inteligencia artificial está transformando el mundo a través de tecnologías de aprendizaje automático y aprendizaje profundo.",
            "language": "Spanish"
        },
        {
            "title": "Künstliche Intelligenz",
            "content": "Künstliche Intelligenz verändert die Welt durch maschinelles Lernen und Deep-Learning-Technologien.",
            "language": "German"
        }
    ]
    
    success_count = 0
    for article in test_articles:
        try:
            response = requests.post(
                f"{WEAVIATE_URL}/v1/objects",
                json={
                    "class": "Article",
                    "properties": article
                }
            )
            if response.status_code == 200:
                success_count += 1
                print(f"✅ Added: {article['title']}")
            else:
                print(f"❌ Failed to add {article['title']}: {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"❌ Error adding {article['title']}: {e}")
    
    print(f"📊 Successfully added {success_count}/{len(test_articles)} articles")
    return success_count > 0

def test_semantic_search():
    """Test semantic search across languages"""
    print("\n🔍 Testing semantic search...")
    
    search_queries = [
        "machine learning technology",
        "apprentissage automatique",  # French for machine learning
        "tecnología de aprendizaje"   # Spanish for learning technology
    ]
    
    for query in search_queries:
        print(f"\n   Searching for: '{query}'")
        
        graphql_query = {
            "query": f"""
            {{
                Get {{
                    Article(
                        nearText: {{
                            concepts: ["{query}"]
                        }}
                        limit: 2
                    ) {{
                        title
                        language
                        _additional {{
                            distance
                        }}
                    }}
                }}
            }}
            """
        }
        
        try:
            response = requests.post(f"{WEAVIATE_URL}/v1/graphql", json=graphql_query)
            if response.status_code == 200:
                result = response.json()
                articles = result.get('data', {}).get('Get', {}).get('Article', [])
                
                if articles:
                    print("   Results:")
                    for article in articles:
                        distance = article['_additional']['distance']
                        print(f"     - {article['title']} ({article['language']}) - Distance: {distance:.4f}")
                else:
                    print("   No results found")
            else:
                print(f"   ❌ Search failed: {response.status_code}")
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Search error: {e}")

def main():
    """Run all tests"""
    print("🚀 Testing Weaviate with multilingual-e5-large model\n")
    
    # Wait a moment for services to be ready
    print("⏳ Waiting for services to be ready...")
    time.sleep(5)
    
    # Run tests in sequence
    if not test_services_health():
        print("\n❌ Services are not healthy. Please check your docker-compose setup.")
        return
    
    if not test_transformer_direct():
        print("\n❌ Transformer service is not working properly.")
        return
    
    if not create_article_schema():
        print("\n❌ Could not create Article schema.")
        return
    
    if not create_load_test_doc_schema():
        print("\n❌ Could not create LoadTestDoc schema.")
        return
    
    if not add_test_data():
        print("\n❌ Could not add test data.")
        return
    
    # Wait a moment for vectorization to complete
    print("\n⏳ Waiting for vectorization to complete...")
    time.sleep(3)
    
    test_semantic_search()
    
    print("\n🎉 Testing complete! If you see search results above, your setup is working correctly.")

if __name__ == "__main__":
    main()
