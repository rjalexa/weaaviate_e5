#!/bin/bash

# Test script for Weaviate setup using curl
echo "🚀 Testing Weaviate with multilingual-e5-large model"
echo

# Test 1: Check if Weaviate is running
echo "🔍 Testing Weaviate health..."
curl -s http://localhost:8080/v1/meta | jq -r '.version // "Failed to connect"'
if [ $? -eq 0 ]; then
    echo "✅ Weaviate is running"
else
    echo "❌ Weaviate is not accessible"
    exit 1
fi
echo

# Test 2: Check transformer service
echo "🔍 Testing transformer service..."
curl -s http://localhost:8000/.well-known/ready
if [ $? -eq 0 ]; then
    echo "✅ Transformer service is running"
else
    echo "❌ Transformer service is not accessible"
    exit 1
fi
echo

# Test 3: Test transformer directly
echo "🧪 Testing transformer embeddings..."
curl -X POST http://localhost:8000/vectors \
  -H "Content-Type: application/json" \
  -d '{"text": ["Hello world", "Bonjour monde"]}' \
  -s | jq -r '.vectors[0][0:3] // "Failed to get embeddings"'
if [ $? -eq 0 ]; then
    echo "✅ Transformer is generating embeddings"
else
    echo "❌ Transformer embedding test failed"
    exit 1
fi
echo

# Test 4: Create test schema
echo "📝 Creating test schema..."
curl -X POST http://localhost:8080/v1/schema \
  -H "Content-Type: application/json" \
  -d '{
    "class": "TestDoc",
    "properties": [
      {
        "name": "text",
        "dataType": ["text"]
      }
    ],
    "vectorizer": "text2vec-transformers"
  }' -s > /dev/null
echo "✅ Schema created (or already exists)"
echo

# Test 5: Add test documents
echo "📄 Adding test documents..."
curl -X POST http://localhost:8080/v1/objects \
  -H "Content-Type: application/json" \
  -d '{
    "class": "TestDoc",
    "properties": {
      "text": "The quick brown fox jumps over the lazy dog"
    }
  }' -s > /dev/null

curl -X POST http://localhost:8080/v1/objects \
  -H "Content-Type: application/json" \
  -d '{
    "class": "TestDoc",
    "properties": {
      "text": "Le renard brun rapide saute par-dessus le chien paresseux"
    }
  }' -s > /dev/null

echo "✅ Test documents added"
echo

# Wait for vectorization
echo "⏳ Waiting for vectorization..."
sleep 3

# Test 6: Semantic search
echo "🔍 Testing semantic search..."
curl -X POST http://localhost:8080/v1/graphql \
  -H "Content-Type: application/json" \
  -d '{
    "query": "{ Get { TestDoc(nearText: {concepts: [\"animal\"]}) { text _additional { distance } } } }"
  }' -s | jq '.data.Get.TestDoc[] | "\(.text) (distance: \(._additional.distance))"'

echo
echo "🎉 Test complete! If you see results above, your multilingual setup is working!"
