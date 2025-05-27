#!/usr/bin/env python3
"""
Load test for Weaviate with multilingual-e5-large model
Tests performance by adding 100 objects and measuring embeddings/second
"""
import requests
import time
import statistics
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration
WEAVIATE_HTTP_PORT = os.getenv("WEAVIATE_HTTP_PORT", "8091")
WEAVIATE_GRPC_PORT = os.getenv("WEAVIATE_GRPC_PORT", "50091")
TRANSFORMER_PORT = os.getenv("TRANSFORMER_PORT", "8092")

WEAVIATE_URL = f"http://localhost:{WEAVIATE_HTTP_PORT}"
TRANSFORMER_URL = f"http://localhost:{TRANSFORMER_PORT}"
NUM_OBJECTS = 100
CONCURRENT_REQUESTS = 5  # Number of parallel requests

# Sample multilingual texts for testing
SAMPLE_TEXTS = [
    # English
    "Artificial intelligence is revolutionizing the way we work and live.",
    "Machine learning algorithms can process vast amounts of data efficiently.",
    "Natural language processing enables computers to understand human language.",
    "Deep learning networks are inspired by the structure of the human brain.",
    "Computer vision technology allows machines to interpret visual information.",
    
    # French
    "L'intelligence artificielle révolutionne notre façon de travailler et de vivre.",
    "Les algorithmes d'apprentissage automatique peuvent traiter efficacement de vastes quantités de données.",
    "Le traitement du langage naturel permet aux ordinateurs de comprendre le langage humain.",
    "Les réseaux d'apprentissage profond s'inspirent de la structure du cerveau humain.",
    "La technologie de vision par ordinateur permet aux machines d'interpréter les informations visuelles.",
    
    # Spanish
    "La inteligencia artificial está revolucionando la forma en que trabajamos y vivimos.",
    "Los algoritmos de aprendizaje automático pueden procesar grandes cantidades de datos de manera eficiente.",
    "El procesamiento de lenguaje natural permite a las computadoras entender el lenguaje humano.",
    "Las redes de aprendizaje profundo se inspiran en la estructura del cerebro humano.",
    "La tecnología de visión por computadora permite a las máquinas interpretar información visual.",
    
    # German
    "Künstliche Intelligenz revolutioniert die Art, wie wir arbeiten und leben.",
    "Machine-Learning-Algorithmen können große Datenmengen effizient verarbeiten.",
    "Die Verarbeitung natürlicher Sprache ermöglicht es Computern, menschliche Sprache zu verstehen.",
    "Deep-Learning-Netzwerke sind von der Struktur des menschlichen Gehirns inspiriert.",
    "Computer-Vision-Technologie ermöglicht es Maschinen, visuelle Informationen zu interpretieren.",
    
    # Italian
    "L'intelligenza artificiale sta rivoluzionando il modo in cui lavoriamo e viviamo.",
    "Gli algoritmi di machine learning possono elaborare grandi quantità di dati in modo efficiente.",
    "L'elaborazione del linguaggio naturale consente ai computer di comprendere il linguaggio umano.",
    "Le reti di deep learning sono ispirate alla struttura del cervello umano.",
    "La tecnologia di computer vision consente alle macchine di interpretare informazioni visive.",
]


def detect_language(text):
    """Simple language detection based on sample texts"""
    if any(french_word in text.lower() for french_word in ['le', 'la', 'les', 'de', 'du', 'des', 'l\'', 'd\'']):
        return "French"
    elif any(spanish_word in text.lower() for spanish_word in ['el', 'la', 'los', 'las', 'de', 'del', 'en']):
        return "Spanish"
    elif any(german_word in text.lower() for german_word in ['der', 'die', 'das', 'und', 'von', 'zu']):
        return "German"
    elif any(italian_word in text.lower() for italian_word in ['il', 'la', 'le', 'gli', 'di', 'del']):
        return "Italian"
    else:
        return "English"

def add_single_object(doc_id, text, start_time):
    """Add a single object to Weaviate and measure time"""
    object_start = time.time()
    
    document = {
        "class": "LoadTestDoc",
        "properties": {
            "content": text,
            "language": detect_language(text),
            "timestamp": datetime.now().isoformat(),
            "doc_id": doc_id
        }
    }
    
    try:
        response = requests.post(f"{WEAVIATE_URL}/v1/objects", json=document)
        object_end = time.time()
        
        if response.status_code == 200:
            duration = object_end - object_start
            return {
                "success": True,
                "doc_id": doc_id,
                "duration": duration,
                "elapsed_from_start": object_end - start_time,
                "text_length": len(text)
            }
        else:
            return {
                "success": False,
                "doc_id": doc_id,
                "error": f"HTTP {response.status_code}: {response.text}",
                "duration": object_end - object_start,
                "elapsed_from_start": object_end - start_time
            }
    except Exception as e:
        object_end = time.time()
        return {
            "success": False,
            "doc_id": doc_id,
            "error": str(e),
            "duration": object_end - object_start,
            "elapsed_from_start": object_end - start_time
        }

def run_sequential_test():
    """Run sequential load test"""
    print(f"\n🔄 Running SEQUENTIAL load test with {NUM_OBJECTS} objects...")
    
    results = []
    start_time = time.time()
    
    for i in range(NUM_OBJECTS):
        text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
        result = add_single_object(i + 1, text, start_time)
        results.append(result)
        
        if (i + 1) % 10 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            print(f"   Progress: {i + 1}/{NUM_OBJECTS} objects ({rate:.2f} obj/sec)")
    
    end_time = time.time()
    return results, end_time - start_time

def run_concurrent_test():
    """Run concurrent load test"""
    print(f"\n⚡ Running CONCURRENT load test with {NUM_OBJECTS} objects ({CONCURRENT_REQUESTS} parallel)...")
    
    results = []
    start_time = time.time()
    
    with ThreadPoolExecutor(max_workers=CONCURRENT_REQUESTS) as executor:
        # Submit all tasks
        futures = []
        for i in range(NUM_OBJECTS):
            text = SAMPLE_TEXTS[i % len(SAMPLE_TEXTS)]
            future = executor.submit(add_single_object, i + 1, text, start_time)
            futures.append(future)
        
        # Collect results as they complete
        completed = 0
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            completed += 1
            
            if completed % 10 == 0:
                elapsed = time.time() - start_time
                rate = completed / elapsed
                print(f"   Progress: {completed}/{NUM_OBJECTS} objects ({rate:.2f} obj/sec)")
    
    end_time = time.time()
    return results, end_time - start_time

def analyze_results(results, total_time, test_name):
    """Analyze and display test results"""
    print(f"\n📊 {test_name} Results:")
    print("=" * 50)
    
    successful = [r for r in results if r['success']]
    failed = [r for r in results if not r['success']]
    
    print(f"Total objects: {len(results)}")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print(f"Success rate: {len(successful)/len(results)*100:.1f}%")
    
    if failed:
        print("\n❌ Failed requests:")
        for fail in failed[:5]:  # Show first 5 failures
            print(f"   Doc {fail['doc_id']}: {fail.get('error', 'Unknown error')}")
        if len(failed) > 5:
            print(f"   ... and {len(failed) - 5} more failures")
    
    if successful:
        durations = [r['duration'] for r in successful]
        
        print(f"\n⏱️  Timing Statistics:")
        print(f"Total time: {total_time:.2f} seconds")
        print(f"Average embeddings/second: {len(successful)/total_time:.2f}")
        print(f"Average time per object: {statistics.mean(durations):.3f} seconds")
        print(f"Median time per object: {statistics.median(durations):.3f} seconds")
        print(f"Min time per object: {min(durations):.3f} seconds")
        print(f"Max time per object: {max(durations):.3f} seconds")
        print(f"Std deviation: {statistics.stdev(durations):.3f} seconds")
        
        # Performance over time
        print(f"\n📈 Performance Timeline:")
        for i in range(0, len(successful), max(1, len(successful)//5)):
            obj = successful[i]
            rate_at_time = (i + 1) / obj['elapsed_from_start']
            print(f"   At {obj['elapsed_from_start']:.1f}s: {rate_at_time:.2f} obj/sec (doc {obj['doc_id']})")

def test_direct_transformer_performance():
    """Test the transformer service directly for comparison"""
    print("\n🧪 Testing direct transformer performance...")
    
    # Test single text processing
    test_text = SAMPLE_TEXTS[0]
    
    start_time = time.time()
    try:
        response = requests.post(
            f"{TRANSFORMER_URL}/vectors",
            json={"text": test_text},
            timeout=10
        )
        end_time = time.time()
        
        if response.status_code == 200:
            vectors = response.json()
            duration = end_time - start_time
            
            print(f"✅ Direct transformer single text processing:")
            print(f"   Processed 1 text in {duration:.4f} seconds")
            print(f"   Vector dimension: {len(vectors['vector'])}")
            print(f"   Sample vector (first 5 dims): {vectors['vector'][:5]}")
            
            # Return a rate based on this single text for comparison, though it's not a true batch rate
            return 1 / duration
        else:
            print(f"❌ Direct transformer test failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return None
    except Exception as e:
        print(f"❌ Direct transformer test error: {e}")
        return None

def main():
    """Run the complete load test suite"""
    print("🚀 Weaviate + multilingual-e5-large Load Test")
    print("=" * 50)
    
    
    # Test direct transformer performance
    direct_rate = test_direct_transformer_performance()
    
    # Run sequential test
    seq_results, seq_time = run_sequential_test()
    analyze_results(seq_results, seq_time, "SEQUENTIAL TEST")
    
    # Clear data for concurrent test (only delete, assume schema is created by setup script)
    print("\n🧹 Clearing data for concurrent test...")
    try:
        requests.delete(f"{WEAVIATE_URL}/v1/objects?class=LoadTestDoc")
        time.sleep(2)
    except requests.exceptions.RequestException as e:
        print(f"❌ Error clearing data: {e}")
    
    # Run concurrent test
    conc_results, conc_time = run_concurrent_test()
    analyze_results(conc_results, conc_time, "CONCURRENT TEST")
    
    # Summary comparison
    print(f"\n🏆 PERFORMANCE SUMMARY")
    print("=" * 50)
    
    seq_successful = len([r for r in seq_results if r['success']])
    conc_successful = len([r for r in conc_results if r['success']])
    
    seq_rate = seq_successful / seq_time
    conc_rate = conc_successful / conc_time
    
    print(f"Direct transformer rate: {direct_rate:.2f} embeddings/sec" if direct_rate else "Direct transformer: Failed")
    print(f"Sequential Weaviate rate: {seq_rate:.2f} objects/sec")
    print(f"Concurrent Weaviate rate: {conc_rate:.2f} objects/sec")
    print(f"Speedup (concurrent vs sequential): {conc_rate/seq_rate:.2f}x")
    
    if direct_rate:
        print(f"Weaviate overhead: {((direct_rate - conc_rate) / direct_rate * 100):.1f}%")
    
    print(f"\n💡 Recommendations:")
    if conc_rate > seq_rate * 1.5:
        print("   ✅ Concurrent processing provides significant benefits")
    else:
        print("   ⚠️  Consider tuning concurrent request settings")
    
    if direct_rate and conc_rate < direct_rate * 0.5:
        print("   ⚠️  High Weaviate overhead - consider batch processing")
    
    print(f"\n🎯 Your multilingual-e5-large setup processes ~{conc_rate:.1f} objects/second with embeddings!")

if __name__ == "__main__":
    main()
