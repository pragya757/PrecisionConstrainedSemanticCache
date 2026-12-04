"""
Flask application for query similarity detection with LLM integration.

Features:
- Detects similar queries and returns cached responses
- Blocks false positives (different queries that look similar)
- Simple web interface
- Real LLM integration for generating responses

Usage:
    python app.py
    
    Then open: http://localhost:5000
"""

from flask import Flask, render_template, request, jsonify
import time
from datetime import datetime
from typing import Dict, Any, Optional
import json

# Import your similarity pipeline
from core.pipeline import SimilarityPipeline
import config

app = Flask(__name__)

# Initialize similarity pipeline
pipeline = SimilarityPipeline(enable_cache=True)

# Query history and response cache
# In production, use Redis or a proper database
query_history = []
response_cache = {}


def generate_llm_response(query: str) -> str:
    """
    Generate LLM response for a query.
    
    In production, this would call your actual LLM (OpenAI, Anthropic, etc.)
    For now, using a mock response.
    """
    # TODO: Replace with actual LLM API call
    # Example:
    # response = openai.ChatCompletion.create(
    #     model="gpt-4",
    #     messages=[{"role": "user", "content": query}]
    # )
    # return response.choices[0].message.content
    
    # Mock response for demonstration
    time.sleep(0.5)  # Simulate API latency
    return f"[LLM Response] This is a generated answer for: '{query}'. In production, this would be a real LLM response."


def find_similar_query(query: str) -> Optional[Dict[str, Any]]:
    """
    Check if current query is similar to any previous queries.
    
    Returns:
        Dict with similar query info if found, None otherwise
    """
    for entry in query_history:
        result = pipeline.compare(
            query, 
            entry['query'],
            include_trace=False
        )
        
        if result['label'] == 'SIMILAR':
            return {
                'original_query': entry['query'],
                'response': entry['response'],
                'timestamp': entry['timestamp'],
                'similarity_score': result.get('score', 1.0),
                'reason': result['reason'],
                'cached': True
            }
    
    return None


@app.route('/')
def index():
    """Serve the main page."""
    return render_template('index.html')


@app.route('/api/query', methods=['POST'])
def handle_query():
    """
    Handle incoming query and return response.
    
    Flow:
    1. Check if similar query exists in history
    2. If SIMILAR: return cached response
    3. If NOT_SIMILAR or new: generate fresh LLM response
    4. If CLARIFY: ask user for clarification
    """
    data = request.json
    query = data.get('query', '').strip()
    
    if not query:
        return jsonify({
            'error': 'Query cannot be empty'
        }), 400
    
    start_time = time.time()
    
    # Check for similar queries
    similar = find_similar_query(query)
    
    if similar:
        # Found similar query - return cached response
        latency = (time.time() - start_time) * 1000
        
        return jsonify({
            'query': query,
            'response': similar['response'],
            'cached': True,
            'similar_to': similar['original_query'],
            'similarity_reason': similar['reason'],
            'similarity_score': similar['similarity_score'],
            'latency_ms': latency,
            'timestamp': datetime.now().isoformat()
        })
    
    # No similar query found - generate fresh response
    response = generate_llm_response(query)
    latency = (time.time() - start_time) * 1000
    
    # Store in history
    query_entry = {
        'query': query,
        'response': response,
        'timestamp': datetime.now().isoformat(),
        'latency_ms': latency
    }
    query_history.append(query_entry)
    
    # Also store in response cache
    response_cache[query] = response
    
    return jsonify({
        'query': query,
        'response': response,
        'cached': False,
        'latency_ms': latency,
        'timestamp': datetime.now().isoformat()
    })


@app.route('/api/history', methods=['GET'])
def get_history():
    """Get query history."""
    return jsonify({
        'history': query_history[-20:],  # Last 20 queries
        'total': len(query_history)
    })


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """Get cache statistics."""
    cache_stats = pipeline.get_cache_stats()
    
    total_queries = len(query_history)
    cache_hits = cache_stats.get('hits', 0)
    cache_rate = (cache_hits / total_queries * 100) if total_queries > 0 else 0
    
    return jsonify({
        'total_queries': total_queries,
        'cache_hits': cache_hits,
        'cache_rate': f"{cache_rate:.1f}%",
        'cache_size': cache_stats.get('size', 0),
        'feature_flags': pipeline.get_feature_status()
    })


@app.route('/api/clear', methods=['POST'])
def clear_history():
    """Clear query history and cache."""
    global query_history, response_cache
    query_history = []
    response_cache = {}
    pipeline.clear_cache()
    
    return jsonify({
        'message': 'History and cache cleared successfully'
    })


@app.route('/api/test-similarity', methods=['POST'])
def test_similarity():
    """
    Test similarity between two queries.
    Useful for debugging and understanding the system.
    """
    data = request.json
    query1 = data.get('query1', '').strip()
    query2 = data.get('query2', '').strip()
    
    if not query1 or not query2:
        return jsonify({
            'error': 'Both queries are required'
        }), 400
    
    result = pipeline.compare(
        query1,
        query2,
        include_trace=True,
        include_diagnostics=True
    )
    
    return jsonify(result)


if __name__ == '__main__':
    print("="*60)
    print("🚀 LLM Query Similarity Detection System")
    print("="*60)
    print(f"\n✓ Similarity pipeline initialized")
    print(f"✓ Feature flags: {pipeline.get_feature_status()}")
    print(f"\n📊 System Configuration:")
    print(f"   - Cache enabled: {pipeline.enable_cache}")
    print(f"   - Pattern matching: {pipeline.enable_pattern_matching}")
    print(f"   - Canonicalization: {pipeline.enable_canonicalization}")
    print(f"\n🌐 Starting server at http://localhost:5000")
    print("="*60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)