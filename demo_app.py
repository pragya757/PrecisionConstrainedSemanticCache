"""
Query Similarity Demo - Professional Chatbot Interface
Demonstrates LLM call optimization through intelligent caching.

Run: python demo_app.py
Then open: http://localhost:5000
"""

from flask import Flask, render_template_string, request, jsonify
from core.pipeline import SimilarityPipeline
import time
from datetime import datetime

app = Flask(__name__)

# Initialize pipeline with caching
pipeline = SimilarityPipeline(enable_cache=True)

# Query history for comparison
query_history = []

# Statistics
stats = {
    'total_queries': 0,
    'cache_hits': 0,
    'cache_misses': 0,
    'llm_calls_made': 0,
    'llm_calls_saved': 0,
    'start_time': datetime.now()
}

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Query Similarity System</title>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }
        
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: #f5f5f5;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }
        
        .header {
            background: white;
            padding: 20px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .header h1 {
            font-size: 1.5em;
            color: #333;
            font-weight: 600;
        }
        
        .header-stats {
            display: flex;
            gap: 30px;
            font-size: 0.9em;
        }
        
        .stat-item {
            text-align: center;
        }
        
        .stat-value {
            font-size: 1.8em;
            font-weight: 700;
            color: #2563eb;
        }
        
        .stat-label {
            color: #666;
            font-size: 0.85em;
            margin-top: 2px;
        }
        
        .main-container {
            flex: 1;
            display: flex;
            max-width: 1200px;
            width: 100%;
            margin: 0 auto;
            overflow: hidden;
        }
        
        .chat-section {
            flex: 1;
            display: flex;
            flex-direction: column;
            background: white;
            margin: 20px;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        
        .chat-header {
            padding: 15px 20px;
            border-bottom: 1px solid #e5e5e5;
            font-weight: 600;
            color: #333;
        }
        
        .messages-container {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            display: flex;
            flex-direction: column;
            gap: 15px;
        }
        
        .message {
            max-width: 70%;
            padding: 12px 16px;
            border-radius: 12px;
            line-height: 1.5;
        }
        
        .message-user {
            align-self: flex-end;
            background: #2563eb;
            color: white;
        }
        
        .message-system {
            align-self: flex-start;
            background: #f3f4f6;
            color: #333;
        }
        
        .message-info {
            align-self: center;
            background: white;
            border: 1px solid #e5e5e5;
            padding: 10px 16px;
            font-size: 0.9em;
            color: #666;
            border-radius: 6px;
            max-width: 80%;
        }
        
        .cache-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75em;
            font-weight: 600;
            margin-left: 8px;
        }
        
        .cache-hit {
            background: #dcfce7;
            color: #166534;
        }
        
        .cache-miss {
            background: #fef3c7;
            color: #92400e;
        }
        
        .input-container {
            padding: 20px;
            border-top: 1px solid #e5e5e5;
            background: white;
        }
        
        .input-wrapper {
            display: flex;
            gap: 10px;
        }
        
        .input-wrapper input {
            flex: 1;
            padding: 12px 16px;
            border: 1px solid #d1d5db;
            border-radius: 8px;
            font-size: 15px;
            outline: none;
            transition: border-color 0.2s;
        }
        
        .input-wrapper input:focus {
            border-color: #2563eb;
        }
        
        .input-wrapper button {
            padding: 12px 24px;
            background: #2563eb;
            color: white;
            border: none;
            border-radius: 8px;
            font-size: 15px;
            font-weight: 600;
            cursor: pointer;
            transition: background 0.2s;
        }
        
        .input-wrapper button:hover {
            background: #1d4ed8;
        }
        
        .input-wrapper button:disabled {
            background: #9ca3af;
            cursor: not-allowed;
        }
        
        .examples-section {
            margin-top: 10px;
            font-size: 0.85em;
            color: #666;
        }
        
        .example-chip {
            display: inline-block;
            padding: 4px 10px;
            background: #f3f4f6;
            border-radius: 12px;
            margin: 5px 5px 0 0;
            cursor: pointer;
            transition: background 0.2s;
        }
        
        .example-chip:hover {
            background: #e5e7eb;
        }
        
        .insights-panel {
            width: 300px;
            background: white;
            margin: 20px 20px 20px 0;
            border-radius: 8px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
            display: flex;
            flex-direction: column;
        }
        
        .panel-header {
            padding: 15px 20px;
            border-bottom: 1px solid #e5e5e5;
            font-weight: 600;
            color: #333;
        }
        
        .panel-content {
            flex: 1;
            padding: 20px;
            overflow-y: auto;
        }
        
        .metric-row {
            display: flex;
            justify-content: space-between;
            padding: 12px 0;
            border-bottom: 1px solid #f3f4f6;
        }
        
        .metric-row:last-child {
            border-bottom: none;
        }
        
        .metric-label {
            color: #666;
            font-size: 0.9em;
        }
        
        .metric-value {
            font-weight: 600;
            color: #333;
        }
        
        .efficiency-indicator {
            margin-top: 20px;
            padding: 15px;
            background: #f0fdf4;
            border-radius: 6px;
            border-left: 3px solid #22c55e;
        }
        
        .efficiency-label {
            color: #166534;
            font-size: 0.85em;
            margin-bottom: 5px;
        }
        
        .efficiency-value {
            font-size: 2em;
            font-weight: 700;
            color: #16a34a;
        }
        
        .loading-dots {
            display: none;
            padding: 12px 16px;
            align-self: flex-start;
            background: #f3f4f6;
            border-radius: 12px;
        }
        
        .loading-dots.show {
            display: block;
        }
        
        .dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #9ca3af;
            margin: 0 2px;
            animation: bounce 1.4s infinite ease-in-out both;
        }
        
        .dot:nth-child(1) { animation-delay: -0.32s; }
        .dot:nth-child(2) { animation-delay: -0.16s; }
        
        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
        }
        
        @media (max-width: 768px) {
            .main-container {
                flex-direction: column;
            }
            
            .insights-panel {
                width: auto;
                margin: 0 20px 20px 20px;
            }
            
            .header-stats {
                display: none;
            }
        }
    </style>
</head>
<body>
    <div class="header">
        <h1>Query Similarity System</h1>
        <div class="header-stats">
            <div class="stat-item">
                <div class="stat-value" id="headerTotal">0</div>
                <div class="stat-label">Queries</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="headerSaved">0</div>
                <div class="stat-label">LLM Calls Saved</div>
            </div>
            <div class="stat-item">
                <div class="stat-value" id="headerRate">0%</div>
                <div class="stat-label">Efficiency</div>
            </div>
        </div>
    </div>
    
    <div class="main-container">
        <div class="chat-section">
            <div class="chat-header">
                Query Analysis
            </div>
            
            <div class="messages-container" id="messagesContainer">
                <div class="message-info">
                    Welcome! Ask a question to see how the system optimizes LLM calls through intelligent caching.
                </div>
            </div>
            
            <div class="input-container">
                <div class="input-wrapper">
                    <input 
                        type="text" 
                        id="queryInput" 
                        placeholder="Type your query here..."
                        onkeypress="if(event.key==='Enter') sendQuery()"
                    />
                    <button id="sendBtn" onclick="sendQuery()">Send</button>
                </div>
                <div class="examples-section">
                    Try: 
                    <span class="example-chip" onclick="setQuery('What is artificial intelligence?')">What is AI?</span>
                    <span class="example-chip" onclick="setQuery('Define machine learning')">Define ML</span>
                    <span class="example-chip" onclick="setQuery('Who is Elon Musk?')">Who is Elon Musk?</span>
                </div>
            </div>
        </div>
        
        <div class="insights-panel">
            <div class="panel-header">
                Live Metrics
            </div>
            <div class="panel-content">
                <div class="metric-row">
                    <span class="metric-label">Total Queries</span>
                    <span class="metric-value" id="metricTotal">0</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Cache Hits</span>
                    <span class="metric-value" id="metricHits">0</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">Cache Misses</span>
                    <span class="metric-value" id="metricMisses">0</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">LLM Calls Made</span>
                    <span class="metric-value" id="metricCalls">0</span>
                </div>
                <div class="metric-row">
                    <span class="metric-label">LLM Calls Saved</span>
                    <span class="metric-value" id="metricSaved">0</span>
                </div>
                
                <div class="efficiency-indicator">
                    <div class="efficiency-label">Optimization Rate</div>
                    <div class="efficiency-value" id="efficiencyRate">0%</div>
                </div>
            </div>
        </div>
    </div>
    
    <script>
        function setQuery(text) {
            document.getElementById('queryInput').value = text;
            document.getElementById('queryInput').focus();
        }
        
        function addMessage(type, content) {
            const container = document.getElementById('messagesContainer');
            const message = document.createElement('div');
            message.className = `message message-${type}`;
            message.innerHTML = content;
            container.appendChild(message);
            container.scrollTop = container.scrollHeight;
        }
        
        function addInfoMessage(content) {
            const container = document.getElementById('messagesContainer');
            const message = document.createElement('div');
            message.className = 'message-info';
            message.innerHTML = content;
            container.appendChild(message);
            container.scrollTop = container.scrollHeight;
        }
        
        function showLoading() {
            const container = document.getElementById('messagesContainer');
            const loading = document.createElement('div');
            loading.className = 'loading-dots show';
            loading.id = 'loadingDots';
            loading.innerHTML = '<span class="dot"></span><span class="dot"></span><span class="dot"></span>';
            container.appendChild(loading);
            container.scrollTop = container.scrollHeight;
        }
        
        function hideLoading() {
            const loading = document.getElementById('loadingDots');
            if (loading) loading.remove();
        }
        
        async function sendQuery() {
            const input = document.getElementById('queryInput');
            const query = input.value.trim();
            
            if (!query) return;
            
            // Add user message
            addMessage('user', query);
            input.value = '';
            
            // Disable input
            document.getElementById('sendBtn').disabled = true;
            input.disabled = true;
            
            // Show loading
            showLoading();
            
            try {
                const response = await fetch('/query', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ query: query })
                });
                
                const data = await response.json();
                
                hideLoading();
                
                // Show system response
                if (data.similar_query) {
                    const badge = data.is_cache_hit ? 
                        '<span class="cache-badge cache-hit">✓ Cache Hit</span>' :
                        '<span class="cache-badge cache-miss">⚡ Cache Miss</span>';
                    
                    addInfoMessage(
                        `Similar to previous query: "<strong>${data.similar_query}</strong>" ${badge}<br>` +
                        `<small style="color: #999;">Confidence: ${(data.confidence * 100).toFixed(1)}% • ` +
                        `Latency: ${data.latency.toFixed(0)}ms • Method: ${data.method}</small>`
                    );
                    
                    if (data.is_cache_hit) {
                        addMessage('system', 
                            `<strong>✓ LLM call saved!</strong> Using cached result from previous similar query.`
                        );
                    } else {
                        addMessage('system', 
                            `Result cached for future similar queries.`
                        );
                    }
                } else {
                    addMessage('system', 
                        `<strong>New query processed.</strong> Result cached for future optimizations.`
                    );
                }
                
                // Update stats
                updateStats();
                
            } catch (error) {
                hideLoading();
                addMessage('system', `Error: ${error.message}`);
            } finally {
                document.getElementById('sendBtn').disabled = false;
                input.disabled = false;
                input.focus();
            }
        }
        
        async function updateStats() {
            try {
                const response = await fetch('/stats');
                const data = await response.json();
                
                // Header stats
                document.getElementById('headerTotal').textContent = data.total_queries;
                document.getElementById('headerSaved').textContent = data.llm_calls_saved;
                document.getElementById('headerRate').textContent = data.efficiency_rate;
                
                // Panel metrics
                document.getElementById('metricTotal').textContent = data.total_queries;
                document.getElementById('metricHits').textContent = data.cache_hits;
                document.getElementById('metricMisses').textContent = data.cache_misses;
                document.getElementById('metricCalls').textContent = data.llm_calls_made;
                document.getElementById('metricSaved').textContent = data.llm_calls_saved;
                document.getElementById('efficiencyRate').textContent = data.efficiency_rate;
                
            } catch (error) {
                console.error('Failed to update stats:', error);
            }
        }
        
        // Initial stats load
        updateStats();
        
        // Auto-refresh stats every 3 seconds
        setInterval(updateStats, 3000);
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    """Render main page."""
    return render_template_string(HTML_TEMPLATE)

@app.route('/query', methods=['POST'])
def process_query():
    """Process a single query and check against history."""
    try:
        data = request.json
        query = data.get('query', '').strip()
        
        if not query:
            return jsonify({'error': 'Query required'}), 400
        
        stats['total_queries'] += 1
        
        # Check against all previous queries
        similar_query = None
        is_cache_hit = False
        confidence = 0.0
        method = 'New Query'
        
        start = time.time()
        
        for prev_query in query_history:
            result = pipeline.compare(query, prev_query, include_trace=True)
            
            if result['label'] == 'SIMILAR':
                similar_query = prev_query
                confidence = result.get('confidence', 0.0)
                
                # Check if it's a cache hit
                trace = result.get('trace', [])
                is_cache_hit = any('cache_hit' in t for t in trace)
                
                # Determine method
                if is_cache_hit:
                    method = 'Cache'
                    stats['cache_hits'] += 1
                elif any('pattern_match' in t for t in trace):
                    method = 'Pattern Match'
                else:
                    method = 'Semantic'
                
                # LLM call saved
                stats['llm_calls_saved'] += 1
                break
        
        latency = (time.time() - start) * 1000
        
        # If no similar query found, this is a cache miss
        if not similar_query:
            stats['cache_misses'] += 1
            stats['llm_calls_made'] += 1
        
        # Add to history
        query_history.append(query)
        
        return jsonify({
            'similar_query': similar_query,
            'is_cache_hit': is_cache_hit,
            'confidence': confidence,
            'latency': latency,
            'method': method
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/stats', methods=['GET'])
def get_stats():
    """Get current statistics."""
    efficiency = 0.0
    if stats['total_queries'] > 0:
        efficiency = (stats['llm_calls_saved'] / stats['total_queries']) * 100
    
    return jsonify({
        'total_queries': stats['total_queries'],
        'cache_hits': stats['cache_hits'],
        'cache_misses': stats['cache_misses'],
        'llm_calls_made': stats['llm_calls_made'],
        'llm_calls_saved': stats['llm_calls_saved'],
        'efficiency_rate': f"{efficiency:.1f}%"
    })

if __name__ == '__main__':
    print("\n" + "="*60)
    print("Query Similarity System - Professional Demo")
    print("="*60)
    print("\nStarting server...")
    print("→ Open: http://localhost:5000")
    print("→ Press Ctrl+C to stop")
    print("\n" + "="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)