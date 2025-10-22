import streamlit as st
import pandas as pd
import requests
import json
import time
from io import BytesIO
import os
import base64
import re
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import networkx as nx
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.data import Data

# For PDF conversion
from pdf2image import convert_from_bytes

# ======================
# CONFIGURATION
# ======================

# Gemini API Configuration
API_KEY = os.environ.get("GEMINI_API_KEY", "")
if API_KEY:
    st.info("Using API Key retrieved from OS environment variables.")
else:
    st.warning("GEMINI_API_KEY not found. Running in mock mode.")

API_URL = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash-preview-09-2025:generateContent"

# Poppler path for pdf2image (***YOUR CONFIRMED PATH***)
POPLER_PATH = r"C:\Users\pavid\OneDrive\Documents\GST_INVOICEMIND_X_PROJECT\Release-25.07.0-0 (1)\poppler-25.07.0\Library\bin"

# Data Paths (***YOUR CONFIRMED PATHS***)
HSN_DATA_PATH = r"C:\Users\pavid\OneDrive\Documents\GST_INVOICEMIND_X_PROJECT\data\HS_SAC_LOOKUP.csv"
REAL_DATA_PATH = r"C:\Users\pavid\OneDrive\Documents\GST_INVOICEMIND_X_PROJECT\data\merged_cleaned_data.csv"
FAKE_DATA_PATH = r"C:\Users\pavid\OneDrive\Documents\GST_INVOICEMIND_X_PROJECT\scripts\synthetic_fraud_data.csv"

# ======================
# SCHEMA & PROMPT
# ======================

INVOICE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "invoice_id": {"type": "STRING"},
        "vendor_name": {"type": "STRING"},
        "vendor_address": {"type": "STRING"},
        "vendor_gstin": {"type": "STRING"},
        "billing_name": {"type": "STRING"},
        "billing_address": {"type": "STRING"},
        "billing_gstin": {"type": "STRING"},
        "place_of_supply": {"type": "STRING"},
        "invoice_date": {"type": "STRING"},
        "due_date": {"type": "STRING"},
        "reverse_charge": {"type": "STRING"},
        "subtotal": {"type": "NUMBER"},
        "cgst_amount": {"type": "NUMBER"},
        "sgst_amount": {"type": "NUMBER"},
        "igst_amount": {"type": "NUMBER"},
        "total_tax_amount": {"type": "NUMBER"},
        "total_amount": {"type": "NUMBER"},
        "amount_in_words": {"type": "STRING"},
        "currency": {"type": "STRING"},
        "line_items": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "description": {"type": "STRING"},
                    "hsn_sac": {"type": "STRING"},
                    "quantity": {"type": "NUMBER"},
                    "unit": {"type": "STRING"},
                    "unit_price": {"type": "NUMBER"},
                    "taxable_value": {"type": "NUMBER"},
                    "cgst_rate": {"type": "NUMBER"},
                    "sgst_rate": {"type": "NUMBER"},
                    "igst_rate": {"type": "NUMBER"},
                    "line_total": {"type": "NUMBER"}
                }
            }
        }
    }
}

INDIAN_INVOICE_PROMPT = "Extract ALL fields from this Indian GST invoice with high accuracy and return JSON."

# ======================
# GNN COMPONENTS
# ======================

# Define a set of HSN codes considered "high-risk" for fraud (Product-Specific Risk)
HIGH_RISK_HSNS = {'2005', '6000', '8479'} 

def load_and_structure_data():
    """Load and structure data for GNN analysis with proper NaN handling"""
    try:
        # Try to load your existing data first
        df_real = pd.read_csv(REAL_DATA_PATH)
        df_fake = pd.read_csv(FAKE_DATA_PATH)
        
        # Combine and create synthetic transaction relationships
        df_combined = pd.concat([df_real, df_fake], ignore_index=True)
        
        # Clean the data - handle NaN values
        df_combined = df_combined.fillna({
            'GSTIN': 'UNKNOWN',
            'HSN': '0000',
            'Amount': 0,
            'fraud_label': 0,
            'is_valid_gstin': True
        })
        
        # Create synthetic Supplier/Receiver relationships for demonstration
        gstins = df_combined['GSTIN'].unique().tolist()
        
        if len(gstins) < 3:
            # Fallback to synthetic data if not enough GSTINs
            return create_synthetic_gnn_data()
            
        # Create synthetic transaction relationships
        transactions = []
        for i in range(min(20, len(gstins))):
            supplier = gstins[i % len(gstins)]
            receiver = gstins[(i + 1) % len(gstins)]
            
            # Find corresponding data
            supplier_data = df_combined[df_combined['GSTIN'] == supplier].iloc[0]
            
            # Ensure proper data types and handle NaN
            fraud_detected = int(supplier_data.get('fraud_label', 0) or 0)
            invalid_gstin_flag = int(not bool(supplier_data.get('is_valid_gstin', True)))
            amount = float(supplier_data.get('Amount', 10000) or 10000)
            hsn = str(supplier_data.get('HSN', '8479') or '8479')
            
            transactions.append({
                'Supplier_GSTIN': supplier,
                'Receiver_GSTIN': receiver,
                'HSN': hsn,
                'Amount': amount,
                'fraud_detected': fraud_detected,
                'invalid_gstin_flag': invalid_gstin_flag
            })
        
        return pd.DataFrame(transactions)
        
    except Exception as e:
        st.warning(f"Could not load structured transaction data: {e}. Using synthetic data.")
        return create_synthetic_gnn_data()

def create_synthetic_gnn_data():
    """Create synthetic transaction data for GNN demonstration"""
    data = {
        'Supplier_GSTIN': ['32CFZPN6735H1ZU', '06AABBG0281J1Z9', '29ABCDE1234F1Z5', '32CFZPN6735H1ZU', '07AABBG0281J1Z9', '29ABCDE1234F1Z5'],
        'Receiver_GSTIN': ['06AABBG0281J1Z9', '29ABCDE1234F1Z5', '32CFZPN6735H1ZU', '07AABBG0281J1Z9', '29ABCDE1234F1Z5', '07AABBG0281J1Z9'],
        'HSN': ['8479', '8479', '8479', '8479', '8479', '8479'],
        'Amount': [100000, 50000, 80000, 150000, 200000, 120000],
        'fraud_detected': [0, 0, 1, 0, 1, 0],
        'invalid_gstin_flag': [0, 0, 1, 0, 0, 0],
    }
    return pd.DataFrame(data)

def build_gnn_graph(df, high_risk_hsns):
    """
    Builds a network graph for visualization incorporating B2B and HSN relationships
    """
    G = nx.DiGraph()

    # Clean the dataframe to handle any remaining NaN values
    df = df.fillna({
        'Supplier_GSTIN': 'UNKNOWN_SUPPLIER',
        'Receiver_GSTIN': 'UNKNOWN_RECEIVER', 
        'HSN': '0000',
        'Amount': 0,
        'fraud_detected': 0,
        'invalid_gstin_flag': 0
    })

    # Add GSTIN transaction edges (B2B relationships)
    for _, row in df.iterrows():
        supplier = str(row['Supplier_GSTIN'])
        receiver = str(row['Receiver_GSTIN'])
        
        # Ensure numeric values are properly converted
        try:
            amount = float(row['Amount'])
            fraud = int(row['fraud_detected'])
            invalid_gstin = int(row['invalid_gstin_flag'])
        except (ValueError, TypeError):
            amount = 0
            fraud = 0
            invalid_gstin = 0
        
        edge_features = {
            'amount': amount,
            'hsn': str(row['HSN']),
            'type': 'b2b_transaction', 
            'is_b2b': 1.0,
            'is_hsn_collision': 0.0,
            'fraud': fraud
        }
        G.add_edge(supplier, receiver, **edge_features)
        G.add_edge(receiver, supplier, **edge_features)  # Make it undirected for visualization

    # Add HSN collision edges (shared product relationships)
    for hsn_code in df['HSN'].unique():
        hsn_code = str(hsn_code)
        hsn_traders = pd.concat([
            df[df['HSN'] == hsn_code]['Supplier_GSTIN'],
            df[df['HSN'] == hsn_code]['Receiver_GSTIN']
        ]).unique()
        
        for i in range(len(hsn_traders)):
            for j in range(i + 1, len(hsn_traders)):
                gstin_a = str(hsn_traders[i])
                gstin_b = str(hsn_traders[j])
                
                # Add undirected collision edges 
                G.add_edge(gstin_a, gstin_b, type='hsn_collision', hsn=hsn_code, 
                          amount=0, is_b2b=0.0, is_hsn_collision=1.0, fraud=0)
                G.add_edge(gstin_b, gstin_a, type='hsn_collision', hsn=hsn_code, 
                          amount=0, is_b2b=0.0, is_hsn_collision=1.0, fraud=0)

    # Calculate node features and attributes
    for gstin in G.nodes():
        related_tx = df[(df['Supplier_GSTIN'] == gstin) | (df['Receiver_GSTIN'] == gstin)]
        
        # Node attributes with proper NaN handling
        total_amount = related_tx['Amount'].sum() if not related_tx.empty else 0
        fraud_count = related_tx['fraud_detected'].sum() if not related_tx.empty else 0
        
        # Handle high risk HSN check safely
        try:
            is_high_risk = int(any(str(hsn) in high_risk_hsns for hsn in related_tx['HSN'])) if not related_tx.empty else 0
        except:
            is_high_risk = 0
            
        G.nodes[gstin]['total_amount'] = float(total_amount)
        G.nodes[gstin]['fraud_count'] = int(fraud_count)
        G.nodes[gstin]['is_high_risk'] = is_high_risk
        G.nodes[gstin]['degree'] = G.degree(gstin)
        
    return G

def create_gnn_network_visualization():
    """Create advanced GNN network visualization"""
    st.subheader("🧠 GNN Network Analysis (Graph Neural Network)")
    st.markdown("""
    This visualization demonstrates **Graph Neural Network concepts** for fraud detection:
    - **Nodes**: GSTIN entities (vendors/buyers)
    - **Edges**: Transaction relationships and shared HSN codes
    - **Colors**: Fraud risk levels and relationship types
    """)
    
    # Load and build graph data
    with st.spinner("Building transaction network graph..."):
        transaction_df = load_and_structure_data()
        G = build_gnn_graph(transaction_df, HIGH_RISK_HSNS)
    
    if len(G.nodes()) == 0:
        st.warning("Insufficient data to build network graph.")
        return
    
    # Calculate graph metrics
    try:
        pagerank = nx.pagerank(G, weight='amount')
        betweenness = nx.betweenness_centrality(G)
    except:
        pagerank = {node: 0.1 for node in G.nodes()}
        betweenness = {node: 0.1 for node in G.nodes()}
    
    # Create Plotly visualization
    pos = nx.spring_layout(G, k=1, iterations=50, seed=42)
    
    # Edge traces
    edge_traces = []
    
    # B2B transaction edges (blue)
    b2b_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('is_b2b', 0) == 1.0]
    if b2b_edges:
        b2b_x, b2b_y = [], []
        for u, v in b2b_edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            b2b_x.extend([x0, x1, None])
            b2b_y.extend([y0, y1, None])
        
        edge_traces.append(go.Scatter(
            x=b2b_x, y=b2b_y,
            line=dict(width=1, color='blue'),
            hoverinfo='none',
            mode='lines',
            name='B2B Transactions'
        ))
    
    # HSN collision edges (orange)
    hsn_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get('is_hsn_collision', 0) == 1.0]
    if hsn_edges:
        hsn_x, hsn_y = [], []
        for u, v in hsn_edges:
            x0, y0 = pos[u]
            x1, y1 = pos[v]
            hsn_x.extend([x0, x1, None])
            hsn_y.extend([y0, y1, None])
        
        edge_traces.append(go.Scatter(
            x=hsn_x, y=hsn_y,
            line=dict(width=0.5, color='orange', dash='dash'),
            hoverinfo='none',
            mode='lines',
            name='HSN Relationships'
        ))
    
    # Node trace
    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    
    for node in G.nodes():
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        # Node attributes
        fraud_count = G.nodes[node].get('fraud_count', 0)
        total_amount = G.nodes[node].get('total_amount', 0)
        is_high_risk = G.nodes[node].get('is_high_risk', 0)
        degree = G.nodes[node].get('degree', 0)
        pr_score = pagerank.get(node, 0)
        
        # Node color based on fraud risk
        if fraud_count > 0:
            color = 'red'
        elif is_high_risk:
            color = 'orange'
        else:
            color = 'lightblue'
        
        # Node size based on transaction volume
        size = 15 + min(total_amount / 50000, 30)
        
        node_color.append(color)
        node_size.append(size)
        
        # Node hover text
        node_text.append(
            f"GSTIN: {node}<br>"
            f"Fraud Count: {fraud_count}<br>"
            f"Total Amount: ₹{total_amount:,.0f}<br>"
            f"High Risk HSN: {'Yes' if is_high_risk else 'No'}<br>"
            f"Connections: {degree}<br>"
            f"PageRank: {pr_score:.3f}"
        )
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode='markers+text',
        hoverinfo='text',
        text=[node[:8] + "..." for node in G.nodes()],  # Shortened GSTIN for labels
        textposition="bottom center",
        marker=dict(
            showscale=False,
            color=node_color,
            size=node_size,
            line=dict(width=2, color='darkgray')
        ),
        textfont=dict(size=8),
        hovertext=node_text,
        name='GSTIN Entities'
    )
    
    # Create figure with corrected layout
    fig = go.Figure(data=edge_traces + [node_trace],
                   layout=go.Layout(
                       title=dict(
                           text='GNN Transaction Network - Fraud Risk Analysis',
                           font=dict(size=16)
                       ),
                       showlegend=True,
                       hovermode='closest',
                       margin=dict(b=20, l=5, r=5, t=40),
                       xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                       legend=dict(x=0, y=1),
                       height=500
                   ))
    
    st.plotly_chart(fig, use_container_width=True)
    
    # Graph metrics and insights
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Nodes", len(G.nodes()))
    with col2:
        st.metric("Total Edges", len(G.edges()))
    with col3:
        fraud_nodes = sum(1 for node in G.nodes() if G.nodes[node].get('fraud_count', 0) > 0)
        st.metric("High-Risk Nodes", fraud_nodes)
    
    # Fraud pattern explanations
    st.markdown("""
    ### 🔍 GNN Fraud Detection Patterns
    
    **1. Circular Trading Rings**  
    ↻ A → B → C → A: Circular transactions with no real economic purpose
    
    **2. HSN Code Anomalies**  
    🏷️ Multiple entities trading same HSN with inconsistent patterns
    
    **3. Centrality Exploitation**  
    ⭐ Highly connected nodes facilitating suspicious flows
    
    **4. High-Risk Product Networks**  
    ⚠️ Clusters around sensitive HSN codes (e.g., 8479, 2005)
    """)

# ======================
# UTILITY FUNCTIONS
# ======================

@st.cache_data
def load_hsn_data(path):
    """Load and preprocess HSN data"""
    df = pd.read_csv(path)
    col = df.columns[0]

    def extract_hsn_desc(text):
        if ':' in text:
            parts = text.split(':', 1)
        else:
            parts = text.split(' ', 1)
        hsn = re.sub(r'\D', '', parts[0])
        desc = parts[1].strip() if len(parts) > 1 else ""
        return pd.Series([hsn, desc])

    df[['HSN_Code', 'Description']] = df[col].apply(extract_hsn_desc)

    def fix_hsn(hsn):
        if len(hsn) == 3:
            return '0' + hsn
        elif len(hsn) in [4, 6, 8]:
            return hsn
        else:
            return None

    df['HSN_Code'] = df['HSN_Code'].astype(str).apply(fix_hsn)
    df_clean = df.dropna(subset=['HSN_Code'])
    return df_clean[['HSN_Code', 'Description']]

def validate_gstin_pattern(gstin):
    """Validate GSTIN format offline"""
    if not gstin or pd.isna(gstin):
        return False, "❌ Missing GSTIN"
    
    # GSTIN format: 2 digit State Code + 10 digit PAN + 1 digit Entity Code + 1 digit 'Z' + 1 digit Checksum
    pattern = r'^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$'
    if not re.fullmatch(pattern, gstin):
        return False, "❌ Invalid GSTIN format"
    
    state_code = int(gstin[:2])
    # Valid state codes for India are generally 01 to 37
    if not (1 <= state_code <= 37):
        return False, "❌ Invalid state code"
    
    return True, "✅ GSTIN format looks correct"

def validate_hsn_code(hsn_code, hsn_df):
    """Validate HSN code against database"""
    if not hsn_code or pd.isna(hsn_code):
        return False, "❌ Missing HSN Code"
    
    hsn_code_str = str(hsn_code).replace('.', '')
    
    # Check for 4, 6, and 8 digit prefixes/matches
    if hsn_code_str in hsn_df['HSN_Code'].values:
        return True, "✅ Valid HSN Code"
    
    # Allow 4-digit match if the extracted code is longer
    if len(hsn_code_str) > 4 and hsn_code_str[:4] in hsn_df['HSN_Code'].values:
         return True, "⚠️ HSN code found as chapter heading/prefix"
         
    return False, "❌ Invalid HSN Code"

def file_to_base64(uploaded_file):
    """Convert uploaded file to base64, converting PDF to JPEG first"""
    file_bytes = uploaded_file.getvalue()
    if uploaded_file.type == "application/pdf":
        try:
            # Use the globally defined POPPLER_PATH here
            pages = convert_from_bytes(file_bytes, poppler_path=POPLER_PATH) 
            buf = BytesIO()
            pages[0].save(buf, format="JPEG") # Only process the first page
            file_bytes = buf.getvalue()
        except Exception as e:
            st.error("PDF Conversion Error: Please check POPPLER_PATH and Poppler installation. " + str(e))
            return None
    return base64.b64encode(file_bytes).decode("utf-8")

def call_gemini_api(base64_image):
    """Call Gemini API for invoice extraction"""
    if not API_KEY:
        st.warning("Using mock invoice data")
        return generate_mock_invoice()
    
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": INDIAN_INVOICE_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": base64_image}}
                ]
            }
        ],
        "generation_config": {
            "response_mime_type": "application/json",
            "response_schema": INVOICE_SCHEMA,
        }
    }
    headers = {"Content-Type": "application/json"}
    try:
        response = requests.post(f"{API_URL}?key={API_KEY}", headers=headers, json=payload, timeout=60)
        if response.status_code == 200:
            data = response.json()
            # Extract JSON text from the response structure
            content_text = data.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
            return json.loads(content_text)
        else:
            st.error("API Error " + str(response.status_code) + ": " + response.text)
            return None
    except Exception as e:
        st.error("API Call Failed: " + str(e))
        return None

def generate_mock_invoice():
    """Generate mock invoice data for testing"""
    # Using a high amount mock data to test the new logic
    return {
        "invoice_id": "DA-27",
        "vendor_name": "Prodigy Supply Chain",
        "vendor_gstin": "32CFZPN6735H1ZU", 
        "billing_name": "MegaCorp Industries",
        "billing_gstin": "06AABBG0281J1Z9", 
        "invoice_date": "2024-10-22",
        "due_date": "2024-11-21",
        "subtotal": 280250,
        "cgst_amount": 0,
        "sgst_amount": 0,
        "igst_amount": 0,
        "total_tax_amount": 0,
        "total_amount": 280250, # High amount for testing
        "currency": "INR",
        "line_items": [
            {"description": "Bulk Raw Materials", "hsn_sac":"8479", "quantity":100, "unit":"KGS", "unit_price":2802.50, "taxable_value":280250, "cgst_rate":0, "sgst_rate":0, "igst_rate":0, "line_total":280250}
        ]
    }

def process_file(uploaded_file, hsn_df):
    """Process uploaded file and extract invoice data"""
    base64_image = file_to_base64(uploaded_file)
    if not base64_image:
        return None
    
    invoice_data = call_gemini_api(base64_image)
    if invoice_data:
        invoice_data['file_name'] = uploaded_file.name
        
        # Validate extracted data
        validation_results = {}
        
        # 1. Validate GSTINs
        vendor_gstin = invoice_data.get('vendor_gstin')
        is_valid, message = validate_gstin_pattern(vendor_gstin)
        validation_results['vendor_gstin'] = {'valid': is_valid, 'message': message, 'gstin': vendor_gstin}
        
        billing_gstin = invoice_data.get('billing_gstin')
        is_valid, message = validate_gstin_pattern(billing_gstin)
        validation_results['billing_gstin'] = {'valid': is_valid, 'message': message, 'gstin': billing_gstin}
        
        # 2. Validate HSN codes
        hsn_validation = {}
        for i, item in enumerate(invoice_data.get('line_items', [])):
            hsn_code = item.get('hsn_sac')
            is_valid, message = validate_hsn_code(hsn_code, hsn_df)
            hsn_validation["line_item_" + str(i)] = {'hsn': hsn_code, 'valid': is_valid, 'message': message}
        
        validation_results['hsn_codes'] = hsn_validation
        invoice_data['validation_results'] = validation_results
        
    return invoice_data

def initialize_session():
    """Initialize session state variables"""
    if 'extracted_invoices' not in st.session_state:
        st.session_state.extracted_invoices = []
    if 'fraud_results' not in st.session_state:
        st.session_state.fraud_results = None
    if 'combined_data' not in st.session_state:
        st.session_state.combined_data = None
    if 'model_performance' not in st.session_state:
        st.session_state.model_performance = None
    if 'vendor_stats' not in st.session_state: 
        st.session_state.vendor_stats = pd.DataFrame() 

def export_dataframe():
    """Convert extracted invoices to DataFrame"""
    all_rows = []
    for inv in st.session_state.extracted_invoices:
        # Base invoice details
        base = {k:v for k,v in inv.items() if k not in ["line_items", "validation_results"]}
        
        # Append validation results for key fields
        val = inv.get("validation_results", {})
        base['vendor_gstin_valid'] = val.get('vendor_gstin', {}).get('valid', False)
        base['billing_gstin_valid'] = val.get('billing_gstin', {}).get('valid', False)
        
        # Flatten line items
        if inv.get("line_items", []):
            for line in inv["line_items"]:
                row = base.copy()
                row.update({"line_" + k: v for k,v in line.items()})
                all_rows.append(row)
        else:
             all_rows.append(base) # Append base if no line items
             
    if all_rows:
        return pd.DataFrame(all_rows)
    return pd.DataFrame()

def prepare_extracted_for_fraud(extracted_invoices):
    """Convert extracted invoices to fraud detection format"""
    fraud_records = []
    
    for invoice in extracted_invoices:
        # Get first HSN from line items
        primary_hsn = ""
        if invoice.get('line_items') and len(invoice['line_items']) > 0:
            primary_hsn = invoice['line_items'][0].get('hsn_sac', '')
        
        # Get validation results
        validation = invoice.get('validation_results', {})
        vendor_gstin_valid = validation.get('vendor_gstin', {}).get('valid', False)
        
        # Check if *any* HSN validation failed
        hsn_valid = all(item.get('valid', False) for item in validation.get('hsn_codes', {}).values())
        
        # Derive state code from GSTIN (first 2 digits)
        vendor_gstin = invoice.get('vendor_gstin', '')
        state_code = vendor_gstin[:2] if len(vendor_gstin) >= 2 else '00'

        # Create fraud detection record
        record = {
            'Invoice Number': invoice.get('invoice_id', "EXT_" + str(len(fraud_records))),
            'GSTIN': vendor_gstin,
            'State Code': state_code,
            'HSN': primary_hsn,
            'Amount': invoice.get('total_amount', 0),
            'is_valid_gstin': vendor_gstin_valid,
            'hsn_is_hsnvalid': hsn_valid,
            'source': 'extracted_live',
            'fraud_label': 0  # Default to non-fraudulent, will be predicted
        }
        fraud_records.append(record)
    
    return pd.DataFrame(fraud_records)

@st.cache_data
def load_combined_data():
    """Load and combine existing fraud data, and calculate vendor stats."""
    try:
        # Load existing data (uses restored paths)
        df_real = pd.read_csv(REAL_DATA_PATH, dtype={'State Code': str})
        df_fake = pd.read_csv(FAKE_DATA_PATH, dtype={'State Code': str})
        
        df_real['source'] = 'real'
        df_fake['source'] = 'synthetic'
        
        # Standardize column names for concatenation
        cols_to_keep = ['Invoice Number', 'GSTIN', 'State Code', 'HSN', 'Amount', 'is_valid_gstin', 'hsn_is_hsnvalid', 'source', 'fraud_label']
        
        # Ensure all columns exist, fill with defaults if necessary
        for col in cols_to_keep:
            if col not in df_real.columns: df_real[col] = 0
            if col not in df_fake.columns: df_fake[col] = 0
            
        df_combined = pd.concat([df_real[cols_to_keep], df_fake[cols_to_keep]], ignore_index=True)
        
        # Final cleanup
        df_combined['fraud_label'] = df_combined['fraud_label'].fillna(0).astype(int)
        df_combined['Amount'] = pd.to_numeric(df_combined['Amount'], errors='coerce').fillna(0)
        
        # === NEW CALCULATION: Vendor Stats (ONLY on training data) ===
        df_training = df_combined[df_combined['source'].isin(['real', 'synthetic'])].copy()
        
        # Calculate mean and std deviation of Amount per GSTIN
        vendor_stats = df_training.groupby('GSTIN')['Amount'].agg(
            vendor_mean_amount='mean',
            vendor_std_amount='std',
            vendor_count='count'
        ).reset_index()
        
        # Store these stats for use in combine_with_extracted
        st.session_state['vendor_stats'] = vendor_stats
        # === END OF NEW CALCULATION ===

        return df_combined
    except Exception as e:
        st.error("Error loading existing data. Check paths/files: " + str(e))
        return pd.DataFrame()

def combine_with_extracted(existing_df, extracted_df):
    """Combine existing fraud data with newly extracted invoices and create advanced features."""
    if extracted_df.empty:
        return existing_df
        
    # Standardize extracted columns and combine
    cols_to_use = ['Invoice Number', 'GSTIN', 'State Code', 'HSN', 'Amount', 'is_valid_gstin', 'hsn_is_hsnvalid', 'source', 'fraud_label']
    for col in cols_to_use:
        if col not in extracted_df.columns:
            extracted_df[col] = 0 if col in ['Amount', 'fraud_label'] else (True if col in ['is_valid_gstin', 'hsn_is_hsnvalid'] else '')
    
    combined = pd.concat([existing_df[cols_to_use], extracted_df[cols_to_use]], ignore_index=True)
    
    # 1. Compliance Flags
    combined['invalid_gstin_flag'] = (~combined['is_valid_gstin']).astype(int)
    combined['invalid_hsn_flag'] = (~combined['hsn_is_hsnvalid']).astype(int) 

    # 2. Log Transformation and Z-score (Overall Outlier Detection)
    # Use log1p (log(1+x)) to handle zero amounts safely and normalize distribution
    combined['Amount_log'] = combined['Amount'].apply(lambda x: np.log1p(x) if x >= 0 else 0)
    
    if combined['Amount_log'].std() != 0:
        combined['Amount_zscore'] = (combined['Amount_log'] - combined['Amount_log'].mean()) / combined['Amount_log'].std()
    else:
        combined['Amount_zscore'] = 0
    combined['Amount_zscore'] = combined['Amount_zscore'].fillna(0)
    
    # 3. Vendor Deviation Feature (Contextual Outlier Detection)
    vendor_stats = st.session_state.get('vendor_stats', pd.DataFrame())
    if not vendor_stats.empty:
        # Merge vendor stats to calculate how far this amount is from this vendor's average
        combined = pd.merge(combined, vendor_stats, on='GSTIN', how='left')
        
        # Calculate deviation: (Current Log Amount - Vendor Average Log Amount)
        def calculate_vendor_deviation(row):
            # Only calculate if we have sufficient historical data (e.g., > 2 entries)
            if pd.isna(row['vendor_count']) or row['vendor_count'] < 3:
                return 0
            
            # Use log-transformed values for consistent feature scaling
            vendor_log_amount = np.log1p(row['vendor_mean_amount'])
            
            # Deviation is the difference between current log amount and vendor's mean log amount
            deviation = (row['Amount_log'] - vendor_log_amount)
            return deviation

        combined['vendor_amount_deviation'] = combined.apply(calculate_vendor_deviation, axis=1).fillna(0)
        
        # For simplicity in training, drop the temporary columns
        combined = combined.drop(columns=['vendor_mean_amount', 'vendor_std_amount', 'vendor_count'], errors='ignore')
    else:
        # If no training data, this feature must be 0
        combined['vendor_amount_deviation'] = 0

    return combined

def train_fraud_model(_df, threshold=0.5):
    """Train fraud detection model using advanced features."""
    if _df.empty or len(_df) < 10 or _df['fraud_label'].nunique() < 2:
        return None, None, None, None, _df, None
    
    # === UPDATED FEATURES: Added 'vendor_amount_deviation' ===
    feature_columns = ['invalid_gstin_flag', 'invalid_hsn_flag', 'Amount_zscore', 'vendor_amount_deviation']
    X = _df[_df['source'] != 'extracted_live'][feature_columns].fillna(0) # Train only on existing data
    y = _df[_df['source'] != 'extracted_live']['fraud_label'].fillna(0).astype(int)
    
    # Only train if we have enough samples in the training set
    if len(X) < 2 or y.nunique() < 2:
        st.warning("Training data insufficient (less than 2 classes or 2 samples). Skipping model training.")
        return None, None, None, None, _df, None
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Handle class imbalance with SMOTE
        sm = SMOTE(random_state=42)
        X_train_res, y_train_res = sm.fit_resample(X_train, y_train)
        scale_pos_weight = len(y_train_res) / Counter(y_train_res).get(1, 1) 
        
        # Train XGBoost model
        xgb_model = XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            eval_metric="logloss",
            scale_pos_weight=scale_pos_weight,
            random_state=42
        )
        xgb_model.fit(X_train_res, y_train_res)
        
        # Evaluate performance on test set
        y_pred = xgb_model.predict(X_test)
        
        # Calculate performance metrics
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        accuracy = (y_pred == y_test).mean()
        cm = confusion_matrix(y_test, y_pred)
        feature_importance = dict(zip(feature_columns, xgb_model.feature_importances_))
        
        # Calculate probabilities for the *entire* dataset (including extracted_live)
        X_all = _df[feature_columns].fillna(0)
        _df['fraud_prob_xgb'] = xgb_model.predict_proba(X_all)[:, 1]
        _df['fraud_score'] = _df['fraud_prob_xgb']
        _df['fraud_detected'] = (_df['fraud_score'] > threshold).astype(int)
        
        # Store performance results
        performance_results = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'confusion_matrix': cm,
            'feature_importance': feature_importance,
            'classification_report': classification_report(y_test, y_pred, output_dict=True)
        }
        
        return xgb_model, X_test, y_test, y_pred, _df, performance_results
        
    except Exception as e:
        st.error("Model training error: " + str(e))
        return None, None, None, None, _df, None

def display_model_performance(performance_results):
    """Display comprehensive model performance report"""
    if not performance_results:
        st.warning("Model performance results are not available.")
        return
    
    st.markdown("---")
    st.subheader("MODEL PERFORMANCE REPORT (on Test Data)")
    st.markdown("---")
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Precision", f"{performance_results['precision']:.3f}")
    with col2:
        st.metric("Recall", f"{performance_results['recall']:.3f}")
    with col3:
        st.metric("F1 Score", f"{performance_results['f1']:.3f}")
    with col4:
        st.metric("Accuracy", f"{performance_results['accuracy']:.3f}")
    
    # Confusion Matrix
    st.markdown("##### Confusion Matrix")
    cm = performance_results['confusion_matrix']
    if cm.shape == (2, 2):
        cm_df = pd.DataFrame({
            'Predicted Normal': [cm[0, 0], cm[1, 0]],
            'Predicted Fraud': [cm[0, 1], cm[1, 1]]
        }, index=['Actual Normal', 'Actual Fraud'])
        st.dataframe(cm_df)
    
    # Feature Importance
    st.markdown("##### Feature Importance Scores")
    feature_importance_df = pd.DataFrame(
        list(performance_results['feature_importance'].items()),
        columns=['Feature', 'Importance']
    ).sort_values(by='Importance', ascending=False)
    
    fig = px.bar(feature_importance_df, x='Importance', y='Feature', orientation='h', title="Feature Importance")
    st.plotly_chart(fig, use_container_width=True)
    
    # Detailed Classification Report
    st.markdown("##### Detailed Classification Report")
    cr = performance_results['classification_report']
    cr_df = pd.DataFrame(cr).transpose()
    st.dataframe(cr_df)
    st.markdown("---")

# ======================
# STREAMLIT APP
# ======================

def main():
    st.set_page_config(
        page_title="GST InvoiceMind X - Fraud Detection",
        page_icon="🧾",
        layout="wide"
    )
    
    st.title("🧾 GST InvoiceMind X - Fraud Detection")
    st.markdown("""
    **Extract → Validate → Detect Fraud** using **XGBoost with GSTIN Pattern + HSN Validation + Amount Context + GNN Network Analysis**
    """)
    
    # Initialize session state
    initialize_session()
    
    # Load HSN data
    try:
        hsn_df = load_hsn_data(HSN_DATA_PATH)
        st.sidebar.success("HSN Data Loaded: " + str(len(hsn_df)) + " entries")
    except Exception as e:
        st.sidebar.error("Error loading HSN data. Check HSN_DATA_PATH.")
        hsn_df = pd.DataFrame(columns=['HSN_Code', 'Description'])
    
    # Create tabs for different functionalities
    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "📄 Invoice Extraction", 
        "🔍 Validation & HSN Database", 
        "⚠️ Fraud Detection", 
        "📊 Results",
        "🧠 GNN Network Analysis",
        "🔎 Risk Patterns",
        "🔄 Data Management"
    ])
    
    # TAB 1: INVOICE EXTRACTION
    with tab1:
        st.header("Invoice Extraction (Gemini powered)")
        
        uploaded_files = st.file_uploader(
            "Upload PDF/JPG/PNG invoices", 
            type=["pdf","jpg","jpeg","png"], 
            accept_multiple_files=True,
            key="extraction_uploader"
        )
        
        if uploaded_files:
            if st.button("Extract Invoices", type="primary"):
                progress_bar = st.progress(0)
                new_invoices_extracted = 0
                
                # Check for Poppler path before starting PDF processing
                if any(f.type == "application/pdf" for f in uploaded_files):
                    if not os.path.exists(POPLER_PATH):
                         st.error(f"PDF ERROR: Poppler path not found at `{POPLER_PATH}`. Please ensure the path is correct and Poppler is installed.")
                         return

                for i, f in enumerate(uploaded_files):
                    # Simple check to avoid reprocessing the same file
                    if any(inv.get("file_name") == f.name for inv in st.session_state.extracted_invoices):
                        progress_bar.progress((i + 1) / len(uploaded_files))
                        continue
                    
                    with st.spinner(f"Processing {f.name} ({i+1}/{len(uploaded_files)})..."):
                        data = process_file(f, hsn_df)
                        if data:
                            st.session_state.extracted_invoices.append(data)
                            new_invoices_extracted += 1
                            st.success(f"✅ Extracted: {f.name} (Invoice ID: {data.get('invoice_id', 'N/A')})")
                    
                    progress_bar.progress((i + 1) / len(uploaded_files))
                
                st.success(f"Completed processing {new_invoices_extracted} new files!")
                
                # Auto-prepare for fraud detection
                if st.session_state.extracted_invoices:
                    extracted_fraud_data = prepare_extracted_for_fraud(st.session_state.extracted_invoices)
                    # Load combined data also calculates vendor stats
                    existing_data = load_combined_data() 
                    st.session_state.combined_data = combine_with_extracted(existing_data, extracted_fraud_data)
                    st.info(f"✅ {len(extracted_fraud_data)} extracted invoices prepared for fraud detection")
    
    # TAB 2: VALIDATION & HSN DATABASE
    with tab2:
        st.header("Data Validation & HSN Database")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.subheader("Extracted Invoice Validation Summary")
            if not st.session_state.extracted_invoices:
                st.info("No invoices extracted yet. Please upload and extract invoices first.")
            else:
                for i, invoice in enumerate(st.session_state.extracted_invoices):
                    invoice_id = invoice.get('invoice_id', 'Unknown')
                    file_name = invoice.get('file_name', '')
                    
                    # Determine overall validation status for the expander color
                    validation = invoice.get('validation_results', {})
                    vendor_valid = validation.get('vendor_gstin', {}).get('valid', False)
                    billing_valid = validation.get('billing_gstin', {}).get('valid', False)
                    hsn_valid = all(item.get('valid', False) for item in validation.get('hsn_codes', {}).values())
                    
                    if vendor_valid and billing_valid and hsn_valid:
                        expander_label = f"✅ Invoice: {invoice_id} - {file_name}"
                    else:
                        expander_label = f"⚠️ Invoice: {invoice_id} - {file_name} (Validation Errors)"
                        
                    with st.expander(expander_label):
                        col_a, col_b = st.columns(2)
                        
                        with col_a:
                            st.markdown("##### Raw Extracted Data")
                            st.json({k: v for k, v in invoice.items() if k not in ['validation_results']})
                        
                        with col_b:
                            st.markdown("##### Validation Results")
                            
                            # GSTIN Validation
                            st.write("**GSTIN Validation:**")
                            for gstin_type, result in validation.items():
                                if gstin_type in ['vendor_gstin', 'billing_gstin']:
                                    icon = "✅" if result['valid'] else "❌"
                                    st.write(f"{icon} **{gstin_type.replace('_', ' ').title()}:** {result['message']} (`{result['gstin']}`)")
                            
                            # HSN Validation
                            st.write("**HSN Validation:**")
                            hsn_results = validation.get('hsn_codes', {})
                            for item_key, result in hsn_results.items():
                                icon = "✅" if result['valid'] and not result['message'].startswith('⚠️') else ("⚠️" if result['message'].startswith('⚠️') else "❌")
                                st.write(f"{icon} **{item_key}:** {result['message']} (`{result['hsn']}`)")
        
        with col2:
            st.subheader("📋 HSN Code Database Lookup")
            st.write(f"Database contains **{len(hsn_df)}** unique HSN entries.")
            
            # HSN Search
            if not hsn_df.empty:
                search_term = st.text_input("Enter HSN Code or description keyword:").strip().upper()
                
                if search_term:
                    search_results = hsn_df[
                        hsn_df['HSN_Code'].astype(str).str.contains(search_term) |
                        hsn_df['Description'].str.contains(search_term, case=False, na=False)
                    ]
                    st.dataframe(search_results, use_container_width=True, height=200)
                else:
                     st.dataframe(hsn_df.head(10), use_container_width=True, height=200)
            
            # GSTIN Validation Tool
            st.subheader("🧾 Manual GSTIN Validator")
            gstin_input = st.text_input("Enter GSTIN to validate:", key="manual_gstin").strip().upper()
            if gstin_input:
                is_valid, message = validate_gstin_pattern(gstin_input)
                if is_valid:
                    st.success(message)
                else:
                    st.error(message)
    
    # TAB 3: FRAUD DETECTION
    with tab3:
        st.header("Fraud Detection Analysis (XGBoost)")
        
        if st.session_state.combined_data is None or st.session_state.combined_data.empty:
            st.info("No data available for fraud detection. Please load existing data or extract invoices first.")
        else:
            total_samples = len(st.session_state.combined_data)
            training_samples = len(st.session_state.combined_data[st.session_state.combined_data['source'] != 'extracted_live'])
            extracted_samples = len(st.session_state.combined_data[st.session_state.combined_data['source'] == 'extracted_live'])

            st.write(f"**Total Samples:** {total_samples} (Training: {training_samples}, Extracted: {extracted_samples})")
            
            if training_samples < 10 or st.session_state.combined_data['fraud_label'].nunique() < 2:
                 st.error(f"Need at least 10 samples with at least 2 fraud classes (0/1) for training. Only {training_samples} available.")

            threshold = st.slider("Fraud Detection Probability Threshold", 0.1, 0.9, 0.5, 0.05)
            
            if st.button("Run Fraud Detection Model", type="primary"):
                with st.spinner("Training XGBoost model and predicting fraud scores..."):
                    model, X_test, y_test, y_pred, results_df, performance_results = train_fraud_model(
                        st.session_state.combined_data, threshold
                    )
                    
                    if model is not None:
                        st.session_state.fraud_results = results_df
                        st.session_state.model_performance = performance_results
                        st.success("Fraud detection completed!")
                        
                        # Display performance report
                        display_model_performance(performance_results)
                        
                        # Display summary metrics
                        st.subheader("Fraud Detection Summary")
                        col1, col2, col3, col4 = st.columns(4)
                        total_invoices = len(results_df)
                        fraud_count = results_df['fraud_detected'].sum()
                        with col1:
                            st.metric("Total Invoices (All Data)", total_invoices)
                        with col2:
                            st.metric("Detected Fraudulent", fraud_count)
                        with col3:
                            fraud_rate = (fraud_count / total_invoices) * 100
                            st.metric("Overall Fraud Rate", f"{fraud_rate:.1f}%")
                        with col4:
                            extracted_fraud_count = results_df[results_df['source'] == 'extracted_live']['fraud_detected'].sum()
                            st.metric("Extracted Invoices Flagged", extracted_fraud_count)
                        
                        # Show extracted invoices fraud results
                        extracted_results = results_df[results_df['source'] == 'extracted_live'].sort_values(by='fraud_score', ascending=False)
                        
                        if not extracted_results.empty:
                            st.subheader("🚨 Extracted Invoices Flagged for Review")
                            
                            # ===============================================
                            # CONTEXTUAL ALERT LOGIC (UPDATED MESSAGE)
                            # ===============================================
                            training_data = st.session_state.fraud_results[st.session_state.fraud_results['source'] != 'extracted_live']
                            raw_mean_amount = training_data['Amount'].mean()
                            
                            flagged_invoices = extracted_results[extracted_results['fraud_detected'] == 1]
                            
                            if not flagged_invoices.empty:
                                st.markdown("##### Reason for Flagging High-Risk Invoices:")
                                
                                for index, row in flagged_invoices.iterrows():
                                    invoice_id = row['Invoice Number']
                                    current_amount = row['Amount']
                                    
                                    # 1. Determine the primary reason for the flag
                                    reason = []
                                    
                                    if row['invalid_gstin_flag'] == 1:
                                        reason.append("❌ **Invalid GSTIN Pattern/State Code.**")
                                    if row['invalid_hsn_flag'] == 1:
                                        reason.append("❌ **Invalid HSN/SAC Code.**")
                                    
                                    # Amount Anomaly Logic: Check vendor deviation first, then global z-score
                                    if row['vendor_amount_deviation'] > 1.0 and row['invalid_gstin_flag'] == 0 and row['invalid_hsn_flag'] == 0:
                                        reason.append(f"📈 **Amount Anomaly (Vendor Specific):** Amount ($\text{{₹}}{current_amount:,.0f}$) is significantly higher than this vendor's historical average.")
                                    elif row['Amount_zscore'] > 2.0 and row['invalid_gstin_flag'] == 0 and row['invalid_hsn_flag'] == 0:
                                        # UPDATED MESSAGE AS REQUESTED
                                        reason.append(f"🌍 **Amount Anomaly (Global):** High amount ($\text{{₹}}{current_amount:,.0f}$) flagged as unusual compared to the overall dataset (Avg: $\text{{₹}}{raw_mean_amount:,.0f}$). **This is a statistical sign of anomaly, not definite proof of fraud.**")
                                    
                                    # 2. Display the alert for the specific invoice
                                    if reason:
                                         st.error(f"**Invoice {invoice_id} (Score: {row['fraud_score']:.3f}):** " + " ".join(reason))
                                    else:
                                         # Fallback for flags caused by complex feature interactions
                                         st.warning(f"**Invoice {invoice_id} (Score: {row['fraud_score']:.3f}):** Flagged due to complex risk pattern. Manual review required.")
                            # ===============================================
                            
                            # Color code based on fraud status
                            def color_fraud_status(val):
                                if isinstance(val, (int, np.integer)) and val in (0, 1):
                                    color = 'red' if val == 1 else 'green'
                                    return f'color: {color}; font-weight: bold'
                                if isinstance(val, (float, np.float64)):
                                    color = 'red' if val > threshold else ('orange' if val > 0.3 else 'green')
                                    return f'color: {color}; font-weight: bold'
                                return ''
                            
                            display_cols = ['Invoice Number', 'GSTIN', 'Amount', 'fraud_score', 'fraud_detected', 'invalid_gstin_flag', 'invalid_hsn_flag', 'vendor_amount_deviation', 'Amount_zscore']
                            styled_df = extracted_results[display_cols].style.format({
                                'Amount': '₹{:,.2f}',
                                'fraud_score': '{:.4f}',
                                'vendor_amount_deviation': '{:.3f}',
                                'Amount_zscore': '{:.3f}'
                            }).applymap(
                                color_fraud_status, 
                                subset=['fraud_detected', 'fraud_score']
                            )
                            
                            st.dataframe(styled_df, use_container_width=True)
                    else:
                        st.error("Model could not be trained. Check the training data requirements.")

    
    # TAB 4: RESULTS
    with tab4:
        st.header("Comprehensive Results")
        
        if not st.session_state.extracted_invoices:
            st.info("No data available. Please extract invoices first.")
            return
            
        # Extracted Data
        st.subheader("Extracted Data (Flattened for Export)")
        df_export = export_dataframe()
        st.dataframe(df_export, use_container_width=True)
        
        # Fraud detection results visualizations
        if st.session_state.fraud_results is not None:
            st.subheader("Fraud Detection Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Fraud score distribution
                fig1 = px.histogram(
                    st.session_state.fraud_results, 
                    x='fraud_score',
                    title="Distribution of Fraud Scores",
                    color='source',
                    barmode='overlay',
                    opacity=0.7,
                    marginal="box"
                )
                fig1.add_vline(x=threshold, line_width=2, line_dash="dash", line_color="red", annotation_text=f"Threshold: {threshold}")
                st.plotly_chart(fig1, use_container_width=True)
            
            with col2:
                # Feature distribution (Amount Z-score)
                fig_zscore = px.histogram(
                    st.session_state.fraud_results, 
                    x='Amount_zscore',
                    title="Distribution of Log-Amount Z-Scores",
                    color='source',
                    barmode='overlay',
                    opacity=0.7
                )
                st.plotly_chart(fig_zscore, use_container_width=True)
        
        # Download buttons
        st.markdown("---")
        st.subheader("Download Data")
        col1, col2 = st.columns(2)
        
        with col1:
            csv_buf = BytesIO()
            df_export.to_csv(csv_buf, index=False)
            st.download_button(
                "Download Extracted Data (CSV)",
                data=csv_buf.getvalue(),
                file_name="extracted_invoices.csv",
                mime="text/csv"
            )
        
        with col2:
            if st.session_state.fraud_results is not None:
                fraud_csv = st.session_state.fraud_results.to_csv(index=False)
                st.download_button(
                    "Download Fraud Analysis (CSV)",
                    data=fraud_csv,
                    file_name="fraud_analysis.csv",
                    mime="text/csv"
                )
    
    # TAB 5: GNN NETWORK ANALYSIS
    with tab5:
        create_gnn_network_visualization()
    
    # TAB 6: RISK PATTERNS & NETWORK INSIGHTS
    with tab6:
        st.header("Risk Patterns & Network Insights")
        
        if st.session_state.fraud_results is None or st.session_state.fraud_results.empty:
            st.info("No fraud detection results available. Please run fraud detection first.")
        else:
            df_with_predictions = st.session_state.fraud_results
            
            # Detect various risk patterns and add them to a list
            patterns = []
            
            # Check for invalid GSTINs
            if 'invalid_gstin_flag' in df_with_predictions.columns and df_with_predictions['invalid_gstin_flag'].sum() > 0: 
                patterns.append("Invoices with INVALID GSTINs")
            
            # Check for invalid HSN codes
            if 'invalid_hsn_flag' in df_with_predictions.columns and df_with_predictions['invalid_hsn_flag'].sum() > 0: 
                patterns.append("Invoices with INVALID HSN codes")
            
            # Check for invoices with abnormal amounts (Z-score > 3)
            if 'Amount_zscore' in df_with_predictions.columns and (df_with_predictions['Amount_zscore'].abs() > 3).any(): 
                patterns.append("Invoices with abnormal Amount values (|Z| > 3)")
            
            # Check for GSTINs with a high fraud rate
            if not df_with_predictions.empty:
                gstin_scores = df_with_predictions.groupby('GSTIN')['fraud_detected'].mean()
                if (gstin_scores > 0.5).any(): 
                    patterns.append("GSTINs with >50% fraud rate")
            
            # Check for HSNs with a high fraud rate
            if not df_with_predictions.empty:
                hsn_scores = df_with_predictions.groupby('HSN')['fraud_detected'].mean()
                if (hsn_scores > 0.5).any(): 
                    patterns.append("HSNs with high fraud usage")
            
            # NEW: Check for duplicated/repeated GSTIN patterns
            if not df_with_predictions.empty:
                gstin_pattern_counts = df_with_predictions['GSTIN'].value_counts()
                if (gstin_pattern_counts > 1).any():
                    patterns.append(f"Duplicated GSTIN patterns ({len(gstin_pattern_counts[gstin_pattern_counts > 1])} GSTINs with multiple transactions)")
            
            # NEW: Check for GSTINs associated with multiple HSN codes
            if not df_with_predictions.empty:
                gstin_hsn_counts = df_with_predictions.groupby('GSTIN')['HSN'].nunique()
                if (gstin_hsn_counts > 3).any():  # Threshold: GSTIN using more than 3 different HSN codes
                    patterns.append(f"GSTINs with multiple HSN associations ({len(gstin_hsn_counts[gstin_hsn_counts > 3])} GSTINs)")
            
            # NEW: Check for HSN codes associated with multiple GSTINs (potential HSN misuse)
            if not df_with_predictions.empty:
                hsn_gstin_counts = df_with_predictions.groupby('HSN')['GSTIN'].nunique()
                if (hsn_gstin_counts > 5).any():  # Threshold: HSN used by more than 5 different GSTINs
                    patterns.append(f"HSN codes with multiple GSTIN associations ({len(hsn_gstin_counts[hsn_gstin_counts > 5])} HSNs)")
            
            # NEW: Check for amount variations within same GSTIN
            if not df_with_predictions.empty:
                gstin_amount_stats = df_with_predictions.groupby('GSTIN')['Amount'].agg(['std', 'count'])
                gstin_amount_stats = gstin_amount_stats[gstin_amount_stats['count'] > 2]  # Only GSTINs with 3+ transactions
                if len(gstin_amount_stats) > 0 and (gstin_amount_stats['std'] > gstin_amount_stats['std'].quantile(0.75)).any():
                    patterns.append("GSTINs with high amount variation")
            
            # NEW: Check for amount variations within same HSN code
            if not df_with_predictions.empty:
                hsn_amount_stats = df_with_predictions.groupby('HSN')['Amount'].agg(['std', 'count'])
                hsn_amount_stats = hsn_amount_stats[hsn_amount_stats['count'] > 3]  # Only HSNs with 4+ transactions
                if len(hsn_amount_stats) > 0 and (hsn_amount_stats['std'] > hsn_amount_stats['std'].quantile(0.75)).any():
                    patterns.append("HSN codes with high amount variation")
            
            # Display detected patterns or a success message
            if patterns:
                st.subheader("⚠️ Detected Risk Patterns")
                for pattern in patterns: 
                    st.error(f"• {pattern}")
            else:
                st.success("No significant risk patterns detected with current filters.")
            
            # Display detailed dataframes for detected patterns
            st.subheader("Pattern Details")
            col1, col2 = st.columns(2)
            
            with col1:
                # Display invoices with invalid GSTINs
                if 'invalid_gstin_flag' in df_with_predictions.columns:
                    invalid_gstins = df_with_predictions[df_with_predictions['invalid_gstin_flag'] == 1]
                    if not invalid_gstins.empty:
                        st.write(f"**Invoices with Invalid GSTINs ({len(invalid_gstins)})**")
                        st.dataframe(invalid_gstins[['Invoice Number', 'GSTIN', 'Amount', 'fraud_score']].head(10))
                
                # Display GSTINs with multiple HSN associations
                if not df_with_predictions.empty:
                    gstin_hsn_counts = df_with_predictions.groupby('GSTIN')['HSN'].nunique().reset_index()
                    multi_hsn_gstins = gstin_hsn_counts[gstin_hsn_counts['HSN'] > 3].sort_values('HSN', ascending=False)
                    if not multi_hsn_gstins.empty:
                        st.write(f"**GSTINs with Multiple HSN Associations ({len(multi_hsn_gstins)})**")
                        st.dataframe(multi_hsn_gstins.rename(columns={'HSN': 'Unique_HSN_Count'}).head(10))
                
                # Display GSTINs with high amount variation
                if not df_with_predictions.empty:
                    gstin_amount_stats = df_with_predictions.groupby('GSTIN')['Amount'].agg(['mean', 'std', 'count']).reset_index()
                    gstin_amount_stats = gstin_amount_stats[gstin_amount_stats['count'] > 2]
                    if len(gstin_amount_stats) > 0:
                        high_var_gstins = gstin_amount_stats[gstin_amount_stats['std'] > gstin_amount_stats['std'].quantile(0.75)]
                        if not high_var_gstins.empty:
                            st.write(f"**GSTINs with High Amount Variation ({len(high_var_gstins)})**")
                            st.dataframe(high_var_gstins.sort_values('std', ascending=False).head(10))
            
            with col2:
                # Display invoices with abnormal amounts
                if 'Amount_zscore' in df_with_predictions.columns:
                    abnormal_amounts = df_with_predictions[df_with_predictions['Amount_zscore'].abs() > 3]
                    if not abnormal_amounts.empty:
                        st.write(f"**Invoices with Abnormal Amounts ({len(abnormal_amounts)})**")
                        st.dataframe(abnormal_amounts[['Invoice Number', 'GSTIN', 'Amount', 'Amount_zscore', 'fraud_score']].head(10))
                
                # Display HSN codes with multiple GSTIN associations
                if not df_with_predictions.empty:
                    hsn_gstin_counts = df_with_predictions.groupby('HSN')['GSTIN'].nunique().reset_index()
                    multi_gstin_hsns = hsn_gstin_counts[hsn_gstin_counts['GSTIN'] > 5].sort_values('GSTIN', ascending=False)
                    if not multi_gstin_hsns.empty:
                        st.write(f"**HSN Codes with Multiple GSTIN Associations ({len(multi_gstin_hsns)})**")
                        st.dataframe(multi_gstin_hsns.rename(columns={'GSTIN': 'Unique_GSTIN_Count'}).head(10))
                
                # Display HSN codes with high amount variation
                if not df_with_predictions.empty:
                    hsn_amount_stats = df_with_predictions.groupby('HSN')['Amount'].agg(['mean', 'std', 'count']).reset_index()
                    hsn_amount_stats = hsn_amount_stats[hsn_amount_stats['count'] > 3]
                    if len(hsn_amount_stats) > 0:
                        high_var_hsns = hsn_amount_stats[hsn_amount_stats['std'] > hsn_amount_stats['std'].quantile(0.75)]
                        if not high_var_hsns.empty:
                            st.write(f"**HSN Codes with High Amount Variation ({len(high_var_hsns)})**")
                            st.dataframe(high_var_hsns.sort_values('std', ascending=False).head(10))
            
            # Display GSTINs with high fraud rate
            if not df_with_predictions.empty and (gstin_scores > 0.5).any():
                high_risk_gstins = gstin_scores[gstin_scores > 0.5]
                st.write("**High-Risk GSTINs (Fraud Rate > 50%)**")
                st.dataframe(high_risk_gstins.reset_index().rename(columns={'fraud_detected': 'fraud_rate'}).sort_values('fraud_rate', ascending=False))
            
            # NEW: Display detailed analysis of GSTIN-HSN relationships
            st.subheader("GSTIN-HSN Relationship Analysis")
            
            if not df_with_predictions.empty:
                # Create a cross-tabulation of GSTIN vs HSN
                gstin_hsn_matrix = pd.crosstab(df_with_predictions['GSTIN'], df_with_predictions['HSN'])
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Show GSTINs with most diverse HSN usage
                    gstin_diversity = gstin_hsn_matrix.gt(0).sum(axis=1).sort_values(ascending=False)
                    st.write("**GSTINs with Most Diverse HSN Usage**")
                    st.dataframe(gstin_diversity.head(10).reset_index().rename(columns={0: 'Unique_HSN_Count'}))
                
                with col2:
                    # Show HSN codes with widest GSTIN usage
                    hsn_diversity = gstin_hsn_matrix.gt(0).sum(axis=0).sort_values(ascending=False)
                    st.write("**HSN Codes with Widest GSTIN Usage**")
                    st.dataframe(hsn_diversity.head(10).reset_index().rename(columns={0: 'Unique_GSTIN_Count'}))
    
    # TAB 7: DATA MANAGEMENT
    with tab7:
        st.header("Data Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Current Data Summary")
            if st.session_state.combined_data is not None:
                total = len(st.session_state.combined_data)
                extracted = len(st.session_state.combined_data[st.session_state.combined_data['source'] == 'extracted_live'])
                existing = total - extracted
                
                st.metric("Total Records", total)
                st.metric("Existing Training Data", existing)
                st.metric("Newly Extracted Records", extracted)
                
                if st.session_state.fraud_results is not None:
                    flagged = st.session_state.fraud_results['fraud_detected'].sum()
                    st.metric("Total Fraudulent Flags", flagged)
                
        with col2:
            st.subheader("Clear Session Data")
            st.warning("This will clear all invoices extracted during this session and the fraud analysis results.")
            if st.button("Clear All Extracted Data", type="secondary"):
                st.session_state.extracted_invoices = []
                st.session_state.fraud_results = None
                st.session_state.combined_data = load_combined_data() # Reload base data
                st.session_state.model_performance = None
                st.success("Extracted invoices and fraud results cleared!")

if __name__ == "__main__":
    main()