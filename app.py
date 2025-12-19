import streamlit as st
import time
import asyncio
import threading
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime
import os
import sys

# Windows Asyncio Fix
if os.name == 'nt':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import importlib
import src.data_engine
import src.ml_engine
# FORCE RELOAD
try:
    importlib.reload(src.data_engine)
    importlib.reload(src.ml_engine)
except Exception as e:
    print(f"Hot-reload skipped: {e}")

try:
    from src.data_engine import DataManager, CryptoStreamer, StockFetcher
    from src.ml_engine import MLEngine
except ImportError as e:
    st.error(f"Critical Import Error: {e}")
    st.stop()

# Page Configuration
st.set_page_config(
    page_title="Asset Command",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

@st.cache_resource
def get_data_engine_v4():
    """
    Singleton initialization of the Data Engine (V4).
    """
    manager = DataManager()
    def start_loop(loop):
        asyncio.set_event_loop(loop)
        loop.run_forever()
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=start_loop, args=(loop,), daemon=True)
    t.start()
    crypto_stream = CryptoStreamer(manager)
    stock_fetcher = StockFetcher(manager)
    asyncio.run_coroutine_threadsafe(crypto_stream.start_stream(), loop)
    asyncio.run_coroutine_threadsafe(stock_fetcher.start_loop(), loop)
    return manager

# --- PLOTTING HELPERS ---

def create_candle_complex(df, title):
    if df is None or df.empty:
        return go.Figure()

    # Normalize columns
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]

    if 'close' not in df.columns:
        return go.Figure()

    # Calculate Indicators
    df['rsi'] = MLEngine.calculate_rsi(df['close'])
    macd, sig, hist = MLEngine.calculate_macd(df['close'])
    upper, lower = MLEngine.calculate_bollinger_bands(df['close'])

    # Subplots: Price (Row 1), RSI (Row 2), MACD (Row 3)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, 
                        vertical_spacing=0.01, subplot_titles=(title, 'RSI', 'MACD'),
                        row_width=[0.15, 0.15, 0.7])

    # 1. Price + Bollinger
    fig.add_trace(go.Candlestick(
        x=df.index if 'timestamp' not in df else df['timestamp'],
        open=df['open'], high=df['high'], low=df['low'], close=df['close'],
        name='OHLC'
    ), row=1, col=1)
    
    if upper is not None:
        fig.add_trace(go.Scatter(x=df.index, y=upper, mode='lines', line=dict(width=1, color='rgba(255, 255, 255, 0.3)'), name='Upper BB'), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=lower, mode='lines', line=dict(width=1, color='rgba(255, 255, 255, 0.3)'), fill='tonexty', fillcolor='rgba(255, 255, 255, 0.05)', name='Lower BB'), row=1, col=1)

    # 2. RSI
    fig.add_trace(go.Scatter(x=df.index, y=df['rsi'], mode='lines', name='RSI', line=dict(color='#A688FA', width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash="solid", line_color="rgba(255,255,255,0.2)", row=2, col=1)
    fig.add_hline(y=30, line_dash="solid", line_color="rgba(255,255,255,0.2)", row=2, col=1)

    # 3. MACD
    if macd is not None:
        fig.add_trace(go.Bar(x=df.index, y=hist, name='MACD Hist', marker_color='gray'), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=macd, name='MACD', line=dict(color='#50E3C2', width=1.5)), row=3, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=sig, name='Signal', line=dict(color='#F5A623', width=1.5)), row=3, col=1)

    # Minimalist Layout
    fig.update_layout(
        template='plotly_dark', 
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(255,255,255,0.03)',
        margin=dict(l=0, r=0, t=40, b=0), 
        showlegend=False,
        font=dict(family="-apple-system, sans-serif", size=9, color="#ccc"),
        coloraxis_showscale=False
    )
    
    # Force X-Axis to fit data exactly (Fixes "starts from center" issue)
    min_date = df.index[0] if 'timestamp' not in df else df['timestamp'].iloc[0]
    max_date = df.index[-1] if 'timestamp' not in df else df['timestamp'].iloc[-1]
    
    fig.update_xaxes(
        rangeslider_visible=False, 
        showgrid=False,
        range=[min_date, max_date]
    )
    fig.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
    return fig

def create_forecast_chart(future_df, asset_name):
    if future_df.empty:
        return go.Figure()

    fig = go.Figure()
    
    # Forecast Line
    fig.add_trace(go.Scatter(
        x=future_df['step'], y=future_df['forecast'],
        mode='lines+markers', name='Forecast', line=dict(color='#4A90E2', width=2)
    ))
    
    # Confidence Interval
    fig.add_trace(go.Scatter(
        x=future_df['step'], y=future_df['upper'],
        mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'
    ))
    fig.add_trace(go.Scatter(
        x=future_df['step'], y=future_df['lower'],
        mode='lines', fill='tonexty', fillcolor='rgba(74, 144, 226, 0.1)',
        name='95% Confidence', line=dict(width=0)
    ))

    fig.update_layout(
        template='plotly_dark', 
        paper_bgcolor='rgba(0,0,0,0)', 
        plot_bgcolor='rgba(255,255,255,0.03)',
        margin=dict(l=0, r=0, t=15, b=0),
        font=dict(family="-apple-system, sans-serif", size=9),
        showlegend=False
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
    return fig

def create_depth_chart(depth_data, symbol):
    if not depth_data:
        return go.Figure()
    
    bids = pd.DataFrame(depth_data['bids'], columns=['price', 'amount'])
    asks = pd.DataFrame(depth_data['asks'], columns=['price', 'amount'])
    
    bids['total'] = bids['amount'].cumsum()
    asks['total'] = asks['amount'].cumsum()
    
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=bids['price'], y=bids['total'], mode='lines', fill='tozeroy', name='Bids', line_color='#50E3C2')) # Greenish Teal
    fig.add_trace(go.Scatter(x=asks['price'], y=asks['total'], mode='lines', fill='tozeroy', name='Asks', line_color='#ef5350')) # Red
    
    fig.update_layout(
        template='plotly_dark', paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(255,255,255,0.03)',
        margin=dict(l=0, r=0, t=15, b=0),
        font=dict(family="-apple-system, sans-serif", size=9),
        showlegend=False
    )
    return fig

def main():
    manager = get_data_engine_v4()

    # --- CSS: CINEMA GRID ---
    st.markdown("""
    <style>
    /* Global Reset */
    .stApp { background-color: #0d0d0d; color: #f0f0f0; }
    
    /* Zero Padding Layout - Fixed Top Overlap */
    .block-container {
        padding-top: 5rem !important;
        padding-bottom: 2rem !important;
        padding-left: 1rem !important;
        padding-right: 1rem !important;
        max-width: 100vw !important;
    }
    
    /* Bento Styling - Relaxed Height */
    .stContainer {
        background-color: #161616;
        border-radius: 8px;
        padding: 0.8rem;
        border: 1px solid #2d2d2d;
        /* height: 100%; REMOVED to fix cutoff */
        min-height: 100px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.5), 0 2px 4px -1px rgba(0, 0, 0, 0.3);
    }
    
    /* Control Deck Styling */
    div[data-testid="stHorizontalBlock"] > div {
        align-items: center;
    }
    
    /* Headers & Text */
    h1, h2, h3, h4 { margin: 0 !important; font-size: 0.9rem !important; color: #ccc; }
    p, span { font-size: 0.8rem; color: #888; }
    
    /* Metrics */
    [data-testid="stMetricValue"] { font-size: 1.4rem !important; color: #fff; }
    [data-testid="stMetricLabel"] { font-size: 0.7rem !important; color: #777; }
    </style>
    """, unsafe_allow_html=True)

    # Data Accessors
    ohlc_data = manager.ohlcv_data
    depth_data = manager.order_book_data
    history_df = manager.get_history_df()

    # --- ROW 1: CONTROL DECK (Top Bar) ---
    with st.container(border=True):
        st.markdown("<h3 style='text-align: center; color: #fff; margin-bottom: 10px !important;'>STOCKS VISUALIZER / PREDICTOR</h3>", unsafe_allow_html=True)
        # 6 Columns: [Region] [Asset] [NAME] [Price] [High] [Low] [Sync]
        c_reg, c_sel, c_name, c_price, c_high, c_low, c_sync = st.columns([0.6, 1.0, 1.4, 0.8, 0.8, 0.8, 0.4])
        
        with c_reg:
            # Region Selector
            region = st.selectbox("REGION", ["ALL", "US", "INDIA", "CRYPTO", "COMM"], label_visibility="collapsed")

        all_assets = list(ohlc_data.keys())
        india_assets = [a for a in all_assets if '.NS' in a]
        crypto_assets = [a for a in all_assets if '/' in a]
        comm_assets = [a for a in all_assets if '=' in a]
        us_assets = [a for a in all_assets if a not in india_assets + crypto_assets + comm_assets]

        # Filter Logic
        target_list = all_assets
        if region == "INDIA": target_list = india_assets
        elif region == "US": target_list = us_assets
        elif region == "CRYPTO": target_list = crypto_assets
        elif region == "COMM": target_list = comm_assets
        
        with c_sel:
            selected_asset = st.selectbox("ASSET", target_list, label_visibility="collapsed")
            
        # Stats Logic
        if selected_asset and selected_asset in ohlc_data:
            df = ohlc_data[selected_asset]
            last = df.iloc[-1]
            prev = df.iloc[-2] if len(df) > 1 else last
            chg = ((last['close'] - prev['close']) / prev['close']) * 100
            
            # Currency Detection
            curr = "$"
            source = "Real-time (Yahoo)"
            if ".NS" in selected_asset: 
                curr = "₹"
                source = "NSE (15m Delay)"
            elif "/" in selected_asset: 
                curr = "₮"
                source = "Binance Direct"
            elif "=" in selected_asset:
                curr = ""
                source = "Commodities"
            
            # Volatility Calculation
            hist_list = df['close'].tolist()
            vol_score = MLEngine.forecast_volatility(hist_list)
            vol_color = "normal"
            if vol_score > 2.0: vol_color = "off" # High Vol (Red-ish in metric delta)
            
            with c_name:
                # Clean Name Display
                clean_name = selected_asset.replace(".NS", "").replace("/USDT", "").replace("=F", "")
                st.markdown(f"<h2 style='margin:0; padding-top:5px; color:#fff;'>{clean_name}</h2>", unsafe_allow_html=True)
                st.caption(f"{source} • {curr} Currency • Vol: {vol_score:.2f}%")

            with c_price: st.metric("PRICE", f"{curr}{last['close']:,.2f}", f"{chg:.2f}%")
            with c_high: st.metric("HIGH", f"{curr}{df['high'].max():,.2f}")
            with c_low: st.metric("LOW", f"{curr}{df['low'].min():,.2f}")
        else:
            with c_name: st.markdown("<h3>NO DATA</h3>", unsafe_allow_html=True)
            
        with c_sync:
            if st.button("↻", help="Force Sync"): st.rerun()

    # --- ROW 2: CINEMA SPLIT (Main vs Side) ---
    col_main, col_side = st.columns([3, 1]) # 75% | 25%

    # === MAIN STAGE (75%) ===
    with col_main:
        with st.container(border=True):
            if selected_asset and selected_asset in ohlc_data:
                # Main Chart
                fig = create_candle_complex(ohlc_data[selected_asset], f"{selected_asset}")
                fig.update_layout(height=550, margin=dict(l=0, r=0, t=10, b=0))
                st.plotly_chart(fig, use_container_width=True)
                
                # Collapsible Strategy
                with st.expander("Strategy Intelligence", expanded=True):
                    st.markdown("""
                    ### 🧠 **AI Trading Assistant**
                    
                    #### 1. **RSI (Relative Strength Index)**
                    *Momentum Indicator - Speed of price changes.*
                    - **🔴 SELL ZONE (> 70)**: The asset is *Overbought*. Price rose too fast. Expect a pullback or crash.
                    - **🟢 BUY ZONE (< 30)**: The asset is *Oversold*. Price fell too fast. Good value entry point.
                    - **⚪ NEUTRAL (30-70)**: Trend is stable. Hold current positions.

                    #### 2. **MACD (Trend Follower)**
                    *Trend Indicator - Relationship between moving averages.*
                    - **🟢 GOLDEN CROSS**: The MACD line crosses *ABOVE* the Signal line. **Strong Buy Signal**.
                    - **🔴 DEATH CROSS**: The MACD line crosses *BELOW* the Signal line. **Strong Sell Signal**.
                    - **⚪ DIVERGENCE**: If price goes UP but MACD goes DOWN, the trend is weakening. Be careful.

                    #### 3. **Bollinger Bands (Volatility)**
                    *Volatility Indicator - Standard deviation bands.*
                    - **Upper Band Touch**: Price is expensive. frequent rejection point.
                    - **Lower Band Touch**: Price is cheap. frequent bounce point.
                    - **The Squeeze**: If the bands get very narrow, a **Massive Breakout** is imminent. Prepare for volatility.
                    """)
            else:
                st.info("System Initializing... Please Wait.")

    # === SIDE STACK (25%) ===
    with col_side:
        # 1. AI Forecast
        with st.container(border=True):
            st.caption("AI PREDICTION (Linear Regression)")
            if not history_df.empty and selected_asset in history_df.columns:
                hist = history_df[selected_asset].dropna().tolist()
                future_df = MLEngine.forecast_with_conf(hist, steps=5)
                if not future_df.empty:
                    fig_cast = create_forecast_chart(future_df, selected_asset)
                    fig_cast.update_layout(height=180, margin=dict(l=0, r=0, t=5, b=0))
                    st.plotly_chart(fig_cast, use_container_width=True)
                    last_pred = future_df.iloc[-1]
                    st.success(f"Target: {last_pred['forecast']:.2f}")
                    st.caption(f"**Method**: Linear Trend (50p). **Range**: 95% Confidence Cone.")

        # 2. Depth/Liquidity
        if selected_asset and selected_asset in depth_data:
            with st.container(border=True):
                st.caption("MARKET DEPTH")
                fig_depth = create_depth_chart(depth_data[selected_asset], selected_asset)
                fig_depth.update_layout(height=150, title=None, margin=dict(l=0, r=0, t=5, b=0))
                st.plotly_chart(fig_depth, use_container_width=True)
        
        # 3. Correlation (Enhanced)
        with st.container(border=True):
            st.caption("CORRELATION MATRIX")
            if not history_df.empty:
                # Filter for just a few assets to keep it readable, or top correlated
                corr = MLEngine.calculate_correlations(history_df)
                
                # Plotly Heatmap with Values
                fig_corr = px.imshow(
                    corr, 
                    text_auto=".2f",
                    color_continuous_scale='RdBu_r', 
                    zmin=-1, zmax=1,
                    aspect="auto"
                )
                fig_corr.update_layout(
                    height=250, 
                    template='plotly_dark', 
                    margin=dict(l=0, r=0, t=0, b=0), 
                    coloraxis_showscale=False, 
                    paper_bgcolor='rgba(0,0,0,0)',
                    font=dict(size=8)
                )
                st.plotly_chart(fig_corr, use_container_width=True)

    time.sleep(1)
    st.rerun()

if __name__ == "__main__":
    main()
