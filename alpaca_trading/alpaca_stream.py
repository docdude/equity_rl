"""
Alpaca WebSocket Streaming

Real-time streaming for:
- Trade updates (order status, fills, cancellations)
- Market data (quotes, trades, bars)
- News feeds

Uses alpaca-py TradingStream and DataStream for WebSocket connections.

Author: AI Assistant
Date: October 11, 2025
"""

import os
import asyncio
import logging
from typing import Callable, Optional, List, Dict
from datetime import datetime
from threading import Thread

try:
    from alpaca.trading.stream import TradingStream
    from alpaca.data.live import StockDataStream
    ALPACA_STREAM_AVAILABLE = True
except ImportError:
    ALPACA_STREAM_AVAILABLE = False


class AlpacaTradeStream:
    """
    WebSocket stream for real-time trade updates (order status changes).
    
    Provides real-time notifications when:
    - Orders are filled
    - Orders are partially filled
    - Orders are cancelled
    - Orders are rejected
    - Order status changes
    
    Usage:
        stream = AlpacaTradeStream(paper=True)
        
        def on_trade_update(update):
            print(f"Order {update.order.id}: {update.event}")
        
        stream.subscribe(on_trade_update)
        stream.start()  # Non-blocking
        
        # Later...
        stream.stop()
    """
    
    def __init__(self, paper: bool = True):
        """
        Initialize trade stream.
        
        Args:
            paper: Use paper trading (True) or live (False)
        """
        if not ALPACA_STREAM_AVAILABLE:
            raise ImportError(
                "alpaca-py required for streaming. "
                "Install: pip install alpaca-py"
            )
        
        self.paper = paper
        self.stream = None
        self.thread = None
        self.running = False
        self.callbacks: List[Callable] = []
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def subscribe(self, callback: Callable):
        """
        Subscribe to trade updates.
        
        Args:
            callback: Function called on each update.
                      Receives TradeUpdate object with:
                      - event: 'new', 'fill', 'partial_fill', 'canceled', etc.
                      - order: COMPLETE Order object (same as REST API)
                                Contains ALL fields: id, symbol, side, qty,
                                filled_qty, filled_avg_price, status, prices,
                                timestamps, position_intent, etc.
                      - timestamp: Event timestamp
                      - price: Execution price (if filled)
                      - qty: Quantity filled (for this event)
                      - position_qty: Total position size after this event
                      - execution_id: Unique execution ID (for fills)
        
        Note: The order object contains the complete order data, so you
              don't need to call the REST API to get order details!
        
        Example:
            def my_handler(update):
                if update.event == 'fill':
                    print(f"Order filled: {update.order.symbol}")
            
            stream.subscribe(my_handler)
        """
        if callback not in self.callbacks:
            self.callbacks.append(callback)
            self.logger.info(f"Subscribed callback: {callback.__name__}")
    
    def unsubscribe(self, callback: Callable):
        """Unsubscribe a callback."""
        if callback in self.callbacks:
            self.callbacks.remove(callback)
            self.logger.info(f"Unsubscribed callback: {callback.__name__}")
    
    def _create_handler(self):
        """Create the async handler for trade updates."""
        async def on_trade_update(data):
            """Internal handler that dispatches to all callbacks."""
            self.logger.debug(
                f"Trade update: {data.event} for {data.order.symbol}"
            )
            
            # Call all subscribed callbacks
            for callback in self.callbacks:
                try:
                    callback(data)
                except Exception as e:
                    self.logger.error(
                        f"Error in callback {callback.__name__}: {e}"
                    )
        
        return on_trade_update
    
    def _create_stream(self):
        """Create TradingStream instance."""
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if not api_key or not secret_key:
            raise ValueError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set"
            )
        
        self.stream = TradingStream(
            api_key=api_key,
            secret_key=secret_key,
            paper=self.paper
        )
        
        # Subscribe to trade updates with our handler
        handler = self._create_handler()
        self.stream.subscribe_trade_updates(handler)
    
    def start(self):
        """
        Start listening for trade updates (non-blocking).
        
        Runs WebSocket connection in background thread.
        """
        if self.running:
            self.logger.warning("Stream already running")
            return
        
        self.logger.info("Starting trade stream...")
        
        def run_stream():
            """Run event loop in thread."""
            try:
                self._create_stream()
                self.running = True
                self.logger.info("✅ Trade stream connected")
                # TradingStream.run() creates its own event loop
                self.stream.run()
            except Exception as e:
                self.logger.error(f"Stream error: {e}")
                self.running = False
        
        self.thread = Thread(target=run_stream, daemon=True)
        self.thread.start()
        
        # Give stream time to connect
        import time
        time.sleep(2)
    
    def stop(self):
        """Stop the stream and cleanup."""
        if not self.running:
            return
        
        self.logger.info("Stopping trade stream...")
        self.running = False
        
        if self.stream:
            try:
                self.stream.stop()
            except Exception as e:
                self.logger.error(f"Error stopping stream: {e}")
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        
        self.logger.info("✅ Trade stream stopped")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class AlpacaMarketDataStream:
    """
    WebSocket stream for real-time market data.
    
    Provides real-time:
    - Quotes (bid/ask/last)
    - Trades (price, volume)
    - Bars (OHLCV candles)
    
    Usage:
        stream = AlpacaMarketDataStream()
        
        def on_quote(quote):
            print(f"{quote.symbol}: ${quote.ask_price}")
        
        stream.subscribe_quotes(['AAPL', 'TSLA'], on_quote)
        stream.start()
    """
    
    def __init__(self):
        """Initialize market data stream."""
        if not ALPACA_STREAM_AVAILABLE:
            raise ImportError(
                "alpaca-py required for streaming. "
                "Install: pip install alpaca-py"
            )
        
        self.stream = None
        self.loop = None
        self.thread = None
        self.running = False
        
        # Track subscriptions
        self.quote_callbacks: Dict[str, List[Callable]] = {}
        self.trade_callbacks: Dict[str, List[Callable]] = {}
        self.bar_callbacks: Dict[str, List[Callable]] = {}
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def subscribe_quotes(
        self,
        symbols: List[str],
        callback: Callable
    ):
        """
        Subscribe to real-time quotes.
        
        Args:
            symbols: List of ticker symbols
            callback: Function called on each quote.
                     Receives Quote object with:
                     - symbol: Ticker symbol
                     - bid_price: Bid price
                     - ask_price: Ask price
                     - bid_size: Bid size
                     - ask_size: Ask size
                     - timestamp: Quote timestamp
        """
        for symbol in symbols:
            if symbol not in self.quote_callbacks:
                self.quote_callbacks[symbol] = []
            if callback not in self.quote_callbacks[symbol]:
                self.quote_callbacks[symbol].append(callback)
        
        self.logger.info(f"Subscribed to quotes: {symbols}")
    
    def subscribe_trades(
        self,
        symbols: List[str],
        callback: Callable
    ):
        """
        Subscribe to real-time trades.
        
        Args:
            symbols: List of ticker symbols
            callback: Function called on each trade.
                     Receives Trade object with:
                     - symbol: Ticker symbol
                     - price: Trade price
                     - size: Trade size
                     - timestamp: Trade timestamp
        """
        for symbol in symbols:
            if symbol not in self.trade_callbacks:
                self.trade_callbacks[symbol] = []
            if callback not in self.trade_callbacks[symbol]:
                self.trade_callbacks[symbol].append(callback)
        
        self.logger.info(f"Subscribed to trades: {symbols}")
    
    def subscribe_bars(
        self,
        symbols: List[str],
        callback: Callable
    ):
        """
        Subscribe to real-time bars (OHLCV).
        
        Args:
            symbols: List of ticker symbols
            callback: Function called on each bar.
                     Receives Bar object with:
                     - symbol: Ticker symbol
                     - open, high, low, close: OHLC prices
                     - volume: Volume
                     - timestamp: Bar timestamp
        """
        for symbol in symbols:
            if symbol not in self.bar_callbacks:
                self.bar_callbacks[symbol] = []
            if callback not in self.bar_callbacks[symbol]:
                self.bar_callbacks[symbol].append(callback)
        
        self.logger.info(f"Subscribed to bars: {symbols}")
    
    def _create_stream(self):
        """Create StockDataStream instance."""
        api_key = os.getenv('ALPACA_API_KEY')
        secret_key = os.getenv('ALPACA_SECRET_KEY')
        
        if not api_key or not secret_key:
            raise ValueError(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set"
            )
        
        self.stream = StockDataStream(
            api_key=api_key,
            secret_key=secret_key
        )
        
        # Register quote handler
        if self.quote_callbacks:
            async def on_quote(quote):
                symbol = quote.symbol
                if symbol in self.quote_callbacks:
                    for callback in self.quote_callbacks[symbol]:
                        try:
                            callback(quote)
                        except Exception as e:
                            self.logger.error(
                                f"Error in quote callback: {e}"
                            )
            
            self.stream.subscribe_quotes(
                on_quote,
                *list(self.quote_callbacks.keys())
            )
        
        # Register trade handler
        if self.trade_callbacks:
            async def on_trade(trade):
                symbol = trade.symbol
                if symbol in self.trade_callbacks:
                    for callback in self.trade_callbacks[symbol]:
                        try:
                            callback(trade)
                        except Exception as e:
                            self.logger.error(
                                f"Error in trade callback: {e}"
                            )
            
            self.stream.subscribe_trades(
                on_trade,
                *list(self.trade_callbacks.keys())
            )
        
        # Register bar handler
        if self.bar_callbacks:
            async def on_bar(bar):
                symbol = bar.symbol
                if symbol in self.bar_callbacks:
                    for callback in self.bar_callbacks[symbol]:
                        try:
                            callback(bar)
                        except Exception as e:
                            self.logger.error(
                                f"Error in bar callback: {e}"
                            )
            
            self.stream.subscribe_bars(
                on_bar,
                *list(self.bar_callbacks.keys())
            )
    
    def start(self):
        """Start listening for market data (non-blocking)."""
        if self.running:
            self.logger.warning("Stream already running")
            return
        
        if not (self.quote_callbacks or self.trade_callbacks or
                self.bar_callbacks):
            self.logger.warning(
                "No subscriptions. Use subscribe_quotes/trades/bars first."
            )
            return
        
        self.logger.info("Starting market data stream...")
        
        def run_stream():
            """Run event loop in thread."""
            self.loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self.loop)
            
            try:
                self._create_stream()
                self.running = True
                self.logger.info("✅ Market data stream connected")
                self.stream.run()
            except Exception as e:
                self.logger.error(f"Stream error: {e}")
                self.running = False
            finally:
                self.loop.close()
        
        self.thread = Thread(target=run_stream, daemon=True)
        self.thread.start()
    
    def stop(self):
        """Stop the stream and cleanup."""
        if not self.running:
            return
        
        self.logger.info("Stopping market data stream...")
        self.running = False
        
        if self.stream:
            try:
                self.stream.stop()
            except Exception as e:
                self.logger.error(f"Error stopping stream: {e}")
        
        if self.loop and self.loop.is_running():
            self.loop.call_soon_threadsafe(self.loop.stop)
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=5)
        
        self.logger.info("✅ Market data stream stopped")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


# Helper function to create trade stream
def create_trade_stream(paper: bool = True) -> AlpacaTradeStream:
    """
    Create and return a trade stream instance.
    
    Args:
        paper: Use paper trading (True) or live (False)
    
    Returns:
        AlpacaTradeStream instance
    
    Usage:
        stream = create_trade_stream(paper=True)
        stream.subscribe(my_callback)
        stream.start()
    """
    return AlpacaTradeStream(paper=paper)


# Helper function to create market data stream
def create_market_data_stream() -> AlpacaMarketDataStream:
    """
    Create and return a market data stream instance.
    
    Returns:
        AlpacaMarketDataStream instance
    
    Usage:
        stream = create_market_data_stream()
        stream.subscribe_quotes(['AAPL'], my_callback)
        stream.start()
    """
    return AlpacaMarketDataStream()
