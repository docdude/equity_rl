"""
Broker Abstraction Interface

Unified interface for broker integration supporting multiple brokers
(Alpaca, Interactive Brokers, TD Ameritrade, etc.) and execution modes
(simulated, paper trading, live trading).

Author: AI Assistant
Date: October 7, 2025
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional
from enum import Enum


class OrderStatus(Enum):
    """Order status enumeration."""
    SUBMITTED = "submitted"
    PENDING = "pending"
    ACCEPTED = "accepted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"
    EXPIRED = "expired"
    NOT_FOUND = "not_found"  # Order no longer exists at broker


class OrderSide(Enum):
    """Order side enumeration."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order type enumeration."""
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


@dataclass
class BrokerOrder:
    """Unified order representation across brokers with complete Alpaca fields."""
    # Core identification
    order_id: str
    symbol: str
    side: OrderSide
    qty: int
    order_type: OrderType
    status: OrderStatus
    
    # Timestamps (required)
    submitted_at: datetime
    
    # Timestamps (optional)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    canceled_at: Optional[datetime] = None
    expired_at: Optional[datetime] = None
    failed_at: Optional[datetime] = None
    expires_at: Optional[datetime] = None
    replaced_at: Optional[datetime] = None
    
    # Execution details
    filled_qty: int = 0
    avg_fill_price: Optional[float] = None
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    commission: float = 0.0
    time_in_force: str = "day"
    extended_hours: bool = False
    
    # Order identification
    client_order_id: Optional[str] = None
    asset_id: Optional[str] = None
    
    # Order classification
    order_class: str = "simple"
    position_intent: Optional[str] = None
    asset_class: Optional[str] = None
    
    # Advanced order types
    notional: Optional[str] = None
    ratio_qty: Optional[float] = None
    trail_price: Optional[str] = None
    trail_percent: Optional[str] = None
    hwm: Optional[str] = None
    
    # Order relationships
    replaces: Optional[str] = None
    replaced_by: Optional[str] = None
    legs: Optional[list] = None
    
    def is_filled(self) -> bool:
        """Check if order is completely filled."""
        return self.status == OrderStatus.FILLED
    
    def is_active(self) -> bool:
        """Check if order is still active (not terminal state)."""
        return self.status in [
            OrderStatus.SUBMITTED,
            OrderStatus.PENDING,
            OrderStatus.ACCEPTED,
            OrderStatus.PARTIAL
        ]
    
    def fill_percentage(self) -> float:
        """Get fill percentage."""
        if self.qty == 0:
            return 0.0
        return (self.filled_qty / self.qty) * 100


@dataclass
class BrokerPosition:
    """Unified position representation across brokers."""
    symbol: str
    qty: int
    side: str  # 'long' or 'short'
    avg_entry_price: float
    current_price: float
    market_value: float
    cost_basis: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    
    def is_long(self) -> bool:
        """Check if position is long."""
        return self.qty > 0 and self.side == 'long'
    
    def is_short(self) -> bool:
        """Check if position is short."""
        return self.qty < 0 or self.side == 'short'


@dataclass
class BrokerAccount:
    """Unified account information across brokers."""
    account_id: str
    status: str
    buying_power: float
    cash: float
    portfolio_value: float
    equity: float
    last_equity: float
    currency: str = "USD"
    day_trade_count: int = 0
    pattern_day_trader: bool = False
    
    def daily_pnl(self) -> float:
        """Calculate daily P&L."""
        return self.equity - self.last_equity
    
    def daily_return(self) -> float:
        """Calculate daily return percentage."""
        if self.last_equity == 0:
            return 0.0
        return (self.daily_pnl() / self.last_equity) * 100


class BrokerInterface(ABC):
    """
    Abstract broker interface for unified trading operations.
    
    This interface allows swapping between different brokers and execution modes
    without changing the rest of the codebase.
    """
    
    @abstractmethod
    def connect(self) -> bool:
        """
        Establish connection to broker.
        
        Returns:
            True if connection successful, False otherwise
        """
        pass
    
    @abstractmethod
    def disconnect(self) -> bool:
        """
        Close connection to broker.
        
        Returns:
            True if disconnection successful, False otherwise
        """
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        """
        Check if currently connected to broker.
        
        Returns:
            True if connected, False otherwise
        """
        pass
    
    @abstractmethod
    def get_account_info(self) -> BrokerAccount:
        """
        Get account information.
        
        Returns:
            BrokerAccount with account details
        """
        pass
    
    @abstractmethod
    def get_positions(self) -> List[BrokerPosition]:
        """
        Get current positions.
        
        Returns:
            List of BrokerPosition objects
        """
        pass
    
    @abstractmethod
    def get_position(self, symbol: str) -> Optional[BrokerPosition]:
        """
        Get position for specific symbol.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            BrokerPosition if position exists, None otherwise
        """
        pass
    
    @abstractmethod
    def place_order(
        self,
        symbol: str,
        qty: int,
        side: OrderSide,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        time_in_force: str = "day",
        client_order_id: Optional[str] = None
    ) -> Optional[str]:
        """
        Place an order.
        
        Args:
            symbol: Stock ticker symbol
            qty: Quantity to trade (positive integer)
            side: OrderSide.BUY or OrderSide.SELL
            order_type: Type of order (market, limit, stop, etc.)
            limit_price: Limit price for limit orders
            stop_price: Stop price for stop orders
            time_in_force: 'day', 'gtc', 'ioc', 'fok'
            client_order_id: Optional client-specified order ID
            
        Returns:
            Order ID if successful, None if failed
        """
        pass
    
    @abstractmethod
    def get_order_status(self, order_id: str) -> Optional[BrokerOrder]:
        """
        Get order status by ID.
        
        Args:
            order_id: Order ID
            
        Returns:
            BrokerOrder if found, None otherwise
        """
        pass
    
    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """
        Cancel pending order.
        
        Args:
            order_id: Order ID to cancel
            
        Returns:
            True if cancellation successful, False otherwise
        """
        pass
    
    @abstractmethod
    def cancel_all_orders(self) -> bool:
        """
        Cancel all open orders.
        
        Returns:
            True if cancellation successful, False otherwise
        """
        pass
    
    @abstractmethod
    def get_current_price(self, symbol: str) -> Optional[float]:
        """
        Get current market price for symbol.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Current price if available, None otherwise
        """
        pass
    
    @abstractmethod
    def get_quote(self, symbol: str) -> Optional[Dict]:
        """
        Get detailed quote for symbol.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            Dict with bid, ask, last, volume, etc.
        """
        pass
    
    @abstractmethod
    def is_market_open(self) -> bool:
        """
        Check if market is currently open.
        
        Returns:
            True if market is open, False otherwise
        """
        pass
    
    @abstractmethod
    def get_market_hours(self) -> Dict:
        """
        Get market hours and status.
        
        Returns:
            Dict with next_open, next_close, is_open
        """
        pass
    
    # Optional methods with default implementations
    def wait_for_fill(
        self,
        order_id: str,
        timeout_seconds: int = 30,
        poll_interval: float = 0.5
    ) -> Optional[BrokerOrder]:
        """
        Wait for order to fill.
        
        Args:
            order_id: Order ID to monitor
            timeout_seconds: Maximum time to wait
            poll_interval: Polling interval in seconds
            
        Returns:
            BrokerOrder when filled/cancelled/rejected, None on timeout
        """
        import time
        start_time = time.time()
        
        while time.time() - start_time < timeout_seconds:
            order = self.get_order_status(order_id)
            if order and not order.is_active():
                return order
            time.sleep(poll_interval)
        
        return None
    
    def place_order_with_confirmation(
        self,
        symbol: str,
        qty: int,
        side: OrderSide,
        order_type: OrderType = OrderType.MARKET,
        timeout_seconds: int = 30,
        **kwargs
    ) -> Optional[BrokerOrder]:
        """
        Place order and wait for fill confirmation.
        
        Args:
            symbol: Stock ticker symbol
            qty: Quantity to trade
            side: OrderSide.BUY or OrderSide.SELL
            order_type: Type of order
            timeout_seconds: Maximum time to wait for fill
            **kwargs: Additional order parameters
            
        Returns:
            BrokerOrder when filled, None if failed or timeout
        """
        order_id = self.place_order(
            symbol, qty, side, order_type, **kwargs
        )
        if not order_id:
            return None
        
        return self.wait_for_fill(order_id, timeout_seconds)
    
    def get_positions_dict(self) -> Dict[str, BrokerPosition]:
        """
        Get positions as dictionary keyed by symbol.
        
        Returns:
            Dict mapping symbol to BrokerPosition
        """
        positions = self.get_positions()
        return {pos.symbol: pos for pos in positions}
    
    def has_position(self, symbol: str) -> bool:
        """
        Check if position exists for symbol.
        
        Args:
            symbol: Stock ticker symbol
            
        Returns:
            True if position exists, False otherwise
        """
        position = self.get_position(symbol)
        return position is not None and position.qty != 0
