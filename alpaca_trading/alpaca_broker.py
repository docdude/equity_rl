"""
Enhanced Alpaca Broker Implementation

Production-ready Alpaca broker connector implementing BrokerInterface
with retry logic, error handling, and health monitoring.

Uses the official alpaca-py SDK (recommended by Alpaca Markets).

Author: AI Assistant
Date: October 7, 2025
"""

try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import (
        MarketOrderRequest, LimitOrderRequest, StopOrderRequest
    )
    from alpaca.trading.enums import OrderSide as AlpacaOrderSide
    from alpaca.trading.enums import TimeInForce
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import (
        StockLatestQuoteRequest,
        StockLatestTradeRequest
    )
    ALPACA_AVAILABLE = True
except ImportError:
    ALPACA_AVAILABLE = False

import os
import time
import logging
from datetime import datetime
from typing import Dict, List, Optional

from broker_framework.broker_interface import (
    BrokerInterface,
    BrokerOrder,
    BrokerPosition,
    BrokerAccount,
    OrderStatus,
    OrderSide,
    OrderType
)


class AlpacaBroker(BrokerInterface):
    """
    Alpaca Markets broker implementation.
    
    Supports both paper trading and live trading with comprehensive
    error handling, retry logic, and health monitoring.
    """
    
    def __init__(self, paper_trading: bool = True, max_retries: int = 3,
                 api_key: str | None = None, secret_key: str | None = None):
        """
        Initialize Alpaca broker connection.
        
        Args:
            paper_trading: Use paper trading (True) or live trading (False)
            max_retries: Maximum connection retry attempts
            api_key: Explicit API key (overrides ALPACA_API_KEY env var)
            secret_key: Explicit secret key (overrides ALPACA_SECRET_KEY env var)
        """
        if not ALPACA_AVAILABLE:
            raise ImportError(
                "alpaca-py required. "
                "Install: pip install alpaca-py"
            )
        
        self.paper_trading = paper_trading
        self.max_retries = max_retries
        self._explicit_api_key = api_key
        self._explicit_secret_key = secret_key
        self.trading_client = None
        self.data_client = None
        self.connected = False
        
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
        
        # Connection health tracking
        self.last_successful_call = None
        self.consecutive_errors = 0
        self.total_api_calls = 0
        self.failed_api_calls = 0
        
        # Market hours cache (refreshed every 5 minutes)
        self._market_status_cache = None
        self._market_status_cache_time = None
    
    def connect(self) -> bool:
        """Establish connection with retry logic."""
        # Get API credentials (explicit params override env vars)
        api_key = self._explicit_api_key or os.getenv('ALPACA_API_KEY')
        secret_key = self._explicit_secret_key or os.getenv('ALPACA_SECRET_KEY')
        
        if not api_key or not secret_key:
            self.logger.error(
                "ALPACA_API_KEY and ALPACA_SECRET_KEY must be set"
            )
            return False
        
        # Retry connection
        for attempt in range(self.max_retries):
            try:
                self.logger.info(
                    f"Connecting to Alpaca (attempt {attempt + 1}/"
                    f"{self.max_retries})..."
                )
                
                # Initialize trading client
                self.trading_client = TradingClient(
                    api_key=api_key,
                    secret_key=secret_key,
                    paper=self.paper_trading
                )
                
                # Initialize data client for market data
                self.data_client = StockHistoricalDataClient(
                    api_key=api_key,
                    secret_key=secret_key
                )
                
                # Test connection
                account = self.trading_client.get_account()
                self.connected = True
                self.last_successful_call = datetime.now()
                self.consecutive_errors = 0
                
                mode = (
                    "Paper Trading" if self.paper_trading
                    else "Live Trading"
                )
                self.logger.info(
                    f"✅ Connected to Alpaca {mode} - "
                    f"Account: {account.status}"
                )
                return True
                
            except Exception as e:
                self.logger.warning(
                    f"Connection attempt {attempt + 1} failed: {e}"
                )
                if attempt < self.max_retries - 1:
                    sleep_time = 2 ** attempt  # Exponential backoff
                    self.logger.info(f"Retrying in {sleep_time} seconds...")
                    time.sleep(sleep_time)
        
        self.logger.error(
            f"Failed to connect after {self.max_retries} attempts"
        )
        return False
    
    def disconnect(self) -> bool:
        """Close connection."""
        self.trading_client = None
        self.data_client = None
        self.connected = False
        self.logger.info("Disconnected from Alpaca")
        return True
    
    def is_connected(self) -> bool:
        """Check connection status."""
        if not self.connected or not self.trading_client:
            return False
        
        # Optionally verify with ping
        try:
            self.trading_client.get_clock()
            return True
        except Exception:
            self.connected = False
            return False
    
    def _record_api_call(self, success: bool):
        """Track API call success/failure."""
        self.total_api_calls += 1
        if success:
            self.last_successful_call = datetime.now()
            self.consecutive_errors = 0
        else:
            self.failed_api_calls += 1
            self.consecutive_errors += 1
    
    def _execute_with_retry(self, func, *args, **kwargs):
        """Execute API call with retry logic."""
        for attempt in range(self.max_retries):
            try:
                result = func(*args, **kwargs)
                self._record_api_call(success=True)
                return result
            except Exception as e:
                self._record_api_call(success=False)
                self.logger.warning(
                    f"API call failed (attempt {attempt + 1}): {e}"
                )
                if attempt < self.max_retries - 1:
                    time.sleep(2 ** attempt)
                else:
                    raise
    
    def is_market_open(self) -> Dict:
        """
        Check if market is currently open.
        
        Returns:
            Dict with market status:
            {
                'is_open': bool,
                'next_open': str (ISO format),
                'next_close': str (ISO format),
                'timestamp': str (ISO format)
            }
        
        Note: Results are cached for 5 minutes to avoid excessive API calls.
        """
        from datetime import timedelta
        
        # Check cache (refresh every 5 minutes)
        if self._market_status_cache and self._market_status_cache_time:
            cache_age = datetime.now() - self._market_status_cache_time
            if cache_age < timedelta(minutes=5):
                return self._market_status_cache
        
        try:
            clock = self._execute_with_retry(self.trading_client.get_clock)
            
            status = {
                'is_open': clock.is_open,
                'next_open': (
                    clock.next_open.isoformat() if clock.next_open else None
                ),
                'next_close': (
                    clock.next_close.isoformat() if clock.next_close else None
                ),
                'timestamp': clock.timestamp.isoformat()
            }
            
            # Update cache
            self._market_status_cache = status
            self._market_status_cache_time = datetime.now()
            
            return status
            
        except Exception as e:
            self.logger.error(f"Failed to get market status: {e}")
            # Return conservative default (assume closed)
            return {
                'is_open': False,
                'next_open': None,
                'next_close': None,
                'timestamp': datetime.now().isoformat(),
                'error': str(e)
            }
    
    def get_account_info(self) -> BrokerAccount:
        """Get account information."""
        account = self._execute_with_retry(
            self.trading_client.get_account
        )
        
        return BrokerAccount(
            account_id=account.id,
            status=account.status.value,
            buying_power=float(account.buying_power),
            cash=float(account.cash),
            portfolio_value=float(account.portfolio_value),
            equity=float(account.equity),
            last_equity=float(account.last_equity),
            currency=account.currency,
            day_trade_count=int(account.daytrade_count),
            pattern_day_trader=bool(account.pattern_day_trader)
        )
    
    def get_positions(self) -> List[BrokerPosition]:
        """Get all positions."""
        positions = self._execute_with_retry(
            self.trading_client.get_all_positions
        )
        
        broker_positions = []
        for pos in positions:
            broker_positions.append(BrokerPosition(
                symbol=pos.symbol,
                qty=int(pos.qty),
                side='long' if int(pos.qty) > 0 else 'short',
                avg_entry_price=float(pos.avg_entry_price),
                current_price=float(pos.current_price),
                market_value=float(pos.market_value),
                cost_basis=float(pos.cost_basis),
                unrealized_pnl=float(pos.unrealized_pl),
                unrealized_pnl_pct=float(pos.unrealized_plpc) * 100
            ))
        
        return broker_positions
    
    def get_position(self, symbol: str) -> Optional[BrokerPosition]:
        """Get position for specific symbol."""
        try:
            pos = self._execute_with_retry(
                self.trading_client.get_open_position,
                symbol
            )
            
            return BrokerPosition(
                symbol=pos.symbol,
                qty=int(pos.qty),
                side='long' if int(pos.qty) > 0 else 'short',
                avg_entry_price=float(pos.avg_entry_price),
                current_price=float(pos.current_price),
                market_value=float(pos.market_value),
                cost_basis=float(pos.cost_basis),
                unrealized_pnl=float(pos.unrealized_pl),
                unrealized_pnl_pct=float(pos.unrealized_plpc) * 100
            )
        except Exception:
            # Position doesn't exist
            return None
    
    def place_order(
        self,
        symbol: str,
        qty: int,
        side: OrderSide,
        order_type: OrderType = OrderType.MARKET,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        time_in_force: str = "day",
        client_order_id: Optional[str] = None,
        extended_hours: bool = False
    ) -> Optional[str]:
        """Place an order."""
        try:
            # Round prices to 2 decimals to avoid sub-penny pricing errors
            # Alpaca rejects prices like $245.3945 - must be $245.39
            if limit_price is not None:
                limit_price = round(limit_price, 2)
            if stop_price is not None:
                stop_price = round(stop_price, 2)
            
            # Convert enums to alpaca-py format
            alpaca_side = (
                AlpacaOrderSide.BUY if side == OrderSide.BUY
                else AlpacaOrderSide.SELL
            )
            alpaca_tif = TimeInForce[time_in_force.upper()]
            
            # Build order request based on type
            if order_type == OrderType.MARKET:
                order_request = MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=alpaca_side,
                    time_in_force=alpaca_tif,
                    client_order_id=client_order_id,
                    extended_hours=extended_hours
                )
            elif order_type == OrderType.LIMIT:
                order_request = LimitOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=alpaca_side,
                    time_in_force=alpaca_tif,
                    limit_price=limit_price,
                    client_order_id=client_order_id,
                    extended_hours=extended_hours
                )
            elif order_type == OrderType.STOP:
                order_request = StopOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=alpaca_side,
                    time_in_force=alpaca_tif,
                    stop_price=stop_price,
                    client_order_id=client_order_id,
                    extended_hours=extended_hours
                )
            else:
                raise ValueError(f"Unsupported order type: {order_type}")
            
            order = self._execute_with_retry(
                self.trading_client.submit_order,
                order_request
            )
            
            self.logger.info(
                f"Order placed: {side.value} {qty} {symbol} "
                f"@ {order_type.value}"
            )
            return order.id
            
        except Exception as e:
            self.logger.error(f"Failed to place order for {symbol}: {e}")
            return None
    
    def wait_for_fill(
        self,
        order_id: str,
        timeout: int = 60,
        poll_interval: float = 0.5
    ) -> Optional[BrokerOrder]:
        """
        Wait for order to be filled.
        
        Args:
            order_id: Order ID to monitor
            timeout: Maximum wait time in seconds
            poll_interval: Time between status checks in seconds
            
        Returns:
            BrokerOrder if filled, None if timeout or cancelled
        """
        import time
        start_time = time.time()
        
        while (time.time() - start_time) < timeout:
            order = self.get_order_status(order_id)
            
            if not order:
                return None
            
            if order.status == OrderStatus.FILLED:
                return order
            elif order.status in [
                OrderStatus.CANCELLED,
                OrderStatus.REJECTED,
                OrderStatus.EXPIRED
            ]:
                self.logger.warning(
                    f"Order {order_id} ended with status: "
                    f"{order.status.value}"
                )
                return None
            
            time.sleep(poll_interval)
        
        self.logger.warning(f"Order {order_id} fill timeout after {timeout}s")
        return None
    
    def get_order_status(self, order_id: str) -> Optional[BrokerOrder]:
        """Get order status."""
        try:
            order = self._execute_with_retry(
                self.trading_client.get_order_by_id,
                order_id
            )
            
            # Map Alpaca status to BrokerOrder status
            status_map = {
                'new': OrderStatus.SUBMITTED,
                'accepted': OrderStatus.ACCEPTED,
                'pending_new': OrderStatus.PENDING,
                'partially_filled': OrderStatus.PARTIAL,
                'filled': OrderStatus.FILLED,
                'canceled': OrderStatus.CANCELLED,
                'rejected': OrderStatus.REJECTED,
                'expired': OrderStatus.EXPIRED
            }
            
            status = status_map.get(
                order.status.value,
                OrderStatus.SUBMITTED
            )
            
            # Parse timestamps (already datetime objects in alpaca-py)
            submitted_at = order.submitted_at or datetime.now()
            
            # Helper to safely convert qty/price fields (str/float/None)
            def _safe_int(val):
                if val is None:
                    return 0
                return int(float(val))
            
            def _safe_float(val):
                if val is None:
                    return None
                return float(val)
            
            def _safe_enum_str(val):
                """Convert enum to string, handle None and plain strings"""
                if val is None:
                    return None
                # If it has .value attribute (Enum), use it
                if hasattr(val, 'value'):
                    return val.value
                # Otherwise treat as string
                return str(val)
            
            return BrokerOrder(
                # Core identification
                order_id=order.id,
                symbol=order.symbol,
                side=(
                    OrderSide.BUY if order.side == AlpacaOrderSide.BUY
                    else OrderSide.SELL
                ),
                qty=_safe_int(order.qty),
                order_type=OrderType(order.type.value),
                status=status,
                
                # Timestamps
                submitted_at=submitted_at,
                created_at=order.created_at,
                updated_at=order.updated_at,
                filled_at=order.filled_at,
                canceled_at=order.canceled_at,
                expired_at=order.expired_at,
                failed_at=order.failed_at,
                expires_at=order.expires_at,
                replaced_at=order.replaced_at,
                
                # Execution details
                filled_qty=_safe_int(order.filled_qty),
                avg_fill_price=_safe_float(order.filled_avg_price),
                limit_price=_safe_float(order.limit_price),
                stop_price=_safe_float(order.stop_price),
                commission=0.0,  # Alpaca is commission-free
                time_in_force=order.time_in_force.value,
                extended_hours=order.extended_hours,
                
                # Order identification
                client_order_id=order.client_order_id,
                asset_id=str(order.asset_id) if order.asset_id else None,
                
                # Order classification
                order_class=_safe_enum_str(order.order_class),
                position_intent=_safe_enum_str(order.position_intent),
                asset_class=_safe_enum_str(order.asset_class),
                
                # Advanced order types (keep as strings per Alpaca API)
                notional=order.notional,  # str
                ratio_qty=_safe_float(order.ratio_qty),
                trail_price=order.trail_price,  # str
                trail_percent=order.trail_percent,  # str
                hwm=order.hwm,  # str
                
                # Order relationships
                replaces=str(order.replaces) if order.replaces else None,
                replaced_by=str(order.replaced_by) if order.replaced_by else None,
                legs=[leg.id for leg in order.legs] if order.legs else None
            )
            
        except Exception as e:
            self.logger.error(f"Failed to get order status: {e}")
            return None
    
    def get_orders(
        self,
        status: str = 'all',
        symbols: Optional[List[str]] = None,
        limit: int = 500
    ) -> List[BrokerOrder]:
        """
        Get all orders from Alpaca (case-insensitive status).
        
        Args:
            status: 'open', 'closed', or 'all' (case-insensitive)
            symbols: Optional list of symbols to filter by
            limit: Max orders to return (default: 500, max: 500)
            
        Returns:
            List of BrokerOrder objects, empty list if none found
        """
        try:
            from alpaca.trading.requests import GetOrdersRequest
            from alpaca.trading.enums import QueryOrderStatus
            
            # Map status string to Alpaca enum (CASE INSENSITIVE)
            status_lower = status.lower().strip()
            status_map = {
                'open': QueryOrderStatus.OPEN,
                'closed': QueryOrderStatus.CLOSED,
                'all': QueryOrderStatus.ALL
            }
            
            alpaca_status = status_map.get(
                status_lower,
                QueryOrderStatus.ALL
            )
            
            # Build request
            request = GetOrdersRequest(
                status=alpaca_status,
                limit=min(limit, 500),  # Alpaca max is 500
                symbols=symbols,
                nested=False  # Don't nest multi-leg orders
            )
            
            # Execute API call
            orders = self._execute_with_retry(
                self.trading_client.get_orders,
                request
            )
            
            # Convert each Order to BrokerOrder using same logic
            broker_orders = []
            for order in orders:
                # Map Alpaca status to BrokerOrder status
                status_map = {
                    'new': OrderStatus.SUBMITTED,
                    'accepted': OrderStatus.ACCEPTED,
                    'pending_new': OrderStatus.PENDING,
                    'partially_filled': OrderStatus.PARTIAL,
                    'filled': OrderStatus.FILLED,
                    'canceled': OrderStatus.CANCELLED,
                    'rejected': OrderStatus.REJECTED,
                    'expired': OrderStatus.EXPIRED
                }
                
                order_status = status_map.get(
                    order.status.value,
                    OrderStatus.SUBMITTED
                )
                
                # Parse timestamps
                submitted_at = order.submitted_at or datetime.now()
                
                # Helper functions (defined per-iteration for consistency)
                def _safe_int(val):
                    """Convert to int, handling str/float/None"""
                    if val is None:
                        return 0
                    return int(float(val))
                
                def _safe_float(val):
                    """Convert to float, handling str/float/None"""
                    if val is None:
                        return None
                    return float(val)
                
                def _safe_enum_str(val):
                    """Convert enum to string, handle None/plain strings"""
                    if val is None:
                        return None
                    if hasattr(val, 'value'):
                        return val.value
                    return str(val)
                
                broker_order = BrokerOrder(
                    # Core identification
                    order_id=str(order.id),
                    symbol=order.symbol,
                    side=(
                        OrderSide.BUY if order.side == AlpacaOrderSide.BUY
                        else OrderSide.SELL
                    ),
                    qty=_safe_int(order.qty),
                    order_type=OrderType(order.type.value),
                    status=order_status,
                    
                    # Timestamps
                    submitted_at=submitted_at,
                    created_at=order.created_at,
                    updated_at=order.updated_at,
                    filled_at=order.filled_at,
                    canceled_at=order.canceled_at,
                    expired_at=order.expired_at,
                    failed_at=order.failed_at,
                    expires_at=order.expires_at,
                    replaced_at=order.replaced_at,
                    
                    # Execution details
                    filled_qty=_safe_int(order.filled_qty),
                    avg_fill_price=_safe_float(order.filled_avg_price),
                    limit_price=_safe_float(order.limit_price),
                    stop_price=_safe_float(order.stop_price),
                    commission=0.0,  # Alpaca is commission-free
                    time_in_force=order.time_in_force.value,
                    extended_hours=order.extended_hours,
                    
                    # Order identification
                    client_order_id=order.client_order_id,
                    asset_id=str(order.asset_id) if order.asset_id else None,
                    
                    # Order classification
                    order_class=_safe_enum_str(order.order_class),
                    position_intent=_safe_enum_str(order.position_intent),
                    asset_class=_safe_enum_str(order.asset_class),
                    
                    # Advanced order types (keep as strings per Alpaca API)
                    notional=order.notional,  # str
                    ratio_qty=_safe_float(order.ratio_qty),
                    trail_price=order.trail_price,  # str
                    trail_percent=order.trail_percent,  # str
                    hwm=order.hwm,  # str
                    
                    # Order relationships
                    replaces=str(order.replaces) if order.replaces else None,
                    replaced_by=(
                        str(order.replaced_by) if order.replaced_by else None
                    ),
                    legs=[leg.id for leg in order.legs] if order.legs else None
                )
                
                broker_orders.append(broker_order)
            
            self.logger.info(
                f"Retrieved {len(broker_orders)} orders "
                f"(status={status}, symbols={symbols})"
            )
            return broker_orders
            
        except Exception as e:
            self.logger.error(f"Failed to get orders: {e}")
            return []  # Return empty list on error
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel order."""
        try:
            self._execute_with_retry(
                self.trading_client.cancel_order_by_id,
                order_id
            )
            self.logger.info(f"Cancelled order: {order_id}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to cancel order {order_id}: {e}")
            return False
    
    def cancel_order_verified(
        self,
        order_id: str,
        timeout: float = 2.0
    ) -> Dict:
        """
        Cancel order and VERIFY it was cancelled.
        
        Args:
            order_id: Order ID to cancel
            timeout: Seconds to wait for verification
            
        Returns:
            Dict with status:
            {
                'success': True/False,
                'status': 'cancelled'/'filled'/'pending'/'error',
                'message': 'Description',
                'final_order': BrokerOrder or None
            }
        """
        try:
            # Step 1: Request cancellation
            self._execute_with_retry(
                self.trading_client.cancel_order_by_id,
                order_id
            )
            self.logger.info(
                f"Cancellation requested for order {order_id}"
            )
            
            # Step 2: Wait briefly for status update
            import time
            time.sleep(timeout)
            
            # Step 3: Query final status
            final_order = self.get_order_status(order_id)
            
            if not final_order:
                return {
                    'success': False,
                    'status': 'unknown',
                    'message': (
                        f"Cannot verify: Order {order_id} not found"
                    ),
                    'final_order': None
                }
            
            # Step 4: Check if actually cancelled
            cancelled_statuses = [
                OrderStatus.CANCELLED,
                OrderStatus.EXPIRED,
                OrderStatus.REJECTED
            ]
            
            if final_order.status in cancelled_statuses:
                self.logger.info(
                    f"✅ Order {order_id} successfully cancelled "
                    f"(status: {final_order.status.value})"
                )
                return {
                    'success': True,
                    'status': 'cancelled',
                    'message': (
                        f"Order cancelled "
                        f"(final status: {final_order.status.value})"
                    ),
                    'final_order': final_order
                }
            
            elif final_order.status in [
                OrderStatus.FILLED,
                OrderStatus.PARTIAL
            ]:
                self.logger.warning(
                    f"⚠️ Cannot cancel order {order_id}: "
                    f"Already {final_order.status.value}"
                )
                return {
                    'success': False,
                    'status': 'filled',
                    'message': (
                        f"Order already {final_order.status.value} "
                        f"before cancel completed"
                    ),
                    'final_order': final_order
                }
            
            else:
                self.logger.warning(
                    f"⚠️ Order {order_id} cancel pending "
                    f"(status: {final_order.status.value})"
                )
                return {
                    'success': True,  # Cancel requested, may take time
                    'status': 'pending',
                    'message': (
                        f"Cancel requested, current status: "
                        f"{final_order.status.value}"
                    ),
                    'final_order': final_order
                }
            
        except Exception as e:
            self.logger.error(f"❌ Failed to cancel order {order_id}: {e}")
            return {
                'success': False,
                'status': 'error',
                'message': f"Cancel failed: {str(e)}",
                'final_order': None
            }
    
    def cancel_all_orders(self) -> bool:
        """Cancel all orders."""
        try:
            self._execute_with_retry(
                self.trading_client.cancel_orders
            )
            self.logger.info("Cancelled all orders")
            return True
        except Exception as e:
            self.logger.error(f"Failed to cancel all orders: {e}")
            return False
    
    def replace_order(
        self,
        order_id: str,
        qty: Optional[int] = None,
        limit_price: Optional[float] = None,
        stop_price: Optional[float] = None,
        time_in_force: Optional[str] = None,
        client_order_id: Optional[str] = None
    ) -> Optional[str]:
        """
        Replace/modify an existing order.
        
        Note: Alpaca creates a NEW order_id when replacing.
        The old order is cancelled and a new one is created.
        
        Args:
            order_id: Order ID to replace
            qty: New quantity (optional)
            limit_price: New limit price (optional)
            stop_price: New stop price (optional)
            time_in_force: New time in force (optional)
            client_order_id: New client order ID (optional)
            
        Returns:
            New order ID if successful, None otherwise
        """
        try:
            from alpaca.trading.requests import ReplaceOrderRequest
            
            # Round prices to 2 decimals to avoid sub-penny pricing errors
            # Alpaca rejects prices like $245.3945 - must be $245.39
            if limit_price is not None:
                limit_price = round(limit_price, 2)
            if stop_price is not None:
                stop_price = round(stop_price, 2)
            
            # Build replace request with provided parameters
            request_params = {}
            if qty is not None:
                request_params['qty'] = qty
            if limit_price is not None:
                request_params['limit_price'] = limit_price
            if stop_price is not None:
                request_params['stop_price'] = stop_price
            if time_in_force is not None:
                request_params['time_in_force'] = (
                    TimeInForce[time_in_force.upper()]
                )
            if client_order_id is not None:
                request_params['client_order_id'] = client_order_id
            
            replace_request = ReplaceOrderRequest(**request_params)
            
            # Execute replace (creates new order)
            new_order = self._execute_with_retry(
                self.trading_client.replace_order_by_id,
                order_id,
                replace_request
            )
            
            self.logger.info(
                f"Replaced order {order_id} with new order {new_order.id}"
            )
            return new_order.id
            
        except Exception as e:
            self.logger.error(f"Failed to replace order {order_id}: {e}")
            return None
    
    def get_current_price(self, symbol: str) -> Optional[float]:
        """Get current price."""
        try:
            # Get latest trade
            request = StockLatestTradeRequest(symbol_or_symbols=symbol)
            trade = self._execute_with_retry(
                self.data_client.get_stock_latest_trade,
                request
            )
            if symbol in trade:
                return float(trade[symbol].price)
        except Exception:
            # Fallback - return None if data unavailable
            pass
        
        return None
    
    def get_quote(self, symbol: str) -> Optional[Dict]:
        """Get detailed quote."""
        try:
            request = StockLatestQuoteRequest(symbol_or_symbols=symbol)
            quote = self._execute_with_retry(
                self.data_client.get_stock_latest_quote,
                request
            )
            
            if symbol in quote:
                q = quote[symbol]
                return {
                    'symbol': symbol,
                    'bid': float(q.bid_price),
                    'ask': float(q.ask_price),
                    'bid_size': int(q.bid_size),
                    'ask_size': int(q.ask_size),
                    'timestamp': q.timestamp
                }
        except Exception as e:
            self.logger.error(f"Failed to get quote for {symbol}: {e}")
            return None
    
    def get_market_hours(self) -> Dict:
        """Get market hours."""
        try:
            clock = self._execute_with_retry(
                self.trading_client.get_clock
            )
            
            return {
                'is_open': clock.is_open,
                'next_open': (
                    clock.next_open.isoformat()
                    if clock.next_open else None
                ),
                'next_close': (
                    clock.next_close.isoformat()
                    if clock.next_close else None
                ),
                'timestamp': clock.timestamp.isoformat()
            }
        except Exception as e:
            self.logger.error(f"Failed to get market hours: {e}")
            return {
                'is_open': False,
                'next_open': None,
                'next_close': None,
                'timestamp': datetime.now().isoformat()
            }
    
    def get_health_metrics(self) -> Dict:
        """Get connection health metrics."""
        # If no calls made yet, assume 100% health if connected
        if self.total_api_calls == 0:
            success_rate = 100.0 if self.connected else 0.0
        else:
            success_rate = (
                (self.total_api_calls - self.failed_api_calls) /
                self.total_api_calls * 100
            )
        
        return {
            'connected': self.connected,
            'last_successful_call': (
                self.last_successful_call.isoformat()
                if self.last_successful_call else None
            ),
            'consecutive_errors': self.consecutive_errors,
            'total_api_calls': self.total_api_calls,
            'failed_api_calls': self.failed_api_calls,
            'success_rate': success_rate,
            'paper_trading': self.paper_trading
        }


# Helper function for easy initialization
def create_alpaca_broker(paper_trading: bool = True) -> AlpacaBroker:
    """
    Create and connect Alpaca broker.
    
    Args:
        paper_trading: Use paper trading (True) or live trading (False)
        
    Returns:
        Connected AlpacaBroker instance
        
    Raises:
        ConnectionError: If connection fails
    """
    broker = AlpacaBroker(paper_trading=paper_trading)
    if not broker.connect():
        raise ConnectionError("Failed to connect to Alpaca")
    return broker
