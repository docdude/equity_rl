"""
Broker Health Monitor

Tracks broker connection health, API performance, and error rates.
Provides auto-fallback mechanism for production reliability.

Author: AI Assistant
Date: October 7, 2025
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional
from collections import deque
import logging


@dataclass
class HealthMetrics:
    """Health metrics snapshot."""
    timestamp: datetime
    connected: bool
    consecutive_errors: int
    total_api_calls: int
    failed_api_calls: int
    avg_latency_ms: float
    health_score: float  # 0-100
    status: str  # 'healthy', 'degraded', 'critical', 'disconnected'


@dataclass
class HealthEvent:
    """Health event log entry."""
    timestamp: datetime
    event_type: str  # 'connection_lost', 'connection_restored', etc.
    severity: str  # 'info', 'warning', 'error', 'critical'
    message: str
    details: Dict = field(default_factory=dict)


class BrokerHealthMonitor:
    """
    Monitor broker health and implement auto-fallback logic.
    
    Features:
    - Track connection status and uptime
    - Measure API latency
    - Count errors and failures
    - Calculate health score
    - Auto-fallback to simulated mode
    - Event logging
    """
    
    def __init__(
        self,
        error_threshold: int = 5,
        latency_threshold_ms: float = 2000.0,
        fallback_enabled: bool = True,
        health_check_interval: int = 60
    ):
        """
        Initialize health monitor.
        
        Args:
            error_threshold: Consecutive errors before critical
            latency_threshold_ms: Latency threshold for degraded status
            fallback_enabled: Enable auto-fallback to simulated mode
            health_check_interval: Seconds between health checks
        """
        self.error_threshold = error_threshold
        self.latency_threshold_ms = latency_threshold_ms
        self.fallback_enabled = fallback_enabled
        self.health_check_interval = health_check_interval
        
        # Health tracking
        self.connected = False
        self.connection_start_time: Optional[datetime] = None
        self.last_successful_call: Optional[datetime] = None
        self.consecutive_errors = 0
        self.total_api_calls = 0
        self.failed_api_calls = 0
        
        # Latency tracking (rolling window)
        self.latency_samples = deque(maxlen=100)
        
        # Event log (keep last 1000 events)
        self.event_log: deque = deque(maxlen=1000)
        
        # Fallback state
        self.fallback_active = False
        self.fallback_reason: Optional[str] = None
        self.fallback_timestamp: Optional[datetime] = None
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
    
    def record_connection(self, success: bool):
        """Record connection attempt result."""
        if success:
            if not self.connected:
                # Connection restored
                self.connected = True
                self.connection_start_time = datetime.now()
                self.consecutive_errors = 0
                
                self._log_event(
                    'connection_restored',
                    'info',
                    'Broker connection established'
                )
                
                # Clear fallback if it was active
                if self.fallback_active:
                    self._log_event(
                        'fallback_cleared',
                        'info',
                        'Auto-fallback cleared - broker reconnected'
                    )
                    self.fallback_active = False
                    self.fallback_reason = None
        else:
            self.connected = False
            self.connection_start_time = None
            self.consecutive_errors += 1
            
            self._log_event(
                'connection_failed',
                'error',
                f'Broker connection failed '
                f'(consecutive errors: {self.consecutive_errors})'
            )
            
            # Check if fallback needed
            self._check_fallback_condition('connection_failure')
    
    def record_api_call(self, success: bool, latency_ms: float):
        """
        Record API call result.
        
        Args:
            success: Whether call succeeded
            latency_ms: Call latency in milliseconds
        """
        self.total_api_calls += 1
        self.latency_samples.append(latency_ms)
        
        if success:
            self.last_successful_call = datetime.now()
            self.consecutive_errors = 0
            
            # Clear fallback if it was active
            if self.fallback_active:
                self._log_event(
                    'fallback_cleared',
                    'info',
                    'Auto-fallback cleared - broker recovered'
                )
                self.fallback_active = False
                self.fallback_reason = None
        else:
            self.failed_api_calls += 1
            self.consecutive_errors += 1
            
            self._log_event(
                'api_call_failed',
                'warning',
                f'API call failed '
                f'(consecutive errors: {self.consecutive_errors})',
                {'latency_ms': latency_ms}
            )
            
            # Check if fallback needed
            self._check_fallback_condition('api_failure')
        
        # Check for high latency
        if latency_ms > self.latency_threshold_ms:
            self._log_event(
                'high_latency',
                'warning',
                f'High API latency detected: {latency_ms:.0f}ms',
                {'latency_ms': latency_ms,
                 'threshold_ms': self.latency_threshold_ms}
            )
    
    def get_health_score(self) -> float:
        """
        Calculate overall health score (0-100).
        
        Factors:
        - Connection status (50 points)
        - Error rate (30 points)
        - Latency (20 points)
        """
        if not self.connected:
            return 0.0
        
        score = 50.0  # Base score for being connected
        
        # Error rate component (30 points max)
        if self.total_api_calls > 0:
            success_rate = (
                (self.total_api_calls - self.failed_api_calls) /
                self.total_api_calls
            )
            score += success_rate * 30.0
        else:
            score += 30.0  # No calls yet, assume healthy
        
        # Latency component (20 points max)
        if self.latency_samples:
            avg_latency = sum(self.latency_samples) / len(self.latency_samples)
            if avg_latency < self.latency_threshold_ms:
                # Linear decay from threshold to 0
                latency_score = (
                    1.0 - (avg_latency / self.latency_threshold_ms)
                ) * 20.0
                score += max(0, latency_score)
        else:
            score += 20.0  # No samples yet, assume healthy
        
        return min(100.0, max(0.0, score))
    
    def get_health_status(self) -> str:
        """
        Get health status string.
        
        Returns:
            'healthy', 'degraded', 'critical', or 'disconnected'
        """
        if not self.connected:
            return 'disconnected'
        
        score = self.get_health_score()
        
        if score >= 80:
            return 'healthy'
        elif score >= 50:
            return 'degraded'
        else:
            return 'critical'
    
    def get_metrics(self) -> HealthMetrics:
        """Get current health metrics snapshot."""
        avg_latency = (
            sum(self.latency_samples) / len(self.latency_samples)
            if self.latency_samples else 0.0
        )
        
        return HealthMetrics(
            timestamp=datetime.now(),
            connected=self.connected,
            consecutive_errors=self.consecutive_errors,
            total_api_calls=self.total_api_calls,
            failed_api_calls=self.failed_api_calls,
            avg_latency_ms=avg_latency,
            health_score=self.get_health_score(),
            status=self.get_health_status()
        )
    
    def get_uptime(self) -> Optional[timedelta]:
        """Get connection uptime."""
        if not self.connected or not self.connection_start_time:
            return None
        
        return datetime.now() - self.connection_start_time
    
    def should_fallback(self) -> bool:
        """Check if auto-fallback should be triggered."""
        return self.fallback_enabled and self.fallback_active
    
    def get_fallback_reason(self) -> Optional[str]:
        """Get reason for fallback."""
        return self.fallback_reason
    
    def get_recent_events(self, limit: int = 50) -> List[HealthEvent]:
        """Get recent health events."""
        return list(self.event_log)[-limit:]
    
    def reset_metrics(self):
        """Reset health metrics (useful for testing)."""
        self.total_api_calls = 0
        self.failed_api_calls = 0
        self.consecutive_errors = 0
        self.latency_samples.clear()
        
        self._log_event(
            'metrics_reset',
            'info',
            'Health metrics reset'
        )
    
    def _check_fallback_condition(self, trigger: str):
        """Check if fallback should be activated."""
        if not self.fallback_enabled:
            return
        
        if self.fallback_active:
            return  # Already in fallback mode
        
        # Check consecutive errors threshold
        if self.consecutive_errors >= self.error_threshold:
            self._activate_fallback(
                f'{trigger}: {self.consecutive_errors} consecutive errors '
                f'(threshold: {self.error_threshold})'
            )
    
    def _activate_fallback(self, reason: str):
        """Activate auto-fallback mode."""
        self.fallback_active = True
        self.fallback_reason = reason
        self.fallback_timestamp = datetime.now()
        
        self._log_event(
            'fallback_activated',
            'critical',
            f'Auto-fallback to simulated mode activated: {reason}'
        )
        
        self.logger.critical(
            f'FALLBACK ACTIVATED: {reason}'
        )
    
    def _log_event(
        self,
        event_type: str,
        severity: str,
        message: str,
        details: Optional[Dict] = None
    ):
        """Log health event."""
        event = HealthEvent(
            timestamp=datetime.now(),
            event_type=event_type,
            severity=severity,
            message=message,
            details=details or {}
        )
        
        self.event_log.append(event)
        
        # Also log to Python logger
        log_level = {
            'info': logging.INFO,
            'warning': logging.WARNING,
            'error': logging.ERROR,
            'critical': logging.CRITICAL
        }.get(severity, logging.INFO)
        
        self.logger.log(log_level, f'[{event_type}] {message}')
    
    def get_summary(self) -> Dict:
        """Get summary of health status."""
        metrics = self.get_metrics()
        uptime = self.get_uptime()
        
        return {
            'status': metrics.status,
            'health_score': metrics.health_score,
            'connected': metrics.connected,
            'uptime_seconds': uptime.total_seconds() if uptime else 0,
            'consecutive_errors': metrics.consecutive_errors,
            'total_api_calls': metrics.total_api_calls,
            'failed_api_calls': metrics.failed_api_calls,
            'success_rate': (
                (metrics.total_api_calls - metrics.failed_api_calls) /
                metrics.total_api_calls * 100
                if metrics.total_api_calls > 0 else 100.0
            ),
            'avg_latency_ms': metrics.avg_latency_ms,
            'fallback_active': self.fallback_active,
            'fallback_reason': self.fallback_reason,
            'last_successful_call': (
                self.last_successful_call.isoformat()
                if self.last_successful_call else None
            )
        }
