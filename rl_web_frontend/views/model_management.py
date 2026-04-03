"""Model Management — checkpoints, inference test, config, scheduling."""
from __future__ import annotations

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import torch
from pathlib import Path
from datetime import time as time_type

from rl_web_frontend.app_utils import get_account_manager


RL_DIR = Path("rl_models")
SCHEDULE_FILE = Path("config/rl_trade_schedule.json")


def render_model_management():
    st.title("⚙️ Model Management")

    tab_browse, tab_test, tab_sched, tab_config = st.tabs(
        ["Checkpoint Browser", "Inference Test",
         "🕐 Auto-Trading Schedule", "Configuration"]
    )

    with tab_browse:
        _render_checkpoint_browser()

    with tab_test:
        _render_inference_test()

    with tab_sched:
        _render_schedule()

    with tab_config:
        _render_config_editor()


def _render_checkpoint_browser():
    """List and inspect checkpoint files."""
    st.subheader("Checkpoint Files")

    if not RL_DIR.exists():
        st.warning("rl_models/ directory not found")
        return

    pt_files = sorted(RL_DIR.rglob("*.pt"))
    if not pt_files:
        st.info("No .pt files found")
        return

    rows = []
    for p in pt_files:
        stat = p.stat()
        rows.append({
            "Path": str(p.relative_to(RL_DIR)),
            "Size (KB)": f"{stat.st_size / 1024:.1f}",
            "Modified": pd.Timestamp(stat.st_mtime, unit="s").strftime("%Y-%m-%d %H:%M"),
            "Directory": str(p.parent.relative_to(RL_DIR)),
        })

    df = pd.DataFrame(rows)
    st.dataframe(df, width='stretch', hide_index=True)

    # Inspect a checkpoint
    st.subheader("Inspect Checkpoint")
    selected = st.selectbox(
        "Select checkpoint",
        pt_files,
        format_func=lambda p: str(p.relative_to(RL_DIR)),
    )

    if st.button("🔍 Inspect"):
        try:
            sd = torch.load(str(selected), map_location="cpu", weights_only=True)
            st.success(f"Loaded state_dict with {len(sd)} keys")

            info_rows = []
            total_params = 0
            for k, v in sd.items():
                n = v.numel()
                total_params += n
                info_rows.append({
                    "Key": k,
                    "Shape": str(list(v.shape)),
                    "Dtype": str(v.dtype),
                    "Params": n,
                })
            st.dataframe(pd.DataFrame(info_rows), width='stretch', hide_index=True)
            st.caption(f"Total parameters: {total_params:,}")

        except Exception as e:
            st.warning(f"Cannot load as state_dict: {e}")
            st.caption("This may be a full model pickle or VecNormalize file.")


def _render_inference_test():
    """Quick inference test with a dummy observation."""
    st.subheader("Inference Test")
    st.caption("Load an adapter and run predict() with random input.")

    model_type = st.selectbox("Model Type", ["elegantrl", "finrl"])

    mgr = get_account_manager()
    accounts = [
        name for name in mgr.list_accounts()
        if mgr.get_config(name).model_type == model_type
    ]

    if not accounts:
        st.info(f"No {model_type} accounts configured.")
        return

    account = st.selectbox("Account", accounts)
    cfg = mgr.get_config(account)

    if st.button("🧪 Run Inference Test"):
        try:
            if model_type == "elegantrl":
                from strategies.rl.elegantrl_adapter import ElegantRLAdapter
                adapter = ElegantRLAdapter()
                adapter.load_model(
                    checkpoint_path=cfg.checkpoint,
                    vec_normalize_path=cfg.vec_normalize if cfg.vec_normalize else None,
                )
                # Dummy observation (283-dim)
                dummy_obs = np.random.randn(283).astype(np.float32) * 0.01
            elif model_type == "finrl":
                from strategies.rl.finrl_adapter import FinRLAdapter
                adapter = FinRLAdapter()
                adapter.load_model(checkpoint_path=cfg.checkpoint)
                # Dummy observation (322-dim)
                dummy_obs = np.random.randn(322).astype(np.float32) * 0.01
            else:
                st.error(f"Unknown model type: {model_type}")
                return

            result = adapter.predict(dummy_obs)
            st.success("✅ Inference successful!")

            st.json({
                "n_signals": len(result.trade_signals),
                "raw_actions_shape": list(result.raw_actions.shape),
                "raw_actions_min": float(result.raw_actions.min()),
                "raw_actions_max": float(result.raw_actions.max()),
                "raw_actions_mean": float(result.raw_actions.mean()),
                "metadata": result.metadata,
            })

            # Show first few signals
            if result.trade_signals:
                sig_rows = []
                for s in result.trade_signals[:10]:
                    sig_rows.append({
                        "Ticker": s.ticker,
                        "Action": f"{s.action:.4f}",
                        "Direction": s.direction,
                        "Confidence": f"{s.confidence:.4f}",
                    })
                st.dataframe(pd.DataFrame(sig_rows), width='stretch', hide_index=True)

        except Exception as e:
            st.error(f"Inference failed: {e}")
            import traceback
            st.code(traceback.format_exc())


# ── Auto-Trading Schedule ───────────────────────────────────────────────────

def _load_schedule() -> dict:
    """Load RL trade schedule from JSON config."""
    if SCHEDULE_FILE.exists():
        return json.loads(SCHEDULE_FILE.read_text())
    return {}


def _save_schedule(config: dict) -> None:
    """Save RL trade schedule to JSON config."""
    SCHEDULE_FILE.parent.mkdir(parents=True, exist_ok=True)
    SCHEDULE_FILE.write_text(
        json.dumps(config, indent=2, default=str))


def _render_schedule():
    """Cron-based auto-trading schedule management."""
    st.subheader("⏰ Auto-Trading Schedule")
    st.caption(
        "Configure cron jobs for automated RL model "
        "trading via `RLTradeLoop.run_once()`."
    )

    schedule = _load_schedule()

    # Current status
    st.markdown("**Current Schedule Status**")
    mgr = get_account_manager()
    accounts = mgr.list_accounts()

    if not accounts:
        st.warning("No accounts configured.")
        return

    status_cols = st.columns(len(accounts))
    for i, name in enumerate(accounts):
        acct_sched = schedule.get(name, {})
        enabled = acct_sched.get("enabled", False)
        sched_time = acct_sched.get("time", "—")
        status_cols[i].metric(
            name,
            "✅ Scheduled" if enabled else "⏸️ Off",
            delta=sched_time if enabled else "Not configured",
        )

    st.divider()

    # Per-account configuration
    st.markdown("**Schedule Configuration**")
    st.info(
        "Each account can be scheduled independently. "
        "For daily models (ElegantRL), a single "
        "`run_once()` at ~09:35 ET is typical. "
        "For intraday (FinRL), use the continuous loop."
    )

    updated = {}

    for name in accounts:
        cfg = mgr.get_config(name)
        acct_sched = schedule.get(name, {})

        with st.expander(
            f"{'🟢' if acct_sched.get('enabled') else '⚪'}"
            f" {name} ({cfg.model_type})",
            expanded=False,
        ):
            enabled = st.checkbox(
                "Enable auto-trading",
                value=acct_sched.get("enabled", False),
                key=f"sched_enabled_{name}",
            )

            sched_mode = st.radio(
                "Mode",
                ["Daily (run_once)", "Continuous (run)"],
                index=(
                    0 if acct_sched.get("mode", "daily")
                    == "daily" else 1
                ),
                key=f"sched_mode_{name}",
                horizontal=True,
            )

            col_t, col_d = st.columns(2)

            with col_t:
                default_h = int(
                    acct_sched.get("time", "09:35")
                    .split(":")[0])
                default_m = int(
                    acct_sched.get("time", "09:35")
                    .split(":")[1])
                run_time = st.time_input(
                    "Execution time (ET)",
                    value=time_type(default_h, default_m),
                    key=f"sched_time_{name}",
                )

            with col_d:
                all_days = [
                    "Monday", "Tuesday", "Wednesday",
                    "Thursday", "Friday",
                ]
                run_days = st.multiselect(
                    "Days",
                    all_days,
                    default=acct_sched.get("days", all_days),
                    key=f"sched_days_{name}",
                )

            auto_execute = st.checkbox(
                "Auto-execute (skip manual review)",
                value=acct_sched.get(
                    "auto_execute", False),
                key=f"sched_auto_{name}",
                help=(
                    "If unchecked, signals are logged "
                    "but NOT submitted to broker."
                ),
            )

            st.caption(
                f"Checkpoint: `{cfg.checkpoint}` · "
                f"Data: `{cfg.data_mode}` · "
                f"Paper: {'✅' if cfg.paper else '⚠️ LIVE'}"
            )

            updated[name] = {
                "enabled": enabled,
                "mode": (
                    "daily"
                    if "run_once" in sched_mode
                    else "continuous"
                ),
                "time": run_time.strftime("%H:%M"),
                "days": run_days,
                "auto_execute": auto_execute,
            }

    st.divider()

    # Save / install
    col_save, col_install, col_disable = st.columns(3)

    with col_save:
        if st.button("💾 Save Schedule",
                      type="primary",
                      use_container_width=True,
                      key="sched_save"):
            _save_schedule(updated)
            st.success("✅ Schedule saved to "
                       f"`{SCHEDULE_FILE}`")

    with col_install:
        if st.button("📋 Install Cron Jobs",
                      use_container_width=True,
                      key="sched_install"):
            _install_cron_jobs(updated, mgr)

    with col_disable:
        if st.button("⏸️ Disable All",
                      use_container_width=True,
                      key="sched_disable"):
            for name in updated:
                updated[name]["enabled"] = False
            _save_schedule(updated)
            _remove_cron_jobs()
            st.success("All schedules disabled.")

    # Show current crontab
    with st.expander("📋 Current Crontab", expanded=False):
        import subprocess
        result = subprocess.run(
            ["crontab", "-l"],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            st.code(result.stdout, language="bash")
        else:
            st.info("No crontab entries found.")

    # Show execution logs
    with st.expander("📄 Recent Execution Logs",
                      expanded=False):
        log_dir = Path("backtest/logs")
        if log_dir.exists():
            rl_logs = sorted(
                log_dir.glob("cron_rl_trade_*.log"),
                reverse=True,
            )[:5]
            if rl_logs:
                for lf in rl_logs:
                    st.markdown(f"**{lf.name}**")
                    # Show last 20 lines
                    lines = lf.read_text().splitlines()
                    st.code(
                        "\n".join(lines[-20:]),
                        language="text",
                    )
            else:
                st.info("No RL trade logs found yet.")
        else:
            st.info("Log directory not created yet.")


def _install_cron_jobs(schedule: dict, mgr) -> None:
    """Install cron jobs for enabled accounts."""
    import subprocess
    import tempfile

    project_dir = Path.cwd().resolve()
    python = project_dir / ".venv" / "bin" / "python"
    log_dir = project_dir / "backtest" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    # Read existing crontab (non-RL entries)
    result = subprocess.run(
        ["crontab", "-l"],
        capture_output=True, text=True, check=False,
    )
    existing = []
    if result.returncode == 0:
        existing = [
            line for line in result.stdout.splitlines()
            if "# RL_TRADE_" not in line
            and "rl_trade_cron.py" not in line
        ]

    # Add new entries
    day_map = {
        "Monday": "1", "Tuesday": "2",
        "Wednesday": "3", "Thursday": "4",
        "Friday": "5",
    }

    new_lines = list(existing)
    enabled_count = 0

    for name, sched in schedule.items():
        if not sched.get("enabled"):
            continue

        cfg = mgr.get_config(name)
        hour, minute = sched["time"].split(":")
        days_cron = ",".join(
            day_map.get(d, "1") for d in sched.get(
                "days", ["Monday", "Tuesday",
                         "Wednesday", "Thursday",
                         "Friday"])
        )

        mode_flag = (
            "--once" if sched["mode"] == "daily"
            else "--continuous"
        )
        auto_flag = (
            "--auto-execute"
            if sched.get("auto_execute") else ""
        )

        cmd = (
            f"{python} -m strategies.rl.trade_cron "
            f"--account {name} {mode_flag} {auto_flag}"
        )
        log_file = (
            f"{log_dir}/cron_rl_trade_"
            f"$(date +\\%Y\\%m\\%d).log"
        )

        new_lines.append(f"# RL_TRADE_{name.upper()}")
        new_lines.append(
            f"{minute} {hour} * * {days_cron} "
            f"cd {project_dir} && "
            f"PYTHONPATH={project_dir} "
            f"{cmd} >> {log_file} 2>&1"
        )
        enabled_count += 1

    # Write crontab
    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".cron"
    ) as f:
        f.write("\n".join(new_lines) + "\n")
        tmp = f.name

    result = subprocess.run(
        ["crontab", tmp],
        capture_output=True, text=True, check=False,
    )
    os.unlink(tmp)

    if result.returncode == 0:
        st.success(
            f"✅ Installed {enabled_count} cron job(s).")
    else:
        st.error(f"❌ Failed: {result.stderr}")


def _remove_cron_jobs() -> None:
    """Remove all RL trade cron entries."""
    import subprocess
    import tempfile

    result = subprocess.run(
        ["crontab", "-l"],
        capture_output=True, text=True, check=False,
    )
    if result.returncode != 0:
        return

    filtered = [
        line for line in result.stdout.splitlines()
        if "# RL_TRADE_" not in line
        and "rl_trade_cron.py" not in line
        and "trade_cron" not in line
    ]

    with tempfile.NamedTemporaryFile(
        mode="w", delete=False, suffix=".cron"
    ) as f:
        f.write("\n".join(filtered) + "\n")
        tmp = f.name

    subprocess.run(
        ["crontab", tmp],
        capture_output=True, text=True, check=False,
    )
    os.unlink(tmp)


def _render_config_editor():
    """View and edit rl_accounts.yaml."""
    st.subheader("Account Configuration")

    config_path = Path("config/rl_accounts.yaml")
    if not config_path.exists():
        st.warning("config/rl_accounts.yaml not found")
        return

    content = config_path.read_text()
    st.code(content, language="yaml")

    st.caption("Edit this file directly at `config/rl_accounts.yaml`")

    # Show env var status
    st.subheader("Environment Variable Status")
    import os
    mgr = get_account_manager()
    for name in mgr.list_accounts():
        cfg = mgr.get_config(name)
        suffix = f"_{cfg.env_suffix}" if cfg.env_suffix else ""
        key_var = f"ALPACA_API_KEY{suffix}"
        secret_var = f"ALPACA_API_SECRET{suffix}"
        key_set = bool(os.environ.get(key_var))
        secret_set = bool(os.environ.get(secret_var))

        status = "✅" if (key_set and secret_set) else "❌"
        st.markdown(f"{status} **{name}**: `{key_var}` {'✅' if key_set else '❌'} | `{secret_var}` {'✅' if secret_set else '❌'}")
