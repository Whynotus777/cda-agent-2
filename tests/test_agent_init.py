"""Agent initialization and design-state persistence."""

from __future__ import annotations

from agent import CDAAgent
from core.world_model.design_state import DesignState


def test_offline_agent_initializes_without_ollama_or_yosys(tmp_config):
    agent = CDAAgent(config_path=str(tmp_config), offline=True, seed=42)
    assert agent.offline is True
    assert agent.seed == 42
    assert agent.conversation_manager is None
    assert getattr(agent.simulation_engine, "is_mock", False) is True
    assert agent.rl_agent is None
    summary = agent.get_design_summary()
    assert summary["status"] == "No design loaded"


def test_offline_chat_returns_deterministic_message(tmp_config):
    agent = CDAAgent(config_path=str(tmp_config), offline=True, seed=0)
    reply = agent.chat("Optimize this block for power")
    assert "Offline mode" in reply
    assert agent.chat("   ") == "Please enter a command or question."


def test_save_and_load_design_round_trip(tmp_config, tmp_path):
    agent = CDAAgent(config_path=str(tmp_config), offline=True, seed=1)
    agent.current_design = DesignState("round_trip")
    agent.current_design.process_node = "7nm"
    agent.current_design.update_metrics(
        {
            "timing": {"wns": -0.2, "tns": -0.4, "setup_violations": 2},
            "power": {"total_power": 150.0, "dynamic_power": 100.0, "static_power": 50.0},
            "area": {"total_area": 100000.0, "utilization": 0.61},
            "routing": {"total_wirelength": 4000.0, "drc_violations": 1},
        }
    )
    out = tmp_path / "design.json"
    agent.save_design(str(out))

    loaded = CDAAgent(config_path=str(tmp_config), offline=True, seed=1)
    loaded.load_design(str(out))
    metrics = loaded.get_design_summary()
    assert loaded.current_design.project_name == "round_trip"
    assert metrics["timing"]["wns"] == -0.2
    assert metrics["power"]["total"] == 150.0
    assert metrics["area"]["utilization"] == 0.61


def test_load_design_missing_file_raises(tmp_config, tmp_path):
    agent = CDAAgent(config_path=str(tmp_config), offline=True, seed=1)
    try:
        agent.load_design(str(tmp_path / "missing.json"))
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass
