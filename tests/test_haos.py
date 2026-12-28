from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_haos_requests_host_networking_and_dynamic_ingress_port():
    config = (ROOT / "haos" / "config.yaml").read_text()
    run_script = (ROOT / "haos" / "run.sh").read_text()

    assert "host_network: true" in config
    assert "ingress_port: 0" in config
    assert "ports:\n" not in config
    assert "bashio::app.ingress_port" in run_script
    assert "--auto-port" in run_script
    assert "--web-ui-port 8080" not in run_script
