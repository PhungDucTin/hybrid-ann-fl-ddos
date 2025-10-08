import flwr as fl
import yaml
import logging
from datetime import datetime
from pathlib import Path

# Thiết lập logging
logging.basicConfig( 
    filename = Path("D:/DoAnChuyenNganh/hybrid-ann-fl-ddos/logs/server_logs") / f"server_{datetime.now().strftime('%Y-%m-%d')}.log",level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

logger = logging.getLogger(__name__)

def load_config(config_path):
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)
    
def main():
    config = load_config("D:/DoAnChuyenNganh/hybrid-ann-fl-ddos/config/server_config.yaml")["server"]
    
    strategy = fl.server.strategy.FedAvg(
        min_fit_clients = config["min_fit_clients"],
        min_evaluate_clients = config["min_evaluate_clients"],
        min_available_clients = config["min_available_clients"]
    )
    
    logger.info("Starting FL server...")
    fl.server.start_server( 
        server_address = config["address"],
        config = fl.server.ServerConfig(num_rounds = config["num_rounds"]),strategy=strategy,)
    logger.info("Server stopped")
    
if __name__ == "__main__":
    from datetime import datetime
    main()
    


