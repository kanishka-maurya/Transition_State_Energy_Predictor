import json
from pathlib import Path


class ParamsStore:
    """
    Stores and retrieves tuned hyperparameters, organized as:

        {base_dir}/{strategy}/{model_name}.json
    """

    def __init__(self, base_dir="results/decorrelated/tuning"):
        self.base_dir = Path(base_dir)

    def _path(self, strategy, model_name):
        strategy_dir = self.base_dir / strategy.lower()
        strategy_dir.mkdir(parents=True, exist_ok=True)
        return strategy_dir / f"{model_name.lower()}.json"

    def save(self, strategy, model_name, params):
        path = self._path(strategy, model_name)
        with open(path, "w") as f:
            json.dump(params, f, indent=2)
        return path

    def load(self, strategy, model_name):
        path = self._path(strategy, model_name)
        if not path.exists():
            raise FileNotFoundError(
                f"No tuned params found for model='{model_name}' "
                f"strategy='{strategy}' at {path}. Run tuning first."
            )
        with open(path, "r") as f:
            return json.load(f)

    def load_all(self, strategy, model_names):
        return {
            model_name: self.load(strategy, model_name)
            for model_name in model_names
        }