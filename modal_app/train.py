"""Train the RNN-CTC model on a Modal GPU.

Owner: RNN Modeling Lead.

    modal run modal_app/train.py --run-name smoke --features tiny --epochs 1
    modal run modal_app/train.py --run-name bigru-v1 --features gh --config configs/rnn_base.yaml
    modal run --detach modal_app/train.py ...    # keep running after you close the laptop

Cost guide: A10 is about $1.10/h, so a 12 h run is about $13. Smoke-test with
--epochs 1 on the Ghana subset first.
"""

import yaml

from common import VOL_PATH, app, image, volume


@app.function(image=image, volumes={VOL_PATH: volume}, gpu="A10G", timeout=24 * 60 * 60)
def train_remote(cfg: dict, run_name: str, features: str) -> dict:
    from ayamra_asr.train import train

    result = train(cfg, f"{VOL_PATH}/features/{features}", f"{VOL_PATH}/checkpoints/{run_name}")
    volume.commit()
    return result


@app.local_entrypoint()
def main(run_name: str, features: str, config: str = "configs/rnn_base.yaml", epochs: int = 0):
    cfg = yaml.safe_load(open(config))
    if epochs:
        cfg["train"]["epochs"] = epochs
    print(train_remote.remote(cfg, run_name, features))
