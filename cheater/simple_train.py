import mmcv
mmcv.__version__ = '2.0.0'

from mmengine.hooks import Hook
from mmengine.config import Config
from mmengine.runner import Runner
from mmengine.registry import HOOKS
from mmseg.registry import DATASETS
from mmseg.datasets import BaseSegDataset
from mmseg.utils import register_all_modules


PALETTE = {
    "ignore": [0, 0, 0],
    "background": [255, 255, 255],
    "building": [0, 0, 255],
    "road": [255, 0, 0],
    "water": [0, 255, 255],
    "barren": [255, 255, 0],
    "vegetation": [0, 255, 0],
    "agricultural": [255, 0, 255],
    "vehicle": [128, 128, 128],
}

@DATASETS.register_module()
class UAVDataset(BaseSegDataset):
    METAINFO = dict(
        classes=tuple(PALETTE.keys()),
        palette=list(PALETTE.values()),
        label_map={i: i for i in range(len(PALETTE))},
        reduce_zero_label=False,
    )
    def __init__(self, **kwargs):
        super().__init__(
            img_suffix=".png",
            seg_map_suffix=".png",
            reduce_zero_label=False,
            **kwargs
        )


@HOOKS.register_module()
class MetricsRecorderHook(Hook):
    priority = 'VERY_LOW'

    def __init__(self, json_path='metrics.json', stop_miou=0.9):
        self.json_path = json_path
        self.stop_miou = stop_miou
        self.history = {"Epochs": {}}
        self._epoch_losses = []
        self._json_path_final = None

    def before_run(self, runner):
        if not os.path.isabs(self.json_path):
            self._json_path_final = os.path.join(runner.work_dir, self.json_path)
        else:
            self._json_path_final = self.json_path

        os.makedirs(os.path.dirname(self._json_path_final) or '.', exist_ok=True)

        if os.path.exists(self._json_path_final):
            with open(self._json_path_final, 'r', encoding='utf-8') as f:
                loaded = json.load(f)
            if isinstance(loaded, dict) and "Epochs" in loaded:
                self.history = loaded
            else:
                self.history = {"Epochs": {}}

    def after_train_iter(self, runner, batch_idx, data_batch=None, outputs=None):
        if isinstance(outputs, dict) and 'loss' in outputs:
            loss = outputs['loss']
            if isinstance(loss, torch.Tensor):
                loss = loss.item()
            self._epoch_losses.append(loss)

    def after_train_epoch(self, runner):
        epoch = runner.epoch + 1
        key = str(epoch)

        if key not in self.history["Epochs"]:
            self.history["Epochs"][key] = {}

        if self._epoch_losses:
            avg_loss = sum(self._epoch_losses) / len(self._epoch_losses)
            self.history["Epochs"][key]['loss'] = round(avg_loss, 4)
            self._epoch_losses = []

        self._save()

    def after_val_epoch(self, runner, metrics=None):
        if metrics is None:
            metrics = runner.message_hub.get_info('metrics') or {}

        epoch = runner.epoch + 1
        key = str(epoch)

        if key not in self.history["Epochs"]:
            self.history["Epochs"][key] = {}

        for k in ['mIoU', 'mAcc', 'aAcc']:
            if k in metrics:
                val = metrics[k]
                if isinstance(val, torch.Tensor):
                    val = val.item()
                self.history["Epochs"][key][k.lower()] = round(float(val), 4)

        self._save()

        miou = metrics.get('mIoU', 0)
        if isinstance(miou, torch.Tensor):
            miou = miou.item()
        if miou > self.stop_miou:
            runner.logger.info(
                f"\n[EarlyStop] mIoU={miou:.4f} > {self.stop_miou}, stopping training."
            )
            runner.stop()

    def _save(self):
        with open(self._json_path_final, 'w', encoding='utf-8') as f:
            json.dump(self.history, f, indent=4, ensure_ascii=False)


def main():
    register_all_modules()

    cfg = Config.fromfile("simple_config.py")
    cfg.work_dir = "work_dirs/simple"

    runner = Runner.from_cfg(cfg)
    runner.train()


if __name__ == "__main__":
    main()
