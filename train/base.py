import os
import time
import csv
from tqdm import tqdm
import torch
from utils import get_logger, get_summary_writer


class TrainBase(object):

    def __init__(self, args, rank=0):
        self.args = args
        os.makedirs(args.save_dir, exist_ok=True)
        self._init_writer()
        self.rank = rank
        self.logger.info(
            f"run: dataset={self.args.dataset}, bits={self.args.output_dim}, "
            f"train_missing={self.args.train_missing_rate}, retrieval_missing={self.args.retrieval_missing_rate}, "
            f"epochs={self.args.epochs}, batch={self.args.batch_size}"
        )

        self._init_dataset()
        self._init_model()

        self.global_step = 0
        self.max_mapi2t = 0.0
        self.max_mapt2i = 0.0
        self.best_epoch_i = 0
        self.best_epoch_t = 0

        self.best_map_csv = os.path.join(self.args.save_dir, "best_map.csv")
        self._init_best_map_csv()

    def _init_dataset(self):
        self.train_loader = None
        self.query_loader = None
        self.retrieval_loader = None

    def _init_model(self):
        self.model = None
        self.model_ddp = None

    def _init_writer(self):
        self.logger = get_logger(
            os.path.join(self.args.save_dir, "train.log" if self.args.is_train else "test.log")
        )
        self.writer = get_summary_writer(os.path.join(self.args.save_dir, "tensorboard"))

    def _init_best_map_csv(self):
        if not os.path.exists(self.best_map_csv):
            with open(self.best_map_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["metric", "best_epoch", "best_map"])

    def _save_best_map_to_csv(self):
        with open(self.best_map_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "best_epoch", "best_map"])
            writer.writerow(["i2t", self.best_epoch_i, float(self.max_mapi2t)])
            writer.writerow(["t2i", self.best_epoch_t, float(self.max_mapt2i)])
        self.logger.info(f"best map csv saved to {self.best_map_csv}")

    def save_model(self, epoch):
        path = os.path.join(self.args.save_dir, f"model-{epoch}.pth")
        torch.save(self.model.state_dict(), path)
        self.logger.info(f"save model to {path}")

    def save_best_model(self, metric_name):
        path = os.path.join(self.args.save_dir, f"best_{metric_name}.pth")
        torch.save(self.model.state_dict(), path)
        self.logger.info(f"save best {metric_name} model to {path}")

    def run(self):
        if self.args.is_train:
            self.train()
        else:
            self.test()

    def change_state(self, mode):
        if mode == "train":
            self.model.train()
        elif mode == "valid":
            self.model.eval()

    def _apply_input_missing(self, image, text, m1, m2):
        image = image * m1.view(-1, 1, 1, 1).to(image.device, dtype=image.dtype)

        if isinstance(text, dict):
            text = {k: v.clone() for k, v in text.items()}
            text_mask = m2.view(-1, 1)
            if "input_ids" in text:
                text["input_ids"] = text["input_ids"] * text_mask.to(text["input_ids"].device, dtype=text["input_ids"].dtype)
            if "attention_mask" in text:
                text["attention_mask"] = text["attention_mask"] * text_mask.to(text["attention_mask"].device, dtype=text["attention_mask"].dtype)
        else:
            text = text * m2.view(-1, 1).to(text.device, dtype=text.dtype)
        return image, text

    def _to_device(self, x, device, non_blocking=True):
        if isinstance(x, dict):
            return {k: v.to(device, non_blocking=non_blocking) for k, v in x.items()}
        return x.to(device, non_blocking=non_blocking)

    def _clone_input(self, x):
        if isinstance(x, dict):
            return {k: v.clone() for k, v in x.items()}
        return x.clone()

    @torch.no_grad()
    def get_code(self, data_loader, length: int):
        img_buffer = torch.empty(length, self.args.output_dim, dtype=torch.float).to(self.rank)
        text_buffer = torch.empty(length, self.args.output_dim, dtype=torch.float).to(self.rank)

        encoder_time = 0.0
        for image, text, label, m1, m2, index in tqdm(data_loader):
            start_encoder_time = time.time()

            image = image.to(self.rank, non_blocking=True)
            text = text.to(self.rank, non_blocking=True)
            m1 = m1.to(self.rank, non_blocking=True)
            m2 = m2.to(self.rank, non_blocking=True)
            index = index.numpy()

            image, text = self._apply_input_missing(image, text, m1, m2)

            image_hash = self.model.encode_image(image)
            image_hash = torch.sign(image_hash)
            text_hash = self.model.encode_text(text)
            text_hash = torch.sign(text_hash)

            encoder_time += (time.time() - start_encoder_time)

            img_buffer[index, :] = image_hash.data
            text_buffer[index, :] = text_hash.data

        return img_buffer, text_buffer, encoder_time

    def train(self):
        raise NotImplementedError("Function of 'train' doesn't implement.")

    def valid(self):
        raise NotImplementedError("Function of 'valid' doesn't implement.")

    def test(self):
        raise NotImplementedError("Function of 'test' doesn't implement.")

    def compute_loss(self):
        raise NotImplementedError("Function of 'compute_loss' doesn't implement.")
