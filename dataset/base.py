from __future__ import absolute_import
from __future__ import division
from __future__ import unicode_literals
from __future__ import print_function

import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
from model.clip.simple_tokenizer import SimpleTokenizer as Tokenizer


class BaseDataset(Dataset):
    def __init__(self,
                 captions,
                 indexs,
                 labels,
                 m1=None,
                 m2=None,
                 is_train=True,
                 tokenizer=Tokenizer(),
                 maxWords=32,
                 imageResolution=224,
                 npy=False,
                 missing_code=None):
        self.captions = captions
        self.indexs = indexs
        self.labels = labels
        self.npy = npy

        self.maxWords = maxWords
        self.tokenizer = tokenizer

        self.transform = Compose([
            Resize(imageResolution, interpolation=Image.BICUBIC),
            CenterCrop(imageResolution),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073),
                      (0.26862954, 0.26130258, 0.27577711)),
        ]) if is_train else Compose([
            Resize((imageResolution, imageResolution), interpolation=Image.BICUBIC),
            ToTensor(),
            Normalize((0.48145466, 0.4578275, 0.40821073),
                      (0.26862954, 0.26130258, 0.27577711)),
        ])
        self.SPECIAL_TOKEN = {
            "CLS_TOKEN": "<|startoftext|>",
            "SEP_TOKEN": "<|endoftext|>",
            "MASK_TOKEN": "[MASK]",
            "UNK_TOKEN": "[UNK]",
            "PAD_TOKEN": "[PAD]"
        }

        self.__length = len(self.indexs)
        if len(self.captions) != self.__length:
            raise ValueError(f"Length mismatch: len(captions)={len(self.captions)} != dataset_len={self.__length}")
        self.m1 = None
        self.m2 = None
        if missing_code is not None:
            self.m1, self.m2 = self._parse_missing_code(missing_code)
        else:
            self.m1 = None if m1 is None else np.asarray(m1).reshape(-1)
            self.m2 = None if m2 is None else np.asarray(m2).reshape(-1)

        if self.m1 is not None and len(self.m1) != self.__length:
            raise ValueError(f"Length mismatch: len(m1)={len(self.m1)} != dataset_len={self.__length}")
        if self.m2 is not None and len(self.m2) != self.__length:
            raise ValueError(f"Length mismatch: len(m2)={len(self.m2)} != dataset_len={self.__length}")

    def __len__(self):
        return self.__length

    def _parse_missing_code(self, missing_code):
        if hasattr(missing_code, "files"):
            files = set(missing_code.files)
            if "m1" in files and "m2" in files:
                return np.asarray(missing_code["m1"]).reshape(-1), np.asarray(missing_code["m2"]).reshape(-1)
            if "missing_code" in files:
                code = np.asarray(missing_code["missing_code"])
                if code.ndim != 2 or code.shape[1] != 2:
                    raise ValueError(f"missing_code must have shape (N, 2), but got {code.shape}")
                return code[:, 0].reshape(-1), code[:, 1].reshape(-1)
            raise KeyError(f"Unsupported missing_code npz keys: {missing_code.files}")

        if isinstance(missing_code, dict):
            if "m1" in missing_code and "m2" in missing_code:
                return np.asarray(missing_code["m1"]).reshape(-1), np.asarray(missing_code["m2"]).reshape(-1)
            if "missing_code" in missing_code:
                code = np.asarray(missing_code["missing_code"])
                if code.ndim != 2 or code.shape[1] != 2:
                    raise ValueError(f"missing_code must have shape (N, 2), but got {code.shape}")
                return code[:, 0].reshape(-1), code[:, 1].reshape(-1)
            raise KeyError(f"Unsupported missing_code dict keys: {missing_code.keys()}")

        code = np.asarray(missing_code)
        if code.ndim != 2 or code.shape[1] != 2:
            raise ValueError(f"missing_code must have shape (N, 2), but got {code.shape}")
        return code[:, 0].reshape(-1), code[:, 1].reshape(-1)

    def _unwrap_to_scalar(self, x):
        while isinstance(x, np.ndarray):
            x = x.squeeze()
            if x.shape == ():
                x = x.item()
            elif x.size == 1:
                x = x.reshape(-1)[0]
            else:
                raise TypeError(f"Array entry contains multiple elements: {x}")
        return x

    def _unwrap_caption_entry(self, x):
        if isinstance(x, np.ndarray):
            x = x.squeeze()
            if x.shape == ():
                x = x.item()
                if isinstance(x, bytes):
                    x = x.decode("utf-8")
                if isinstance(x, np.str_):
                    x = str(x)
                return x

            flat = []
            for item in x.reshape(-1):
                item = self._unwrap_to_scalar(item)
                if isinstance(item, bytes):
                    item = item.decode("utf-8")
                if isinstance(item, np.str_):
                    item = str(item)
                flat.append(str(item))
            return flat

        if isinstance(x, bytes):
            return x.decode("utf-8")
        if isinstance(x, np.str_):
            return str(x)
        return x

    def _select_text_entry(self, text_entry):
        text_entry = self._unwrap_caption_entry(text_entry)

        if isinstance(text_entry, str):
            return text_entry

        if isinstance(text_entry, (list, tuple, np.ndarray)):
            if len(text_entry) == 0:
                return ""
            use_text = text_entry[random.randint(0, len(text_entry) - 1)]
            if isinstance(use_text, bytes):
                use_text = use_text.decode("utf-8")
            if isinstance(use_text, np.str_):
                use_text = str(use_text)
            return str(use_text)

        return str(text_entry)

    def _encode_text_string(self, text: str, max_words: int):
        words = self.tokenizer.tokenize(text)
        words = [self.SPECIAL_TOKEN["CLS_TOKEN"]] + words
        total_length_with_CLS = max_words - 1
        if len(words) > total_length_with_CLS:
            words = words[:total_length_with_CLS]

        words = words + [self.SPECIAL_TOKEN["SEP_TOKEN"]]
        token_ids = self.tokenizer.convert_tokens_to_ids(words)
        while len(token_ids) < max_words:
            token_ids.append(0)
        return torch.tensor(token_ids, dtype=torch.long)

    def _load_image(self, index: int) -> torch.Tensor:
        if not self.npy:
            image_path = self.indexs[index]
            if isinstance(image_path, np.ndarray):
                image_path = self._unwrap_to_scalar(image_path)
            if hasattr(image_path, "strip"):
                image_path = image_path.strip()
            image = Image.open(image_path).convert("RGB")
        else:
            image = Image.fromarray(self.indexs[index]).convert("RGB")

        image = self.transform(image)
        return image

    def _load_text(self, index: int):
        use_cap = self._select_text_entry(self.captions[index])
        return self._encode_text_string(use_cap, self.maxWords)

    def _load_label(self, index: int) -> torch.Tensor:
        label = np.asarray(self.labels[index]).astype(np.float32)
        return torch.from_numpy(label)

    def get_all_label(self):
        first = np.asarray(self.labels[0]).reshape(-1)
        labels = torch.zeros([self.__length, len(first)], dtype=torch.float32)
        for i, item in enumerate(self.labels):
            labels[i] = torch.from_numpy(np.asarray(item).reshape(-1).astype(np.float32))
        return labels

    def __getitem__(self, index):
        image = self._load_image(index)
        caption = self._load_text(index)
        label = self._load_label(index)

        m1 = torch.tensor(1.0 if self.m1 is None else float(self.m1[index]), dtype=torch.float32)
        m2 = torch.tensor(1.0 if self.m2 is None else float(self.m2[index]), dtype=torch.float32)

        return image, caption, label, m1, m2, index
