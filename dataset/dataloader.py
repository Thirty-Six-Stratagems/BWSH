from .base import BaseDataset
import numpy as np
import scipy.io as scio


def unwrap_path(x):
    while isinstance(x, np.ndarray):
        x = x.squeeze()
        if x.shape == ():
            x = x.item()
        elif x.size == 1:
            x = x.reshape(-1)[0]
        else:
            raise TypeError(f"Path entry contains multiple elements: {x}")
    if isinstance(x, bytes):
        x = x.decode("utf-8")
    if isinstance(x, np.str_):
        x = str(x)
    return x

def read_txt_column(path: str):
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]
    return np.asarray([[line] for line in lines], dtype=object)


def read_captions(captionFile: str):
    if captionFile.endswith("txt"):
        return read_txt_column(captionFile)
    if captionFile.endswith("mat"):
        captions = scio.loadmat(captionFile)["caption"]
        return captions[0] if captions.shape[0] == 1 else captions
    raise ValueError("the format of 'captionFile' doesn't support, only support [txt, mat] format.")


def build_modality_mask(num_samples, missing_rate=0.0, only_img_ratio=0.5, rng=None):
    if rng is None:
        rng = np.random.RandomState()

    m1 = np.ones(num_samples, dtype=np.float32)
    m2 = np.ones(num_samples, dtype=np.float32)

    if missing_rate <= 0:
        return m1, m2

    missing_num = int(round(num_samples * missing_rate))
    if missing_num <= 0:
        return m1, m2

    missing_idx = rng.permutation(num_samples)[:missing_num]
    only_img_num = int(round(missing_num * only_img_ratio))
    only_text_num = missing_num - only_img_num

    only_img_idx = missing_idx[:only_img_num]
    only_text_idx = missing_idx[only_img_num:only_img_num + only_text_num]

    m2[only_img_idx] = 0.0
    m1[only_text_idx] = 0.0
    return m1, m2


def split_data(captions,
               indexs,
               labels,
               query_num=5000,
               train_num=10000,
               seed=None,
               train_missing_rate=0.0,
               retrieval_missing_rate=0.0,
               query_missing_rate=0.0,
               only_img_ratio=0.5,
               missing_seed=1):
    split_rng = np.random.RandomState(seed)
    random_index = split_rng.permutation(range(len(indexs)))

    query_index = random_index[:query_num]
    train_index = random_index[query_num: query_num + train_num]
    retrieval_index = random_index[query_num:]

    query_indexs = indexs[query_index]
    query_captions = captions[query_index]
    query_labels = labels[query_index]

    train_indexs = indexs[train_index]
    train_captions = captions[train_index]
    train_labels = labels[train_index]

    retrieval_indexs = indexs[retrieval_index]
    retrieval_captions = captions[retrieval_index]
    retrieval_labels = labels[retrieval_index]

    miss_rng_train = np.random.RandomState(missing_seed + 1)
    miss_rng_query = np.random.RandomState(missing_seed + 2)
    miss_rng_retrieval = np.random.RandomState(missing_seed + 3)

    query_m1, query_m2 = build_modality_mask(
        num_samples=len(query_index),
        missing_rate=query_missing_rate,
        only_img_ratio=only_img_ratio,
        rng=miss_rng_query
    )
    train_m1, train_m2 = build_modality_mask(
        num_samples=len(train_index),
        missing_rate=train_missing_rate,
        only_img_ratio=only_img_ratio,
        rng=miss_rng_train
    )
    retrieval_m1, retrieval_m2 = build_modality_mask(
        num_samples=len(retrieval_index),
        missing_rate=retrieval_missing_rate,
        only_img_ratio=only_img_ratio,
        rng=miss_rng_retrieval
    )

    split_indexs = (query_indexs, train_indexs, retrieval_indexs)
    split_captions = (query_captions, train_captions, retrieval_captions)
    split_labels = (query_labels, train_labels, retrieval_labels)
    split_m1 = (query_m1, train_m1, retrieval_m1)
    split_m2 = (query_m2, train_m2, retrieval_m2)
    return split_indexs, split_captions, split_labels, split_m1, split_m2


def dataloader(captionFile: str,
               indexFile: str,
               labelFile: str,
               maxWords=32,
               imageResolution=224,
               query_num=5000,
               train_num=10000,
               seed=None,
               npy=False,
               train_missing_rate=0.5,
               retrieval_missing_rate=0.5,
               query_missing_rate=0.0,
               only_img_ratio=0.5,
               missing_seed=1):
    captions = read_captions(captionFile)

    if not npy:
        indexs = scio.loadmat(indexFile)["index"]
    else:
        indexs = np.load(indexFile, allow_pickle=True)

    indexs = np.asarray([unwrap_path(x) for x in indexs.squeeze()], dtype=object)
    labels = scio.loadmat(labelFile)["category"]

    if len(indexs) != len(captions) or len(labels) != len(captions):
        raise ValueError(
            f"Dataset length mismatch: index={len(indexs)}, caption={len(captions)}, label={len(labels)}"
        )

    split_indexs, split_captions, split_labels, split_m1, split_m2 = split_data(
        captions,
        indexs,
        labels,
        query_num=query_num,
        train_num=train_num,
        seed=seed,
        train_missing_rate=train_missing_rate,
        retrieval_missing_rate=retrieval_missing_rate,
        query_missing_rate=query_missing_rate,
        only_img_ratio=only_img_ratio,
        missing_seed=missing_seed
    )

    train_data = BaseDataset(
        captions=split_captions[1],
        indexs=split_indexs[1],
        labels=split_labels[1],
        m1=split_m1[1],
        m2=split_m2[1],
        maxWords=maxWords,
        imageResolution=imageResolution,
        npy=npy
    )
    query_data = BaseDataset(
        captions=split_captions[0],
        indexs=split_indexs[0],
        labels=split_labels[0],
        m1=split_m1[0],
        m2=split_m2[0],
        maxWords=maxWords,
        imageResolution=imageResolution,
        is_train=False,
        npy=npy
    )
    retrieval_data = BaseDataset(
        captions=split_captions[2],
        indexs=split_indexs[2],
        labels=split_labels[2],
        m1=split_m1[2],
        m2=split_m2[2],
        maxWords=maxWords,
        imageResolution=imageResolution,
        is_train=False,
        npy=npy
    )
    return train_data, query_data, retrieval_data
