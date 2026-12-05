import argparse


def get_args(**overrides):
    parser = argparse.ArgumentParser()

    parser.add_argument("--save-dir", dest="save_dir", type=str, default="./result")
    parser.add_argument("--clip-path", "--clip_path", dest="clip_path", type=str, default="./ViT-B-32.pt")
    parser.add_argument("--pretrained", type=str, default="")
    parser.add_argument("--dataset", type=str, default="flickr25k")
    parser.add_argument("--index-file", dest="index_file", type=str, default="index.mat")
    parser.add_argument("--caption-file", dest="caption_file", type=str, default="caption.txt")
    parser.add_argument("--label-file", dest="label_file", type=str, default="label.mat")

    parser.add_argument("--device", type=int, default=0, choices=[0, 1, 2])
    parser.add_argument("--output-dim", dest="output_dim", type=int, default=64)
    parser.add_argument("--numclass", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--eval-interval", dest="eval_interval", type=int, default=4)
    parser.add_argument("--max-words", dest="max_words", type=int, default=64)
    parser.add_argument("--resolution", type=int, default=224)
    parser.add_argument("--batch-size", dest="batch_size", type=int, default=128)
    parser.add_argument("--num-workers", dest="num_workers", type=int, default=4)
    parser.add_argument("--query-num", dest="query_num", type=int, default=5000)
    parser.add_argument("--train-num", dest="train_num", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--lossseed", type=int, default=0)
    parser.add_argument("--is-train", dest="is_train", default=True)

    parser.add_argument("--train-missing-rate", dest="train_missing_rate", type=float, default=0.5)
    parser.add_argument("--retrieval-missing-rate", dest="retrieval_missing_rate", type=float, default=0.5)
    parser.add_argument("--query-missing-rate", dest="query_missing_rate", type=float, default=0.0)
    parser.add_argument("--only-img-ratio", dest="only_img_ratio", type=float, default=0.5)
    parser.add_argument("--missing-seed", dest="missing_seed", type=int, default=1)

    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip-lr", dest="clip_lr", type=float, default=0.00001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--pos-temp", dest="pos_temp", type=float, default=0.2)
    parser.add_argument("--lambda-comp", dest="lambda_comp", type=float, default=1.0)
    parser.add_argument("--lambda-sda", dest="lambda_sda", type=float, default=0.01)
    parser.add_argument("--sda-reference-size", dest="sda_reference_size", type=int, default=256)
    parser.add_argument("--sda-label-weight", type=float, default=0.8)

    parser.add_argument("--prh-auto-config", dest="prh_auto_config", default=False)
    parser.add_argument("--prh-samples", dest="prh_samples", type=int, default=None)

    parser.add_argument("--save-pr-curve-mat", dest="save_pr_curve_mat", default=True)

    args = parser.parse_args([])

    for key, value in overrides.items():
        if not hasattr(args, key):
            raise ValueError(f"Unknown argument: {key}")
        if key == "device" and value not in (0, 1, 2):
            raise ValueError("device must be one of 0, 1, 2")
        setattr(args, key, value)

    return args
