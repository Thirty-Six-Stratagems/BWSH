from train.hash_train import Trainer
from utils.get_args import get_args
import traceback

DEVICE = 0

if __name__ == "__main__":
    missing_rates = [0.5, 0.7, 0.9]
    output_dims = [16, 32, 64]

    finished = {(), ()}

    for missing_rate in missing_rates:
        for output_dim in output_dims:
            if (missing_rate, output_dim) in finished:
                print(f"skip missing_rate={missing_rate}, output_dim={output_dim}")
                continue

            print("=" * 60)
            print(f"run MirFlickr missing_rate={missing_rate}, output_dim={output_dim}")

            try:
                args = get_args(
                    dataset="MirFlickr",
                    caption_file="caption.txt",
                    index_file="index.mat",
                    label_file="label.mat",
                    save_dir=f"./Result/MirFlickr/{missing_rate}/{output_dim}",
                    clip_path="./ViT-B-32.pt",
                    numclass=24,
                    query_num=2000,
                    train_num=10000,
                    output_dim=output_dim,
                    train_missing_rate=missing_rate,
                    retrieval_missing_rate=missing_rate,
                    query_missing_rate=0.0,
                    only_img_ratio=0.5,
                    missing_seed=1,
                    device=DEVICE,
                    epochs=30,
                    dropout=0.1,
                    eval_interval=3,
                    pos_temp=0.3,
                    lambda_comp=0.05,
                    lambda_sda=0.005,
                    sda_reference_size=256,
                    sda_label_weight=0.8,
                    prh_samples=4,
                    save_pr_curve_mat=False,
                )

                Trainer(args=args, rank=DEVICE)

            except Exception as e:
                print(f"failed: missing_rate={missing_rate}, output_dim={output_dim}")
                print(f"error: {e}")
                traceback.print_exc()