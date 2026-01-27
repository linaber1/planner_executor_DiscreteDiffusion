

#export CUDA_VISIBLE_DEVICES=0,1,2,3
for name_architecture in "dl_dual"; do
    for src_subset in "aime2025" ; do
        python pts/eval/eval_ours.py \
            --config configs/dual_pipeline.yaml \
            --dataset $src_subset \
            --num_samples 0 \ # Use all samples in the dataset
            --name_architecture "$name_architecture"
    done
done