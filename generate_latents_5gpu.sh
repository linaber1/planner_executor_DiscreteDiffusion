#!/bin/bash
#SBATCH --job-name=gen_latents_5gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --gres=gpu:5
#SBATCH --time=48:00:00
#SBATCH --mem=200GB
#SBATCH --output=logs/gen_latents_5gpu_%j.out
#SBATCH --error=logs/gen_latents_5gpu_%j.err

source llada_env/bin/activate
cd /home/berrayan/planner/planner_executor_DiscreteDiffusion/

export PYTHONPATH="$(pwd):${PYTHONPATH}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Create logs directory if it doesn't exist
mkdir -p logs

# Run on 5 GPUs in parallel
CUDA_VISIBLE_DEVICES=0 python pts/train/generate_latents.py --dataset dart-5 --num_samples 1000 --start_index 0 --output_suffix gpu0 &
CUDA_VISIBLE_DEVICES=1 python pts/train/generate_latents.py --dataset dart-4 --num_samples 1000 --start_index 0 --output_suffix gpu1 &
CUDA_VISIBLE_DEVICES=2 python pts/train/generate_latents.py --dataset dart-3 --num_samples 1000 --start_index 0 --output_suffix gpu2 &
CUDA_VISIBLE_DEVICES=3 python pts/train/generate_latents.py --dataset dart-2 --num_samples 1000 --start_index 0 --output_suffix gpu3 &
CUDA_VISIBLE_DEVICES=4 python pts/train/generate_latents.py --dataset dart-1 --num_samples 1000 --start_index 0 --output_suffix gpu4 &

wait

echo "All jobs completed!"
