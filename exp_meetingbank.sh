#! /bin/bash
#SBATCH --job-name=meetingbank-tofu-metallama2-cad-alpha0.5-fp16
#SBATCH --output=logs/meetingbank-tofu-metallama2-cad-alpha0.5-%A.out
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:a6000:2
#SBATCH --exclude=glamor-ruby
#SBATCH --cpus-per-task=20

GLOBALLEN="4096"
MAXCTXLEN="3840"
GENLEN="256"
FN_PREFIX="eval/meetingbank-tofu_validation/meetingbank-tofu"

export PATH=/home/ameya/mambaforge/bin:$PATH

CADALPHA=0.5
WEIGHT="1.5_-0.5"
# CADALPHA=1.0
# WEIGHT="2.0_-1.0"
# CADALPHA=1.5
# WEIGHT="2.5_-1.5"
TOPP="0.9"
TESTFILENM="${FN_PREFIX}_${WEIGHT}_meta-llama-Llama-2-7b-chat-hf_n105_seed1904.jsonl"
TESTFILE="fin|${FN_PREFIX}_${WEIGHT}_meta-llama-Llama-2-7b-chat-hf_n105_seed1904.jsonl"
bash -x run_group_decode_fileio.sh 2023 "0,1" $TESTFILE $GLOBALLEN $MAXCTXLEN $GENLEN $TOPP 'meetingbank-tofu cad'

source activate base
which conda

echo "Run eval script"
conda activate grounded_decoding_cu11
export PATH=/home/ameya/mambaforge/envs/grounded_decoding_cu11/bin:/home/ameya/mambaforge/bin:$PATH
export PYTHONPATH=/home/ameya/MiniCheck/:/home/ameya/ExpertQA:/home/ameya/grounded-decoding:${PYTHONPATH}
python -u eval/evaluate_summary.py --pred_path "${TESTFILENM}.output_topp${TOPP}_genlen${GENLEN}.jsonl" --data_path ${TESTFILENM} 2>&1 | tee logs/meetingbank-tofu-metallama2-cad-alpha${CADALPHA}-${SLURM_JOB_ID}.evalv2.out

conda deactivate

echo "Run align score"
export PATH=/home/ameya/mambaforge/bin:$PATH
conda activate alignscore_cu11
export PATH=/home/ameya/mambaforge/envs/alignscore_cu11/bin:/home/ameya/mambaforge/bin:$PATH
cd /home/ameya/grounded-decoding
python -u scripts/summarization/run_alignscore.py --pred_file "../context-aware-decoding/${TESTFILENM}.output_topp${TOPP}_genlen${GENLEN}.jsonl" --data_file "../context-aware-decoding/${TESTFILENM}" 2>&1 | tee ../context-aware-decoding/logs/meetingbank-tofu-metallama2-cad-alpha${CADALPHA}-${SLURM_JOB_ID}.eval.alignscore.out
