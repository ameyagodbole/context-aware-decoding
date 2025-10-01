#! /bin/bash
#SBATCH --job-name=wikibios-shuffle-sents-metallama2-cad-alpha0.5-fp16
#SBATCH --output=logs/wikibios-shuffle-sents-metallama2-cad-alpha0.5-%A.out
#SBATCH --time=2:00:00
#SBATCH --gres=gpu:a6000:2
#SBATCH --exclude=glamor-ruby
#SBATCH --cpus-per-task=20

# cnndm
GLOBALLEN="4096"
MAXCTXLEN="3896"
GENLEN="200"
FN_PREFIX="eval/wikibios_shuffle_validation/wikibios_shuffle_sents"

WEIGHT="1.5_-0.5"
# WEIGHT="1.0_-0.0"
TOPP="0.9"
TESTFILENM="${FN_PREFIX}_${WEIGHT}_meta-llama-Llama-2-7b-chat-hf_n250_seed1904.jsonl"
TESTFILE="fin|${FN_PREFIX}_${WEIGHT}_meta-llama-Llama-2-7b-chat-hf_n180_seed1904.jsonl"
bash -x run_group_decode_fileio.sh 2023 "0,1" $TESTFILE $GLOBALLEN $MAXCTXLEN $GENLEN $TOPP 'wiki_bios cad-shuffle shuffle-sents'

conda deactivate

echo "Run eval script"
export PATH=/home/ameya/mambaforge/bin:$PATH
conda activate grounded_decoding_cu11
export PATH=/home/ameya/mambaforge/envs/grounded_decoding_cu11/bin:/home/ameya/mambaforge/bin:$PATH
python -u eval/evaluate_summary.py --pred_path "${TESTFILENM}.output_topp${TOPP}_genlen${GENLEN}.jsonl" --data_path ${TESTFILENM} 2>&1 | tee logs/wikibios-shuffle-sents-metallama2-cad-alpha0.5-${SLURM_JOB_ID}.evalv2.out

conda deactivate

# echo "Run align score"
# export PATH=/home/ameya/mambaforge/bin:$PATH
# conda activate alignscore_cu11
# export PATH=/home/ameya/mambaforge/envs/alignscore_cu11/bin:/home/ameya/mambaforge/bin:$PATH
# cd /home/ameya/grounded-decoding
# python -u scripts/summarization/run_alignscore.py --pred_file "../context-aware-decoding/${TESTFILENM}.output_topp${TOPP}_genlen${GENLEN}.jsonl" --data_file "../context-aware-decoding/${TESTFILENM}" 2>&1 | tee ../context-aware-decoding/logs/wikibios-shuffle-sents-metallama2-cad-alpha0.5-${SLURM_JOB_ID}.eval.alignscore.out
